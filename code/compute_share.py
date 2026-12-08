"""HW compute share: fraction of the application's computation performed by the chosen HW region.

The candidate application (fixed driver + generated SW + HW kernel) is compiled with
``g++ -O2`` and run on the
original inputs under Valgrind callgrind, inside a small Linux container
(``SHARPE_PROFILE_IMAGE``, default ``sharpe-callgrind:1``: Ubuntu 24.04, g++ 13, valgrind 3.22).

  I_entry  instructions executed while the application entry (descriptor ``original_top``) is active
  I_hw     instructions executed while the HW top is active, summed over all calls

Collection is switched on/off by callgrind client requests inserted at the start of each
function body (RAII), so attribution does not depend on symbol names or inlining.

  hw_compute_share = I_hw / I_entry        (1.0 when the HW top is the entry itself)

Instruction counts are deterministic and independent of machine speed, so both
methods are measured identically even when their kernels run for microseconds.
This is a share of CPU work, not an FPGA speedup.

Usage: python compute_share.py <kernel.cpp> <hw_top> <verify.json> <generated_sw.cpp> [--work-dir D]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import tempfile

from verifier import VerifyDescriptor

IMAGE = os.getenv("SHARPE_PROFILE_IMAGE", "sharpe-callgrind:1")


_COLLECT_PRELUDE = r'''
#include <stdlib.h>
#include <string.h>
#include <valgrind/callgrind.h>
namespace {
// One binary, two runs: SHARPE_COLLECT=<tag> selects which instrumented function is counted.
struct __SharpeCollect { const char *tag; int *depth; bool on;
  __SharpeCollect(const char *t, int *d) : tag(t), depth(d) {
    const char *m = getenv("SHARPE_COLLECT"); on = m && strcmp(m, t) == 0;
    if (on && (*depth)++ == 0) CALLGRIND_TOGGLE_COLLECT; }
  ~__SharpeCollect() { if (on && --(*depth) == 0) CALLGRIND_TOGGLE_COLLECT; } };
}
'''


def _instrument(source: str, name: str, tag: str = "hw", prelude: bool = True) -> str:
    """Insert a collection guard for ``name`` (active when SHARPE_COLLECT == tag)."""
    from partition_verifier import _definition_body
    start, _ = _definition_body(source, name)
    guard = f"\nstatic int __sharpe_depth_{tag}; __SharpeCollect __sharpe_collect_{tag}(\"{tag}\", &__sharpe_depth_{tag});\n"
    return (_COLLECT_PRELUDE if prelude else "") + source[:start + 1] + guard + source[start + 1:]


def _defines(source: str, name: str) -> bool:
    from partition_verifier import _definition_body
    try:
        _definition_body(source, name)
        return True
    except ValueError:
        return False


def measure(kernel_path: str, top: str, descriptor_path: str, generated_host: str,
            work_dir: str | None = None, repo_root: str | None = None) -> dict:
    repo_root = os.path.abspath(repo_root or os.getcwd())
    desc = VerifyDescriptor.load(descriptor_path)
    if desc.partition_mode != "application" or desc.candidate_sources is None:
        raise ValueError("compute share requires an application-mode descriptor")
    work = os.path.abspath(work_dir or tempfile.mkdtemp(prefix="sharpe_share_"))
    os.makedirs(work, exist_ok=True)
    absp = lambda p: p if os.path.isabs(p) else os.path.join(repo_root, p)
    kernel, host = os.path.abspath(kernel_path), os.path.abspath(generated_host)
    kernel_src, host_src = open(kernel).read(), open(host).read()
    entry = desc.original_top
    includes = list(dict.fromkeys([os.path.dirname(kernel), os.path.dirname(host), *map(absp, desc.include_dirs)]))
    flags = [f"-std={desc.std}", "-O2", "-g", "-w", *desc.cxxflags, *[f"-D{d}" for d in desc.defines]]
    for header in desc.force_includes:
        flags += ["-include", header]
    for inc in includes:
        flags += ["-I", inc]
    drivers = list(map(absp, desc.candidate_sources))
    run_args = [a.replace("{root}", repo_root) for a in desc.run_args]
    q = lambda xs: " ".join(shlex.quote(x) for x in xs)
    ext = os.path.splitext(kernel)[1]
    k_text, h_text = _instrument(kernel_src, top, "hw"), host_src
    if entry != top:
        if _defines(host_src, entry):
            h_text = _instrument(host_src, entry, "entry")
        elif _defines(kernel_src, entry):
            k_text = _instrument(k_text, entry, "entry", prelude=False)
        else:
            return {"status": "failed", "detail": f"application entry '{entry}' not defined in SW or HW source"}
    open(os.path.join(work, f"timed_kernel{ext}"), "w", errors="surrogateescape").write(k_text)
    open(os.path.join(work, "timed_sw.cpp"), "w", errors="surrogateescape").write(h_text)
    steps = [f"cd {shlex.quote(work)}",
             f"g++ {q(flags)} {q(drivers)} timed_sw.cpp timed_kernel{ext} -lm -o app > build.log 2>&1"]
    for tag in (["hw"] if entry == top else ["hw", "entry"]):
        steps.append(f"mkdir -p run_{tag} && (cd run_{tag} && SHARPE_COLLECT={tag} valgrind --tool=callgrind "
                     f"--collect-atstart=no --callgrind-out-file=../{tag}.out ../app {q(run_args)} "
                     f"> ../app_{tag}.log 2> ../valgrind_{tag}.log)")
    mount = os.path.commonpath([repo_root, work, *drivers, *includes])
    proc = subprocess.run(["docker", "run", "--rm", "--platform", "linux/arm64", "-v", f"{mount}:{mount}",
                           IMAGE, "bash", "-c", "set -e; " + "; ".join(steps)], capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "".join(open(os.path.join(work, f), errors="replace").read()[-1500:] for f in sorted(os.listdir(work))
                       if f.startswith(("build", "valgrind_")))
        return {"status": "failed", "detail": (proc.stderr + tail)[-3000:]}

    def total(tag):
        m = re.search(r"^(?:summary|totals):\s*(\d+)", open(os.path.join(work, f"{tag}.out")).read(), re.MULTILINE)
        return int(m.group(1)) if m else 0
    i_hw = total("hw")
    i_entry = i_hw if entry == top else total("entry")
    if not i_hw or not i_entry:
        return {"status": "failed", "detail": f"function not executed (hw={i_hw}, entry={i_entry})"}
    return {"status": "ok",
            "metric": "hw_compute_share = I_hw / I_entry (callgrind instructions inside each function, same g++ -O2 binary, two runs)",
            "entry": entry, "hw_top": top, "hw_instructions": i_hw, "entry_instructions": i_entry,
            "hw_compute_share": i_hw / i_entry, "profile_image": IMAGE}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kernel"); ap.add_argument("top"); ap.add_argument("descriptor"); ap.add_argument("generated_sw")
    ap.add_argument("--work-dir")
    a = ap.parse_args()
    print(json.dumps(measure(a.kernel, a.top, a.descriptor, a.generated_sw, a.work_dir), indent=2))


if __name__ == "__main__":
    main()

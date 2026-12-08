#!/usr/bin/env python3
"""Manual hotspot baseline (no LLM, no API).

Fixed rule (declared before any hotspot result was seen, 2026-11-21):
  1. Profile the ORIGINAL program (golden build: driver + original CPU sources) on the
     original inputs with Valgrind callgrind, built with ``-O0 -fno-inline`` so that every
     source function keeps its own frame.
  2. Candidates = functions defined in the SHARPE input file, excluding the application
     entry (descriptor ``original_top``).
  3. HW = the candidate with the largest inclusive instruction count.
  4. Split mechanically: HW file = input source keeping only the bodies of the hotspot and
     its (transitive) callees; SW file = input source with the hotspot body removed. No source rewriting, no pragmas, no repair.
  5. Evaluate exactly like the other methods (native verification, Bambu + RTL
     co-simulation, HW compute share).

Usage:
  python hotspot_baseline.py --benchmark <name> --out <dir> [--select-only]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)
IMAGE = os.getenv("SHARPE_PROFILE_IMAGE", "sharpe-callgrind:1")
_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "do", "else", "catch"}


def mask(source: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/',
                  lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), source)


def top_level_functions(source: str) -> list[dict]:
    """Top-level function declarations/definitions: name, statement start, body span."""
    code = mask(source)
    code = re.sub(r"(?m)^[ \t]*#.*$", lambda m: " " * len(m.group(0)), code)
    out, depth, i, stmt = [], 0, 0, 0
    while i < len(code):
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                stmt = i + 1
        elif ch == ";" and depth == 0:
            stmt = i + 1
        elif ch == "(" and depth == 0:
            m = re.search(r"([A-Za-z_]\w*)\s*$", code[stmt:i])
            j, d = i + 1, 1
            while j < len(code) and d:
                d += (code[j] == "(") - (code[j] == ")")
                j += 1
            k = j
            while k < len(code) and code[k] in " \t\r\n":
                k += 1
            if m and m.group(1) not in _KEYWORDS and not re.search(r"=\s*$", code[stmt:i]):
                entry = {"name": m.group(1), "start": stmt, "params_end": j}
                if k < len(code) and code[k] == "{":
                    e, d = k + 1, 1
                    while e < len(code) and d:
                        d += (code[e] == "{") - (code[e] == "}")
                        e += 1
                    entry.update(body_start=k, body_end=e)
                    out.append(entry)
                    i, stmt = e, e
                    continue
                out.append(entry)
            i = j
            continue
        i += 1
    return out


def profile_original(spec: dict, work: str, names: list[str]) -> dict:
    """Exact inclusive instruction count of each named function in the golden program.

    One callgrind run per function, with collection switched on only while that function
    is active (client requests inserted at its body; see compute_share.py). This avoids
    callgrind's cycle-merged inclusive estimates."""
    from verifier import VerifyDescriptor
    from compute_share import _instrument, _defines
    desc = VerifyDescriptor.load(spec["verify"])
    absp = lambda p: p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)
    sources = [*map(absp, desc.sources), absp(desc.original_kernel)]
    texts = {src: open(src, errors="surrogateescape").read() for src in sources}
    base = [f"-std={desc.std}", "-O0", "-fno-inline", "-g", "-w", *desc.cxxflags, *[f"-D{d}" for d in desc.defines]]
    for header in desc.force_includes:
        base += ["-include", header]
    incs = list(dict.fromkeys([*(os.path.dirname(s) for s in sources), *map(absp, desc.include_dirs)]))
    for inc in incs:
        base += ["-I", inc]
    run_args = [a.replace("{root}", REPO_ROOT) for a in desc.run_args]
    q = lambda xs: " ".join(shlex.quote(x) for x in xs)
    os.makedirs(work, exist_ok=True)
    steps, located = [f"cd {shlex.quote(work)}"], {}
    for name in names:
        owners = [src for src, text in texts.items() if _defines(text, name)]
        if len(owners) != 1:
            continue                                   # not a uniquely defined source function
        src = owners[0]; located[name] = src
        copy = os.path.join(work, f"{name}__{os.path.basename(src)}")
        with open(copy, "w", errors="surrogateescape") as fh:
            fh.write(_instrument(texts[src], name, "hw"))
        build = [copy if s == src else s for s in sources]
        steps.append(f"g++ {q(base)} {q(build)} -lm -o g_{name} > build_{name}.log 2>&1")
        steps.append(f"mkdir -p run_{name} && (cd run_{name} && SHARPE_COLLECT=hw valgrind --tool=callgrind --collect-atstart=no "
                     f"--callgrind-out-file=../{name}.out ../g_{name} {q(run_args)} > /dev/null 2> ../valgrind_{name}.log)")
    mount = os.path.commonpath([REPO_ROOT, work, *sources, *incs])
    proc = subprocess.run(["docker", "run", "--rm", "--platform", "linux/arm64", "-v", f"{mount}:{mount}",
                           IMAGE, "bash", "-c", "set -e; " + "; ".join(steps)], capture_output=True, text=True)
    if proc.returncode:
        logs = "".join(open(os.path.join(work, f), errors="replace").read()[-1500:]
                       for f in os.listdir(work) if f.startswith(("build_", "valgrind_")))
        raise RuntimeError("profiling failed: " + (proc.stderr + logs)[-3000:])
    counts = {}
    for name in located:
        m = re.search(r"^(?:summary|totals):\s*(\d+)", open(os.path.join(work, f"{name}.out")).read(), re.MULTILINE)
        counts[name] = int(m.group(1)) if m else 0
    return counts


def select_hotspot(spec: dict, work: str) -> dict:
    from verifier import VerifyDescriptor
    entry = VerifyDescriptor.load(spec["verify"]).original_top
    source = open(os.path.join(REPO_ROOT, spec["input"]), errors="surrogateescape").read()
    defined = sorted({f["name"] for f in top_level_functions(source) if "body_start" in f})
    counts = profile_original(spec, work, defined if entry in defined else [*defined, entry])
    total = counts.get(entry)
    ranking = sorted(((n, c) for n, c in counts.items() if n in defined and n != entry), key=lambda x: -x[1])
    if not ranking or not total:
        raise RuntimeError(f"no hotspot candidate (entry={entry} count={total}, defined={sorted(defined)})")
    return {"entry": entry, "entry_instructions": total, "hotspot": ranking[0][0],
            "hotspot_instructions": ranking[0][1], "hotspot_share_of_entry": ranking[0][1] / total,
            "ranking": ranking[:8], "rule": "largest inclusive instruction count (callgrind, collection inside the function, -O0 -fno-inline) among input-file functions except the entry",
            "all_counts": counts}


def split(source: str, hotspot: str, entry: str) -> tuple[str, str]:
    """Mechanical HW/SW split; function bodies are copied verbatim.

    HW: input file keeping the bodies of the hotspot and the functions it calls
        (transitively); every other body is replaced by ';' (declaration kept).
    SW: whole input file without the hotspot body (its declaration stays, so the SW calls
        the HW); every other function except the entry is renamed by macros placed before
        the includes, which keeps header prototypes consistent and avoids duplicate symbols."""
    funcs = top_level_functions(source)
    defs = {f["name"]: f for f in funcs if "body_start" in f}
    if hotspot not in defs or sum(1 for f in funcs if f["name"] == hotspot and "body_start" in f) != 1:
        raise RuntimeError(f"hotspot '{hotspot}' must have exactly one definition")
    code = mask(source)
    keep, todo = set(), [hotspot]
    while todo:
        name = todo.pop()
        if name in keep:
            continue
        keep.add(name)
        f = defs[name]
        body = code[f["body_start"]:f["body_end"]]
        todo += [n for n in defs if n not in keep and re.search(r"\b" + re.escape(n) + r"\s*\(", body)]
    hw = source
    for f in sorted((f for f in defs.values() if f["name"] not in keep), key=lambda f: -f["body_start"]):
        hw = hw[:f["body_start"]] + ";" + hw[f["body_end"]:]
    h = defs[hotspot]
    names = sorted(set(defs) - {hotspot, entry})
    sw_body = source[:h["params_end"]] + ";" + source[h["body_end"]:]
    sw = "".join(f"#define {n} __sharpe_sw_{n}\n" for n in names) + sw_body
    return hw, sw


def evaluate(benchmark: str, spec: dict, out: str, sel: dict) -> dict:
    from verifier import verify_kernel
    from cosim import prepare, CosimUnavailable
    from bambu_evaluator import evaluate_with_bambu
    from compute_share import measure
    import shutil, time
    import benchmark_support as ra
    top = sel["hotspot"]
    result = {"benchmark": benchmark, "method": "profiling_extraction", "hw_top": top, "selection": sel, "stages": {}, "stage_seconds": {}}
    source = open(spec["input"], errors="surrogateescape").read()
    hw, sw = split(source, top, sel["entry"])
    kernel, host = os.path.join(out, "hw_kernel.cpp"), os.path.join(out, "sw_host.cpp")
    open(kernel, "w", errors="surrogateescape").write(hw); open(host, "w", errors="surrogateescape").write(sw)
    sizes = json.load(open(os.path.join(REPO_ROOT, "benchmarks", "hotspot_interface_sizes.json")))[benchmark].get(top, {})
    result["interface_sizes"] = sizes
    staged, backups = ra.stage_headers(benchmark)
    try:
        for name in os.listdir("."):
            if name.endswith(".h"):
                shutil.copy2(name, out)
        # The verbatim source may include the benchmark's own *_sw.h wrapper, which
        # stage_headers() skips because of its relative "../host/typedefs.h" include.
        # Provide it with that path flattened; no computation is changed.
        sw_dir = os.path.join(REPO_ROOT, "benchmarks", benchmark, "src", "sw")
        if os.path.isdir(sw_dir):
            for name in os.listdir(sw_dir):
                if name.endswith("_sw.h") and not os.path.exists(os.path.join(out, name)):
                    text = open(os.path.join(sw_dir, name), errors="surrogateescape").read()
                    text = re.sub(r'#\s*include\s*"(?:\.\./)+host/([^"]+)"', r'#include "\1"', text)
                    open(os.path.join(out, name), "w", errors="surrogateescape").write(text)
        t = time.monotonic()
        v = verify_kernel(kernel, top, spec["verify"], work_dir=os.path.join(out, "verify"), generated_host=host)
        result["stage_seconds"]["native_verification"] = time.monotonic() - t
        result["stages"]["native_verification"] = {"status": v.status, "detail": v.detail[:4000]}
        if not v.ok:
            result["status"] = "verification_failed"; return result
        t = time.monotonic()
        share = measure(kernel, top, spec["verify"], host, work_dir=os.path.join(out, "share"))
        result["stage_seconds"]["compute_share"] = time.monotonic() - t
        result["compute_share"] = share
        hls = os.path.join(out, "hls"); os.makedirs(hls, exist_ok=True)
        for name in os.listdir(out):
            if name.endswith(".h"):
                shutil.copy2(os.path.join(out, name), hls)
        shutil.copy2(kernel, os.path.join(hls, "top.cpp")); shutil.copy2(host, os.path.join(hls, "generated_sw.cpp"))
        t = time.monotonic()
        try:
            plan = prepare(os.path.join(hls, "top.cpp"), top, spec["verify"], os.path.join(hls, "generated_sw.cpp"),
                           REPO_ROOT, pointer_sizes=sizes)
        except CosimUnavailable as exc:
            result["stages"]["hls_cosim"] = {"status": "cosim_unavailable", "error": str(exc)}
            result["status"] = "cosim_unavailable"; return result
        r = evaluate_with_bambu(os.path.join(hls, "top.cpp"), top_fname=top, cosim=plan)
        result["stage_seconds"]["hls_cosim"] = time.monotonic() - t
        result["stages"]["hls_cosim"] = {k: v for k, v in r.items() if k != "error_log"}
        if r["status"] != "success":
            result["stages"]["hls_cosim"]["error_tail"] = (r.get("error_log") or "")[-4000:]
            result["status"] = "hls_or_cosim_failed"; return result
        result["qor"] = {k: r.get(k) for k in ("cycles", "rtl_executions", "rtl_avg_cycles", "static_control_steps",
                                               "states", "flip_flops", "dsps", "frequency", "estimated_area", "registers")}
        result["status"] = "pass"
        return result
    finally:
        ra.unstage_headers(staged, backups)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--selection", help="Reuse a saved hotspot_selection.json")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    import benchmark_support as ra
    spec = ra.BENCHMARKS[args.benchmark]
    out = os.path.abspath(os.path.join(args.out, args.benchmark))
    if os.path.exists(os.path.join(out, "result.json")):
        sys.exit(f"Refusing to overwrite {out}")
    os.makedirs(out, exist_ok=True)
    sel = json.load(open(args.selection)) if args.selection else select_hotspot(spec, os.path.join(out, "profile"))
    json.dump(sel, open(os.path.join(out, "hotspot_selection.json"), "w"), indent=2)
    if args.select_only:
        print(json.dumps({k: sel[k] for k in ("entry", "hotspot", "hotspot_share_of_entry")}))
        return 0
    result = evaluate(args.benchmark, spec, out, sel)
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=2, default=str)
    print(f"HOTSPOT {args.benchmark}: {result['status']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

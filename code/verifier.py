"""
verifier.py — Functional (C-simulation) verification for SHARPE partitions.

Purpose
-------
SHARPE's synthesis loop only proves that a kernel *compiles* in Bambu. It never
checks that the extracted HW kernel is *functionally equivalent* to the original
software. This module closes that gap using **native C simulation** — no Bambu,
no Vitis, only a host C++ compiler (g++).

How it works
------------
Given a benchmark "verify descriptor" (verify.json) that names the original
software testbench + kernel, the verifier performs a **differential test**:

  1. GOLDEN  : compile  host + ORIGINAL sw kernel   → run → capture output artifact.
  2. CANDIDATE: compile host + EXTRACTED hw kernel  → run → capture output artifact.
                (the extracted kernel's top function is macro-renamed to the
                 original top name via -D<kernel_top>=<original_top>, so it drops
                 straight into the host without signature parsing.)
  3. COMPARE : diff the two artifacts. Identical ⇒ PASS, else ⇒ MISMATCH.

Because HLS pragmas (pipeline/unroll/…) do not change functionality, verifying
the extracted kernel **once, right after partitioning** is sufficient to catch a
wrong or degenerate ("empty shell") partition before any Bambu time is spent.

Descriptor schema (benchmarks/<name>/verify.json)
-------------------------------------------------
{
  "name":            "3d-rendering",
  "sources":         ["path/to/host.cpp", "path/to/utils.cpp", ...],  # testbench
  "original_kernel": "path/to/rendering_sw.cpp",                       # golden kernel
  "original_top":    "rendering_sw",                                   # entry symbol
  "include_dirs":    ["path/to/host", "path/to/sw"],
  "defines":         ["SW"],                                           # -D flags
    "abs_tol":         0.0,                                              # optional abs tolerance
    "rel_tol":         0.0,                                              # optional rel tolerance
    "compare_keys":    [],                                               # optional labeled metrics to compare
  "output_artifact": "outputs.txt",                                    # file the run writes
  "compiler":        "g++",                                            # optional
  "std":             "c++14"                                           # optional
}

All paths are resolved relative to the repository root (the process CWD).

Comparison policy (precedence)
------------------------------
  0. compare_keys + metric_abs_tol/metric_rel_tol → metrics use the metric
                             tolerances; all other numeric tokens use abs_tol/rel_tol.
  1. compare_keys present  → compare ONLY those labeled "LABEL: value" metrics
                             with abs_tol/rel_tol (task-quality oracle; ignores
                             volatile intermediates like model weights).
  2. abs_tol/rel_tol > 0   → compare every numeric token with tolerance.
  3. otherwise             → exact byte diff (default).


Usage (standalone)
------------------
    python verifier.py <extracted_kernel.cpp> <kernel_top_name> <verify.json>
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from typing import List, Optional


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------
@dataclass
class VerifyResult:
    status: str                       # "pass" | "mismatch" | "compile_error" | "run_error" | "skipped"
    detail: str = ""                  # human-readable diagnostic (diff / compiler log)
    golden_artifact: str = ""         # path to captured golden output (if produced)
    candidate_artifact: str = ""      # path to captured candidate output (if produced)

    @property
    def ok(self) -> bool:
        return self.status == "pass"


# ---------------------------------------------------------------------------
# Descriptor
# ---------------------------------------------------------------------------
@dataclass
class VerifyDescriptor:
    name: str
    sources: List[str]
    original_kernel: str
    original_top: str
    candidate_sources: Optional[List[str]] = None
    partition_mode: str = "kernel"
    language: str = "c++"
    include_dirs: List[str] = field(default_factory=list)
    defines: List[str] = field(default_factory=list)
    force_includes: List[str] = field(default_factory=list)
    run_args: List[str] = field(default_factory=list)
    cxxflags: List[str] = field(default_factory=list)
    abs_tol: Optional[float] = None
    rel_tol: Optional[float] = None
    compare_keys: List[str] = field(default_factory=list)
    metric_abs_tol: Optional[float] = None
    metric_rel_tol: Optional[float] = None
    output_artifact: str = "outputs.txt"
    compiler: str = "g++"
    std: str = "c++14"

    @staticmethod
    def load(path: str) -> "VerifyDescriptor":
        with open(path) as fh:
            raw = json.load(fh)
        missing = [k for k in ("sources", "original_kernel", "original_top") if k not in raw]
        if missing:
            raise ValueError(f"verify.json missing required keys: {missing}")
        return VerifyDescriptor(
            name=raw.get("name", os.path.basename(os.path.dirname(os.path.abspath(path)))),
            sources=raw["sources"],
            candidate_sources=raw.get("candidate_sources"),
            partition_mode=raw.get("partition_mode", "kernel"),
            language=raw.get("language", "c++"),
            original_kernel=raw["original_kernel"],
            original_top=raw["original_top"],
            include_dirs=raw.get("include_dirs", []),
            defines=raw.get("defines", ["SW"]),
            force_includes=raw.get("force_includes", []),
            run_args=raw.get("run_args", []),
            cxxflags=raw.get("cxxflags", []),
            abs_tol=raw.get("abs_tol"),
            rel_tol=raw.get("rel_tol"),
            compare_keys=raw.get("compare_keys", []),
            metric_abs_tol=raw.get("metric_abs_tol"),
            metric_rel_tol=raw.get("metric_rel_tol"),
            output_artifact=raw.get("output_artifact", "outputs.txt"),
            compiler=raw.get("compiler", "g++"),
            std=raw.get("std", "c++14"),
        )


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------
def _compile_and_run(
    desc: VerifyDescriptor,
    kernel_file: str,
    build_dir: str,
    extra_defines: Optional[List[str]] = None,
    label: str = "build",
) -> tuple[bool, str, Optional[str]]:
    """Compile (testbench sources + kernel_file) and run the binary.

    Returns (ok, log, artifact_path).
    - ok=False on compile or run failure (log carries the reason).
    - artifact_path is the captured output file, or None if it was not produced.
    """
    os.makedirs(build_dir, exist_ok=True)
    binary = os.path.join(build_dir, f"{desc.name}_{label}")

    cmd: List[str] = [desc.compiler, f"-std={desc.std}", "-O0", "-w"]
    cmd += list(desc.cxxflags)
    for d in desc.defines + (extra_defines or []):
        cmd.append(f"-D{d}")
    for header in desc.force_includes:
        cmd += ["-include", header]
    for inc in desc.include_dirs:
        cmd += ["-I", inc]
    sources = desc.candidate_sources if label == "candidate" and desc.candidate_sources is not None else desc.sources
    cmd += list(sources)
    cmd.append(kernel_file)
    cmd += ["-lm", "-o", binary]

    try:
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False, f"[{label}] compile failed: timeout after 120s", None
    if comp.returncode != 0:
        return False, f"[{label}] compile failed:\n{comp.stderr[-4000:]}", None

    # Run inside build_dir so the output artifact lands there.
    root = os.getcwd()
    run_args = [a.replace("{root}", root) for a in desc.run_args]
    try:
        run = subprocess.run(
            [os.path.abspath(binary), *run_args], cwd=build_dir,
            capture_output=True, text=True, timeout=600,
        )
    except subprocess.TimeoutExpired:
        return False, f"[{label}] run timeout after 600s", None
    artifact = os.path.join(build_dir, desc.output_artifact)
    if run.returncode != 0:
        return False, f"[{label}] run exited {run.returncode}:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}", (
            artifact if os.path.exists(artifact) else None
        )
    if not os.path.exists(artifact):
        return False, f"[{label}] run produced no artifact '{desc.output_artifact}'.", None
    return True, f"[{label}] ok", artifact


def _diff(golden: str, candidate: str, max_lines: int = 30) -> str:
    """Return a unified-diff snippet (empty string if identical).

    Falls back to a binary byte-comparison when either artifact is not valid
    UTF-8 text (e.g. a binary `.flo` optical-flow output).
    """
    with open(golden, "rb") as f:
        g_bytes = f.read()
    with open(candidate, "rb") as f:
        c_bytes = f.read()
    if g_bytes == c_bytes:
        return ""
    try:
        g = g_bytes.decode("utf-8").splitlines(keepends=True)
        c = c_bytes.decode("utf-8").splitlines(keepends=True)
    except UnicodeDecodeError:
        # Binary artifacts: report first differing byte offset.
        n = min(len(g_bytes), len(c_bytes))
        off = next((i for i in range(n) if g_bytes[i] != c_bytes[i]), n)
        return (
            f"Binary artifacts differ: golden={len(g_bytes)} bytes, "
            f"candidate={len(c_bytes)} bytes; first difference at byte {off}."
        )
    import difflib
    diff = list(difflib.unified_diff(g, c, fromfile="golden", tofile="candidate", n=1))
    return "".join(diff[:max_lines])


_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _extract_float_tokens(path: str) -> List[float]:
    with open(path) as fh:
        text = fh.read()
    vals: List[float] = []
    for m in _FLOAT_RE.finditer(text):
        try:
            vals.append(float(m.group(0)))
        except ValueError:
            continue
    return vals


def _numeric_compare(golden: str, candidate: str, abs_tol: float, rel_tol: float) -> tuple[bool, str]:
    """Compare numeric tokens with absolute + relative tolerance."""
    for path in (golden, candidate):
        with open(path) as stream:
            text = stream.read()
        if re.search(r"(?i)(?<![a-z])(?:nan|[-+]?inf(?:inity)?)(?![a-z])", text):
            return False, "Nonfinite numeric output is not accepted by tolerance comparison."
    g_vals = _extract_float_tokens(golden)
    c_vals = _extract_float_tokens(candidate)
    if any(not math.isfinite(value) for value in [*g_vals, *c_vals]):
        return False, "Nonfinite numeric output is not accepted by tolerance comparison."
    if len(g_vals) != len(c_vals):
        return False, f"Numeric token count mismatch: golden={len(g_vals)} candidate={len(c_vals)}"
    if not g_vals:
        return False, "No numeric tokens found for tolerance-based comparison."

    bad_count = 0
    worst_idx = -1
    worst_abs = -1.0
    worst_rel = -1.0
    samples: List[str] = []
    for i, (gv, cv) in enumerate(zip(g_vals, c_vals)):
        abs_err = abs(cv - gv)
        rel_err = abs_err / max(abs(gv), 1.0)
        limit = abs_tol + rel_tol * abs(gv)
        if abs_err > limit:
            bad_count += 1
            if len(samples) < 8:
                samples.append(
                    f"idx={i} golden={gv:.9g} candidate={cv:.9g} "
                    f"abs_err={abs_err:.6g} rel_err={rel_err:.6g} limit={limit:.6g}"
                )
        if abs_err > worst_abs:
            worst_idx = i
            worst_abs = abs_err
            worst_rel = rel_err

    if bad_count:
        return False, (
            f"Numeric tolerance mismatch: {bad_count}/{len(g_vals)} exceeded "
            f"abs_tol={abs_tol} rel_tol={rel_tol}. "
            f"Worst idx={worst_idx} abs_err={worst_abs:.6g} rel_err={worst_rel:.6g}.\n"
            + "\n".join(samples)
        )

    return True, (
        f"Numeric equivalence passed with abs_tol={abs_tol} rel_tol={rel_tol}; "
        f"checked {len(g_vals)} values."
    )


def _extract_labeled_values(path: str, keys: List[str]) -> tuple[dict, List[str]]:
    """Extract the first numeric value following each ``<key>:`` label.

    Returns (found, missing) where ``found`` maps key -> float and ``missing``
    lists keys that were not present in the artifact. Keys are matched
    literally (whitespace-insensitive around the colon), so a benchmark can
    name any labeled quality metric it prints, e.g. "Testing Error".
    """
    with open(path) as fh:
        text = fh.read()
    found: dict = {}
    missing: List[str] = []
    for key in keys:
        pat = re.compile(re.escape(key) + r"\s*[:=]\s*(" + _FLOAT_RE.pattern + r")")
        m = pat.search(text)
        if m is None:
            missing.append(key)
            continue
        try:
            found[key] = float(m.group(1))
        except ValueError:
            missing.append(key)
    return found, missing


def _compare_labeled_metrics(
    golden: str,
    candidate: str,
    keys: List[str],
    abs_tol: float,
    rel_tol: float,
) -> tuple[bool, str]:
    """Compare only the named labeled metrics with absolute + relative tolerance.

    This is the task-quality policy: instead of diffing every number in the
    artifact (e.g. volatile model weights), it compares just the labeled
    quality metrics a benchmark declares in ``compare_keys`` (e.g. accuracy /
    error / TPR / FPR). Robust to approximation-based kernel repairs that keep
    task quality but perturb intermediate values.
    """
    g_found, g_missing = _extract_labeled_values(golden, keys)
    c_found, c_missing = _extract_labeled_values(candidate, keys)
    if g_missing:
        return False, f"compare_keys not found in GOLDEN artifact: {g_missing}"
    if c_missing:
        return False, f"compare_keys not found in CANDIDATE artifact: {c_missing}"

    bad: List[str] = []
    checked: List[str] = []
    for key in keys:
        gv, cv = g_found[key], c_found[key]
        abs_err = abs(cv - gv)
        limit = abs_tol + rel_tol * abs(gv)
        checked.append(f"{key}: golden={gv:.6g} candidate={cv:.6g} abs_err={abs_err:.6g} limit={limit:.6g}")
        if abs_err > limit:
            bad.append(checked[-1])

    if bad:
        return False, (
            f"Metric mismatch: {len(bad)}/{len(keys)} exceeded "
            f"abs_tol={abs_tol} rel_tol={rel_tol}.\n" + "\n".join(bad)
        )
    return True, (
        f"Task-metric equivalence passed with abs_tol={abs_tol} rel_tol={rel_tol}; "
        f"checked {len(keys)} metrics.\n" + "\n".join(checked)
    )


def _split_metric_lines(path: str, keys: List[str], out_path: str) -> None:
    """Write a copy of an artifact without the lines that carry labeled metrics."""
    with open(path) as fh:
        lines = fh.readlines()
    pattern = re.compile("|".join(re.escape(k) + r"\s*[:=]" for k in keys))
    with open(out_path, "w") as fh:
        fh.writelines(line for line in lines if not pattern.search(line))


def compare_artifacts(desc: "VerifyDescriptor", golden: str, candidate: str) -> tuple[bool, str, str]:
    """Apply the descriptor's comparison policy. Returns (ok, detail, policy).

    Policies (precedence):
      split        compare_keys + metric_abs_tol/metric_rel_tol: labeled metrics use
                   the metric tolerances; every other numeric token uses abs_tol/rel_tol.
      task_metric  compare_keys only: labeled metrics with abs_tol/rel_tol.
      numeric      abs_tol/rel_tol > 0: every numeric token with tolerance.
      exact        byte-identical artifacts.
    """
    abs_tol = float(desc.abs_tol or 0.0)
    rel_tol = float(desc.rel_tol or 0.0)
    if desc.compare_keys and (desc.metric_abs_tol is not None or desc.metric_rel_tol is not None):
        m_ok, m_detail = _compare_labeled_metrics(
            golden, candidate, desc.compare_keys,
            abs_tol=float(desc.metric_abs_tol or 0.0), rel_tol=float(desc.metric_rel_tol or 0.0))
        g_rest, c_rest = golden + ".values", candidate + ".values"
        _split_metric_lines(golden, desc.compare_keys, g_rest)
        _split_metric_lines(candidate, desc.compare_keys, c_rest)
        v_ok, v_detail = _numeric_compare(g_rest, c_rest, abs_tol=abs_tol, rel_tol=rel_tol)
        return m_ok and v_ok, "Metrics: " + m_detail + "\nValues: " + v_detail, "split"
    if desc.compare_keys:
        ok, detail = _compare_labeled_metrics(golden, candidate, desc.compare_keys,
                                              abs_tol=abs_tol, rel_tol=rel_tol)
        return ok, detail, "task_metric"
    if abs_tol > 0.0 or rel_tol > 0.0:
        ok, detail = _numeric_compare(golden, candidate, abs_tol=abs_tol, rel_tol=rel_tol)
        return ok, detail, "numeric"
    diff = _diff(golden, candidate)
    return (not diff), (diff or "Functional equivalence verified against golden reference."), "exact"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def verify_kernel(
    kernel_file: str,
    kernel_top: str,
    descriptor_path: Optional[str],
    work_dir: Optional[str] = None,
    generated_host: Optional[str] = None,
) -> VerifyResult:
    """Verify that `kernel_file` (top function `kernel_top`) is functionally
    equivalent to the descriptor's original software kernel via native C-sim.

    If descriptor_path is None or missing, verification is *skipped* (non-fatal)
    so the pipeline retains its previous behaviour when no oracle is available.
    """
    if not descriptor_path:
        return VerifyResult(status="skipped",
                            detail=f"No verify descriptor found ({descriptor_path}). "
                                   "Functional verification skipped.")

    if not os.path.isfile(descriptor_path):
        return VerifyResult(status="descriptor_error", detail=f"Missing explicit descriptor: {descriptor_path}")

    try:
        desc = VerifyDescriptor.load(descriptor_path)
    except (ValueError, json.JSONDecodeError) as exc:
        return VerifyResult(status="descriptor_error", detail=f"Invalid verify.json: {exc}")

    if shutil.which(desc.compiler) is None:
        return VerifyResult(status="environment_error", detail=f"Compiler unavailable: {desc.compiler}")
    # Sanity: all referenced sources must exist.
    for p in [desc.original_kernel, *desc.sources]:
        if not os.path.exists(p):
            return VerifyResult(status="descriptor_error",
                                detail=f"Descriptor references missing file: {p}")

    base = work_dir or tempfile.mkdtemp(prefix="sharpe_verify_")
    golden_dir = os.path.join(base, "golden")
    cand_dir = os.path.join(base, "candidate")

    # 1) GOLDEN — original software kernel.
    g_ok, g_log, g_art = _compile_and_run(desc, desc.original_kernel, golden_dir, label="golden")
    if not g_ok:
        # A broken golden is an environment problem, not a partition failure.
        return VerifyResult(status="golden_error",
                            detail=f"Could not build/run golden reference.\n{g_log}")

    # Application mode links the generated software and the actual selected
    # hardware top. The independent golden retains the original CPU sources.
    if desc.partition_mode == "application":
        if not generated_host or not os.path.isfile(generated_host):
            return VerifyResult(status="descriptor_error", detail="Application verification requires generated SW host.")
        if desc.candidate_sources is None:
            return VerifyResult(status="descriptor_error", detail="Application mode requires explicit candidate_sources (driver only, or [] for generated main).")
        from partition_verifier import prepare_application_candidate
        try:
            candidate, checked_kernel = prepare_application_candidate(
                desc, kernel_file, kernel_top, generated_host, base)
        except ValueError as exc:
            return VerifyResult(status="partition_error", detail=str(exc))
        c_ok, c_log, c_art = _compile_and_run(candidate, kernel_file, cand_dir, label="candidate")
        if c_ok:
            from partition_verifier import check_application_execution
            problem = check_application_execution(candidate, kernel_file, kernel_top,
                                                   generated_host, base, g_art)
            if problem:
                return VerifyResult(status="partition_error", detail=problem,
                                    golden_artifact=g_art or "", candidate_artifact=c_art or "")
    elif desc.partition_mode == "kernel":
        rename_def = [f"{kernel_top}={desc.original_top}"] if kernel_top and kernel_top != desc.original_top else None
        c_ok, c_log, c_art = _compile_and_run(
            desc, kernel_file, cand_dir, extra_defines=rename_def, label="candidate")
    else:
        return VerifyResult(status="descriptor_error", detail="Unknown partition_mode: " + desc.partition_mode)
    if not c_ok:
        status = "compile_error" if "compile failed" in c_log else "run_error"
        return VerifyResult(status=status, detail=c_log,
                            golden_artifact=g_art or "", candidate_artifact=c_art or "")

    # 3) COMPARE (policy precedence documented in compare_artifacts).
    ok, detail, policy = compare_artifacts(desc, g_art, c_art)
    if not ok:
        label = {"split": "metrics + values", "task_metric": "task metrics",
                 "numeric": "numeric tolerance", "exact": "unified diff"}[policy]
        return VerifyResult(status="mismatch",
                            detail=f"Functional MISMATCH vs golden ({label}):\n" + detail,
                            golden_artifact=g_art, candidate_artifact=c_art)
    return VerifyResult(status="pass", detail=detail,
                        golden_artifact=g_art, candidate_artifact=c_art)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="SHARPE functional (C-sim) verifier")
    ap.add_argument("kernel_file", help="Extracted HW kernel .cpp/.c file")
    ap.add_argument("kernel_top", help="Top function name in the kernel file")
    ap.add_argument("descriptor", help="Path to benchmark verify.json")
    ap.add_argument("--work-dir", default=None, help="Directory for build artifacts")
    ap.add_argument("--generated-host", default=None, help="Generated SW source for application mode")
    args = ap.parse_args()

    res = verify_kernel(args.kernel_file, args.kernel_top, args.descriptor, args.work_dir,
                        generated_host=args.generated_host)
    print(f"[verify] status = {res.status}")
    if res.detail:
        print(res.detail)
    sys.exit(0 if res.status in ("pass", "skipped") else 1)


if __name__ == "__main__":
    main()

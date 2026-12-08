#!/usr/bin/env python3
"""
run_full_sharpe.py — one-command reproduction of the full SHARPE pipeline.

Runs the complete SHARPE flow on every benchmark, straight from the
prepared application inputs selected in ``benchmark_support.py``,
and writes a QoR summary. Intended for reviewers who just want to reproduce the
headline numbers:

    python run_full_sharpe.py                       # all benchmarks
    python run_full_sharpe.py --dry-run             # print the commands only
    python run_full_sharpe.py --benchmarks digit-recognition,spam-filter
    python run_full_sharpe.py --no-refine-ctc       # disable CTC refinement

By default the driver runs SHARPE with iterative CTC refinement enabled
(``--refine-ctc``): the Mapper is re-invoked under estimated-CTC feedback and the
lowest-CTC verified partition is kept before the final DSE. Pass
``--no-refine-ctc`` to stop refinement after the first verified partition.

Outputs:
    runs_full/<benchmark>/run.log          full SHARPE stdout+stderr
    runs_full/<benchmark>/run_*/work_.../ DSE work dir (results.csv)
    runs_full/<benchmark>/run_*/dse_logs/ complete child stdout/stderr
    runs_full/<benchmark>/output_final/    final chosen design (copy of output/)
    runs_full/<benchmark>/partition_metrics.json  per-round estimated CTC trajectory
    runs_full/summary.csv                  one row per benchmark

The nine paper benchmarks, header staging and result selection are defined in
benchmark_support.py and shared by the full and baseline runners.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
import tempfile
import json
from datetime import datetime, timezone
import hashlib
import dotenv
from llm_client import configured_model
dotenv.load_dotenv()

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
# Shared paper benchmark inputs, header staging and result selection.
import benchmark_support as ra  # noqa: E402

OUT_ROOT = os.path.join(REPO_ROOT, "runs_full")


def archive_outputs(source, destination):
    """Archive only this invocation's published files when a manifest exists."""
    manifest = os.path.join(source, "artifacts.json")
    if not os.path.exists(manifest):
        shutil.copytree(source, destination)
        return
    os.makedirs(destination, exist_ok=True)
    names = list(json.load(open(manifest))["files"]) + ["artifacts.json"]
    for name in names:
        os.makedirs(os.path.dirname(os.path.join(destination, name)), exist_ok=True)
        shutil.copy2(os.path.join(source, name), os.path.join(destination, name))


def run_one(benchmark: str, dry_run: bool, extra_args: list[str] | None = None,
            output_root: str | None = None, label: str = "full") -> dict:
    spec = ra.BENCHMARKS[benchmark]
    outdir = os.path.join(output_root or OUT_ROOT, benchmark)
    os.makedirs(outdir, exist_ok=True)

    cmd = [sys.executable, "sharpe.py", spec["input"], "--verify", spec["verify"]]
    if extra_args:
        cmd += extra_args

    print(f"\n=== [{label}] {benchmark} ===")
    print("    " + " ".join(cmd))
    if dry_run:
        return {"benchmark": benchmark, "exit_code": "", "seconds": "",
                "synthesizable": "", **{k: "" for k in ra.QOR_KEYS}}

    # Fail before any paid API requests if the synthesis backend is unavailable.
    subprocess.run(["docker", "info"], check=True, capture_output=True, text=True)
    subprocess.run(["docker", "image", "inspect", "agostini01/soda"],
                   check=True, capture_output=True, text=True)

    # src/config.py creates work_<benchmark>_<timestamp> under this invocation.
    env = dict(os.environ)
    # Each invocation gets an exclusive namespace, including retries. Never
    # select QoR from historical work_* directories in the benchmark folder.
    run_dir = tempfile.mkdtemp(prefix="run_", dir=outdir)
    env["WORK_DIR"] = run_dir
    env["SHARPE_OUTPUT_DIR"] = os.path.join(run_dir, "output")
    env["SHARPE_RUN_ID"] = os.path.basename(run_dir)
    env["SHARPE_BENCHMARK"] = benchmark
    env["SHARPE_USAGE_FILE"] = os.path.join(run_dir, "api_usage.jsonl")
    metadata = {"run_id": env["SHARPE_RUN_ID"], "benchmark": benchmark, "configuration": label,
                "command": cmd, "started_utc": datetime.now(timezone.utc).isoformat(),
                "mapper_model": configured_model("mapper"), "dse_model": configured_model("dse"),
                "reasoning_effort": os.getenv("SHARPE_REASONING_EFFORT", "low"),
                "hls_workers": int(os.getenv("SHARPE_MAX_WORKERS", "1")),
                "docker_image": "agostini01/soda",
                "hls_point_budget_per_attempt": int(os.getenv("SHARPE_HLS_POINT_BUDGET", "32")),
                "hls_timeout_seconds": float(os.getenv("SHARPE_HLS_TIMEOUT_SEC", "600"))}
    input_path = os.path.join(REPO_ROOT, spec["input"])
    if os.path.isfile(input_path):
        metadata["input_sha256"] = hashlib.sha256(open(input_path, "rb").read()).hexdigest()
    metadata_path = os.path.join(run_dir, "run_metadata.json")
    with open(metadata_path, "w") as fh:
        json.dump(metadata, fh, indent=2)

    # Stage the benchmark's Bambu-compatible headers into the repo root so the
    # Mapper's extracted kernel and the Bambu top.c both resolve the right types.
    staged, backups = ra.stage_headers(benchmark)
    # Start each benchmark with a fresh CTC history so partition_metrics.json
    # holds only this benchmark's per-round estimated CTC.
    pm_root = os.path.join(REPO_ROOT, "partition_metrics.json")
    if os.path.exists(pm_root):
        os.remove(pm_root)
    log_path = os.path.join(outdir, "run.log")
    previous_output = os.path.join(REPO_ROOT, "output")
    if os.path.isdir(previous_output):
        shutil.copytree(previous_output, os.path.join(run_dir, "output_before"))
    t0 = time.time()
    try:
        with open(log_path, "w") as logf:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env,
                                  stdout=logf, stderr=subprocess.STDOUT, text=True)
    except BaseException as exc:
        metadata.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                        seconds=round(time.time()-t0, 1), status="driver_error",
                        error_type=type(exc).__name__)
        with open(metadata_path, "w") as fh:
            json.dump(metadata, fh, indent=2)
        raise
    finally:
        ra.unstage_headers(staged, backups)
    seconds = round(time.time() - t0, 1)
    exit_code = proc.returncode
    metadata.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=seconds,
                    exit_code=exit_code)
    with open(metadata_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    usage_file = env["SHARPE_USAGE_FILE"]
    if os.path.exists(usage_file):
        from scripts.summarize_usage import summarize
        with open(os.path.join(run_dir, "usage_summary.json"), "w") as fh:
            json.dump(summarize([usage_file]), fh, indent=2)
    synthesizable = (exit_code == 0)

    # Archive the final chosen design (output/ is overwritten by each run).
    src_out = env["SHARPE_OUTPUT_DIR"]
    if synthesizable and os.path.isdir(src_out):
        dst_out = os.path.join(outdir, "output_final")
        shutil.rmtree(dst_out, ignore_errors=True)
        archive_outputs(src_out, dst_out)

    # Preserve this benchmark's per-round computed CTC (tab:partitioning data).
    if os.path.exists(pm_root):
        shutil.copy(pm_root, os.path.join(outdir, "partition_metrics.json"))

    if synthesizable and os.path.isdir(src_out):
        archive_outputs(src_out, os.path.join(run_dir, "output_final"))
    shutil.copy2(log_path, os.path.join(run_dir, "run.log"))
    if os.path.exists(pm_root):
        shutil.copy2(pm_root, os.path.join(run_dir, "partition_metrics.json"))
    best = ra.best_row_from_results(os.path.join(run_dir, "work_*", "results.csv"))
    qor = {k: (best.get(k, "") if best else "") for k in ra.QOR_KEYS}
    with open(os.path.join(run_dir, "summary.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["benchmark", "exit_code", "seconds", "synthesizable"] + ra.QOR_KEYS)
        writer.writeheader()
        writer.writerow({"benchmark": benchmark, "exit_code": exit_code,
                         "seconds": seconds, "synthesizable": synthesizable, **qor})
    print(f"    Run artifacts: {run_dir}")

    print(f"    exit={exit_code}  synthesizable={synthesizable}  "
          f"{seconds}s  best_cycles={qor.get('cycles','')}")
    return {"benchmark": benchmark, "exit_code": exit_code, "seconds": seconds,
            "synthesizable": synthesizable, **qor}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the full (un-ablated) SHARPE pipeline on all benchmarks.")
    p.add_argument("--benchmarks", default=",".join(ra.BENCHMARKS),
                   help="Comma-separated benchmarks (default: all).")
    p.add_argument("--model", default=None, help="Model override, e.g. gpt-4o or gpt-6-luna.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the commands without executing them.")
    # CTC refinement is ON by default: normal runs keep the lowest estimated CTC.
    p.add_argument("--refine-ctc", dest="refine_ctc", action="store_true", default=True,
                   help="Iteratively refine the partition and keep the lowest "
                        "estimated CTC (default: on).")
    p.add_argument("--no-refine-ctc", dest="refine_ctc", action="store_false",
                   help="Disable CTC refinement; stop at the first verified "
                        "partition (legacy single-pass).")
    p.add_argument("--outer-iters", type=int, default=None,
                   help="Override sharpe.py --outer-iters (max Mapper re-partition "
                        "rounds; higher = deeper CTC search).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.model:
        os.environ["SHARPE_MODEL"] = args.model
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in benchmarks:
        if b not in ra.BENCHMARKS:
            sys.exit(f"Unknown benchmark '{b}'. Choices: {', '.join(ra.BENCHMARKS)}")

    extra_args: list[str] = []
    if args.refine_ctc:
        extra_args.append("--refine-ctc")
    if args.outer_iters is not None:
        extra_args += ["--outer-iters", str(args.outer_iters)]

    os.makedirs(OUT_ROOT, exist_ok=True)
    rows = [run_one(b, args.dry_run, extra_args) for b in benchmarks]

    if args.dry_run:
        return

    summary_path = os.path.join(OUT_ROOT, "summary.csv")
    fieldnames = ["benchmark", "exit_code", "seconds", "synthesizable"] + ra.QOR_KEYS
    with open(summary_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"\nSummary written to {summary_path}")
    for r in rows:
        print(f"  {r['benchmark']:<17} synth={str(r['synthesizable']):<5} "
              f"cycles={r.get('cycles','')}  dsp={r.get('DSP utilization','')}")

    if any(r["exit_code"] != 0 for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()

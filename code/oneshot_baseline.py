#!/usr/bin/env python3
"""One-shot baseline: all SHARPE agent instructions condensed into ONE prompt, ONE model call.

The model receives the same application source, staged headers, verification
contract, Mapper constraints, Repair rules and DSE (pragma) knowledge that the
SHARPE agents use, and must return the complete SW/HW partition, including any
optional `#pragma HLS unroll` directives, in a single response.

The output is then only evaluated, never fed back:
  1. parse the JSON response            (failure -> parse_error)
  2. native application verification   (same verifier/descriptor as SHARPE)
  3. Bambu synthesis + RTL co-simulation (same evaluator, -m64, same limits)
API transport errors are retried by llm_client under the shared policy; a bad
model output is never regenerated.

Usage:
  python oneshot_baseline.py --benchmark heterobench-convolutional-neural-network --out runs_revision/oneshot_x
  python oneshot_baseline.py --benchmark ... --out ... --dry-run          # write the prompt only, no API
  python oneshot_baseline.py --benchmark ... --out ... --response-file r.json  # evaluate a given response, no API
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import dotenv

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)
dotenv.load_dotenv(os.path.join(REPO_ROOT, ".env"))


def knowledge_database() -> dict:
    """Read KNOWLEDGE_DATABASE from src/config.py without importing it (import parses argv)."""
    tree = ast.parse(open(os.path.join(REPO_ROOT, "src", "config.py")).read())
    namespace = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in ("REPAIR_INSTRUCTION", "KNOWLEDGE_DATABASE")
                                                for t in node.targets):
            exec(compile(ast.Module([node], []), "config.py", "exec"), namespace)
    return namespace["KNOWLEDGE_DATABASE"]


def load_util_function(name: str):
    """Load one function from src/util.py without importing it (its import parses argv)."""
    import re
    tree = ast.parse(open(os.path.join(REPO_ROOT, "src", "util.py")).read())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"re": re}
    exec(compile(ast.Module([node], []), "util.py", "exec"), namespace)
    return namespace[name]


def build_prompt(source_code: str) -> tuple[str, str]:
    import sharpe as S
    kb = knowledge_database()
    # Rules 3-7 (what to do about unsupported constructs); rules 1-2 and 8 concern editing an existing kernel.
    rules = S._KERNEL_REPAIR_SYSTEM_PROMPT.split("STRICT RULES:", 1)[1]
    repair_rules = "\n" + rules[rules.index("3. UNSUPPORTED"):rules.index("\n8. The output MUST")]
    system = S.build_mapper_base_prompt() + f"""

==================== SINGLE-PASS GENERATION ====================
This is a SINGLE attempt. There is no compiler feedback, no verification feedback,
no repair round and no design-space exploration after your answer. Your output is
compiled, functionally verified against the original program, synthesized with the
open-source Bambu HLS compiler (PandA 2024.10) and RTL co-simulated exactly as written.
Therefore the HW kernel you return must ALREADY be synthesizable by Bambu and
functionally equivalent to the original computation.

SYNTHESIZABILITY RULES (normally applied by SHARPE's Repair Agent after a Bambu error;
apply them up front):{repair_rules}
{S._available_kernel_headers()}

OPTIONAL MICRO-ARCHITECTURE PRAGMAS (normally chosen by SHARPE's DSE agents):
- Bambu loop unrolling: write `#pragma HLS unroll factor=N` on its own line IMMEDIATELY
  before a `for` loop in hw_kernel_code (put any loop label on the line above the pragma).
  N=1 or no pragma means no unrolling.
- This Bambu backend supports loop unrolling only: do not emit pipeline, dataflow,
  array-partition or tiling pragmas.
""" + "\n".join(kb["parallel"][1:]) + "\n" + "\n".join(kb["objective"]) + """
- `cycles` is the total RTL co-simulation cycle count of the HW top over the whole
  application run. Choose unroll factors only if you expect them to reduce it.

OUTPUT: the same single JSON object described above (hw_kernel_name, hw_kernel_code,
sw_host_code, sw_reasoning, extracted_interfaces, est_ops), plus one extra key
"hls_pragmas": a list of short strings describing every pragma you inserted (empty list if none).
"""
    user = f"Partition the following C/C++ code:\n\n```cpp\n{source_code}\n```"
    return system, user


def configure_contract(descriptor: str) -> dict:
    """Same environment contract that sharpe.main() derives from the descriptor."""
    contract = json.load(open(descriptor))
    mode = contract.get("partition_mode", "kernel")
    os.environ["SHARPE_PARTITION_MODE"] = mode
    os.environ["SHARPE_APPLICATION_ENTRY"] = contract["original_top"]
    if mode == "kernel":
        os.environ["SHARPE_VERIFY_TOP"] = contract["original_top"]
    else:
        os.environ.pop("SHARPE_VERIFY_TOP", None)
    os.environ["SHARPE_KERNEL_LANGUAGE"] = contract.get("language", "c++")
    os.environ["SHARPE_VERIFY_DESCRIPTOR"] = os.path.abspath(descriptor)
    return contract


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", required=True, help="Output root; a <benchmark>/ subdirectory is created")
    ap.add_argument("--dry-run", action="store_true", help="Write the prompt and stop (no API call)")
    ap.add_argument("--response-file", help="Evaluate this saved model response instead of calling the API")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    import benchmark_support as ra
    spec = ra.BENCHMARKS[args.benchmark]
    out = os.path.abspath(os.path.join(args.out, args.benchmark))
    if os.path.exists(os.path.join(out, "result.json")):
        sys.exit(f"Refusing to overwrite an existing result: {out}")
    os.makedirs(out, exist_ok=True)
    os.environ["WORK_DIR"] = out
    os.environ["SHARPE_USAGE_FILE"] = os.path.join(out, "api_usage.jsonl")
    os.environ["SHARPE_RUN_ID"] = "oneshot_" + os.path.basename(out)
    os.environ["SHARPE_BENCHMARK"] = args.benchmark

    result = {"benchmark": args.benchmark, "method": "oneshot", "started_utc": datetime.now(timezone.utc).isoformat(),
              "model": os.getenv("SHARPE_MODEL", "gpt-4o"), "reasoning_effort": os.getenv("SHARPE_REASONING_EFFORT", "low"),
              "max_output_tokens": int(os.getenv("SHARPE_MAX_OUTPUT_TOKENS", "10000")),
              "input": spec["input"], "input_sha256": sha(spec["input"]), "stages": {}}
    stage_t = {}

    def finish(status: str) -> int:
        result.update(status=status, ended_utc=datetime.now(timezone.utc).isoformat(), stage_seconds=stage_t)
        if os.path.exists(os.environ["SHARPE_USAGE_FILE"]):
            from scripts.summarize_usage import summarize
            result["usage"] = summarize([os.environ["SHARPE_USAGE_FILE"]])
        json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=2, default=str)
        print(f"ONESHOT {args.benchmark}: {status}", flush=True)
        return 0

    staged, backups = ra.stage_headers(args.benchmark)
    try:
        configure_contract(spec["verify"])
        import sharpe as S
        source = open(spec["input"]).read()
        system, user = build_prompt(source)
        open(os.path.join(out, "prompt_system.txt"), "w").write(system)
        open(os.path.join(out, "prompt_user.txt"), "w").write(user)
        result["prompt_sha256"] = hashlib.sha256((system + "\0" + user).encode()).hexdigest()
        if args.dry_run:
            print(f"Prompt written to {out} ({len(system)} + {len(user)} chars)")
            return 0

        # 1) single generation
        t = time.monotonic()
        if args.response_file:
            raw = open(args.response_file).read()
            result["response_source"] = os.path.abspath(args.response_file)
        else:
            import openai
            from llm_client import complete
            try:
                raw = complete(openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"]), S.LLM_MODEL,
                               [{"role": "system", "content": system}, {"role": "user", "content": user}],
                               agent_name="oneshot").text
            except Exception as exc:                       # transport/API failure after shared retries
                stage_t["generation"] = time.monotonic() - t
                # Incomplete/empty model output is a generation failure, not retried.
                failed = "generation_failed" if "did not complete" in str(exc) else "api_error"
                result["stages"]["generation"] = {"status": failed, "error": repr(exc)}
                return finish(failed)
        stage_t["generation"] = time.monotonic() - t
        open(os.path.join(out, "response.txt"), "w").write(raw)
        cleaned = S._coerce_est_ops(S._sanitize_json_numbers(S._strip_markdown_json(raw)),
                                    source + ("\n" + open("typedefs.h").read() if os.path.exists("typedefs.h") else ""))
        try:
            mapping = json.loads(cleaned)
            top, hw, sw = mapping["hw_kernel_name"], mapping["hw_kernel_code"], mapping["sw_host_code"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            result["stages"]["parse"] = {"status": "parse_error", "error": repr(exc)}
            return finish("parse_error")
        result.update(hw_top=top, hls_pragmas=mapping.get("hls_pragmas"), sw_reasoning=mapping.get("sw_reasoning"))

        # Deterministic normalization shared with SHARPE's DSE path (label placement, ACCEL->HLS).
        _translate_accel_to_hls = load_util_function("_translate_accel_to_hls")
        try:
            hw = _translate_accel_to_hls(hw)
        except ValueError as exc:
            result["stages"]["pragma_translation"] = {"status": "unsupported_pragma", "error": str(exc)}
            return finish("unsupported_pragma")
        kernel = os.path.join(out, "hw_kernel.cpp"); host = os.path.join(out, "sw_host.cpp")
        open(kernel, "w").write(hw); open(host, "w").write(sw)
        result["kernel_sha256"], result["host_sha256"] = sha(kernel), sha(host)
        result["ctc_metrics"] = S.compute_partition_metrics(
            hw, top, mapping.get("est_ops"), source, open("typedefs.h").read() if os.path.exists("typedefs.h") else "")

        # 2) native application verification
        from verifier import verify_kernel
        t = time.monotonic()
        v = verify_kernel(kernel, top, spec["verify"], work_dir=os.path.join(out, "verify"), generated_host=host)
        stage_t["native_verification"] = time.monotonic() - t
        result["stages"]["native_verification"] = {"status": v.status, "detail": v.detail[:4000]}
        if not v.ok:
            return finish("verification_failed")

        # 3) Bambu synthesis + RTL co-simulation (same evaluator and limits as SHARPE's DSE points)
        from cosim import prepare, CosimUnavailable
        from bambu_evaluator import evaluate_with_bambu
        hls_dir = os.path.join(out, "hls"); os.makedirs(hls_dir, exist_ok=True)
        for name in os.listdir("."):
            if name.endswith(".h"):
                shutil.copy2(name, hls_dir)
        hls_kernel = os.path.join(hls_dir, "top.cpp" if os.environ["SHARPE_KERNEL_LANGUAGE"] == "c++" else "top.c")
        shutil.copy2(kernel, hls_kernel)
        shutil.copy2(host, os.path.join(hls_dir, "generated_sw.cpp"))
        t = time.monotonic()
        try:
            plan = prepare(hls_kernel, top, spec["verify"], os.path.join(hls_dir, "generated_sw.cpp"), REPO_ROOT)
        except CosimUnavailable as exc:
            stage_t["hls_cosim"] = time.monotonic() - t
            result["stages"]["hls_cosim"] = {"status": "cosim_unavailable", "error": str(exc)}
            return finish("cosim_unavailable")
        r = evaluate_with_bambu(hls_kernel, top_fname=top, cosim=plan)
        stage_t["hls_cosim"] = time.monotonic() - t
        result["stages"]["hls_cosim"] = {k: v for k, v in r.items() if k != "error_log"}
        if r["status"] != "success":
            result["stages"]["hls_cosim"]["error_tail"] = (r.get("error_log") or "")[-4000:]
            return finish("hls_or_cosim_failed")
        result["qor"] = {k: r.get(k) for k in ("cycles", "latency_source", "rtl_executions", "rtl_avg_cycles",
                                               "static_control_steps", "states", "flip_flops", "dsps", "frequency",
                                               "estimated_area", "registers")}
        return finish("pass")
    finally:
        ra.unstage_headers(staged, backups)


if __name__ == "__main__":
    sys.exit(main())

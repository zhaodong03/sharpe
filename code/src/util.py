import os
import json
import re
import shutil
import subprocess
import openai
from openai import OpenAI
import traceback
import pickle
from typing import List, Dict, Union, Optional, Tuple
from config import *
from llm_client import complete
import signal
import time
import random
from datetime import timedelta

# ---------------------------------------------------------------------------
# Source-Level Repair: shared state + intercept helper
# ---------------------------------------------------------------------------

# Stores the most recent raw LLM response so eval_design can check it for a
# C-code repair block before handing the file to Bambu.
_last_llm_output: str = ""


def intercept_and_update_c_code(
    llm_output: str,
    target_c_file: str = "kernel_ready_for_dse.cpp",
) -> bool:
    """Search llm_output for a ```c ... ``` fenced block.

    If found, overwrite target_c_file with the extracted code (source-level
    repair), print a diagnostic banner, and return True.  Returns False when
    no code block is present so the caller can decide whether to fall through
    to normal pragma-only processing.
    """
    match = re.search(r'```c\s*(.*?)\s*```', llm_output, re.DOTALL)
    if not match:
        return False
    repaired_code = match.group(1).strip()
    print(
        f"[REPAIR AGENT DETECTED CODE MODIFICATION! "
        f"Overwriting {os.path.basename(target_c_file)}...]"
    )
    open(target_c_file, "w").write(repaired_code)
    return True


def extract_parathesis(s):
    return int(re.search(r'\((.*?)\)', s).group(1).replace("~", "").replace("%", ""))/100 if isinstance(s, str) and "(" in s else float("inf")

def exclude_parathesis(s):
    return int(s.split("(")[0].strip()) if isinstance(s, str) and "(" in s else float("inf")

def get_default_design(ds_config_file: str) -> dict:
    config_dict = json.load(open(ds_config_file, "r"))["design-space.definition"]
    return {p: str(config_dict[p]["default"]) for p in config_dict}

def is_timeout(results: dict) -> bool:
    return results == {} or "cycles" not in results or results["cycles"] == ""

def is_valid(results: dict) -> bool:
    # Reject degenerate/unparsed latency: a non-positive cycle count means the
    # design was never scheduled into real hardware, so it must not count as a
    # valid (let alone optimal) point regardless of resource utilization.
    cycles = exclude_parathesis(results["cycles"]) if "cycles" in results else float("inf")
    if not isinstance(cycles, (int, float)) or cycles <= 0 or cycles == float("inf"):
        return False
    return max([extract_parathesis(results[m]) for m in ['lut utilization', 'FF utilization', 'BRAM utilization' ,'DSP utilization' ,'URAM utilization']]) <= 0.8

def get_perf(results: dict) -> float:
    if is_timeout(results) or not is_valid(results): return float("inf")
    return exclude_parathesis(results["cycles"])

def format_design(design: dict, exclude: list = None) -> str:
    return ", ".join([f"{k} = {v}" for k, v in design.items() if not exclude or k not in exclude])

def format_results(results: dict) -> str:
    if is_timeout(results): return "Compilation Timeout."
    return ", ".join([f"{k} = {v}" for k, v in results.items()])

def format_list(l: list) -> str:
    return ", ".join([f"\"{x}\"" for x in l])

def format_time(elapsed) -> str:
    minutes, seconds = divmod(int(elapsed), 60)
    return f"{minutes:02d}min {seconds:02d}sec"

def format_example(design: dict, results: dict, warnings: List[str], reflection=None) -> str:
    return ", ".join(filter(None, [
        f"**{reflection}**" if reflection else "",
        f"When {format_design(design)}",
        f"the result is: {format_results(results)}",
        (f"with warnings: {format_list(warnings)}" if warnings else ""),
    ]))
    
def extract_dict(design_str: str) -> Dict[str, str]:
    return {k.strip(): v.strip() for k, v in re.findall(r'(\w+(?: \w+)*)\s*=\s*([^\s,]+)', design_str)}

def designs_are_adjacent(design1: dict, design2: dict) -> bool:
    return sum([design1[k] != design2[k] for k in design1.keys()]) == 1

def designs_are_equal(design1: dict, design2: dict) -> bool:
    return all([design1[k] == design2[k] for k in design1.keys()])




def _translate_accel_to_hls(c_code: str) -> str:
    """Convert Merlin #pragma ACCEL directives to Bambu-compatible #pragma HLS equivalents.

    This runs AFTER placeholder substitution so all auto{...} values are already
    concrete integers or pipeline keywords ('off', '', 'flatten').

    Mapping:
      #pragma ACCEL kernel              → KEPT  (agostini01/soda image requires
                                          this pragma to set up the hardware
                                          memory interface for the kernel function)
      #pragma ACCEL PARALLEL FACTOR=1  → removed (factor-1 unroll is a no-op)
      #pragma ACCEL PARALLEL FACTOR=N  → #pragma HLS unroll factor=N
      #pragma ACCEL PIPELINE off        → removed (no pipeline pragma applied)
      #pragma ACCEL PIPELINE enabled    → rejected (loop pipeline unsupported)
      #pragma ACCEL TILE FACTOR=N       → removed (no direct Bambu equivalent;
                                          memory-access tiling is handled by the
                                          loop structure itself)
    """
    # NOTE: #pragma ACCEL kernel is intentionally left untouched — the
    # agostini01/soda image needs it to configure the kernel hardware interface.

    # PARALLEL: factor-1 is a no-op; factor>1 becomes HLS unroll
    def _parallel_sub(m):
        factor = int(m.group(1))
        if factor <= 1:
            return ''
        return f'#pragma HLS unroll factor={factor}\n'
    c_code = re.sub(r'[ \t]*#pragma\s+ACCEL\s+PARALLEL\s+FACTOR=(\d+)[^\n]*\n', _parallel_sub, c_code)

    # PIPELINE off → no pragma
    c_code = re.sub(r'[ \t]*#pragma\s+ACCEL\s+PIPELINE\s+off[^\n]*\n', '', c_code)

    # Bambu function pipelining is not Merlin loop pipelining. Never silently
    # map an old loop-pipeline design to a different hardware architecture.
    if re.search(r'#pragma\s+ACCEL\s+PIPELINE\b', c_code):
        raise ValueError(
            'Unsupported loop pipeline/flatten option for the Bambu backend. '
            'Regenerate the design space with inject_pragmas.py; '
            'this backend currently supports loop unrolling only.'
        )

    # TILE → removed (no direct Bambu pragma equivalent)
    c_code = re.sub(r'[ \t]*#pragma\s+ACCEL\s+TILE[^\n]*\n', '', c_code)

    # Bambu's unroll handler becomes a Clang loop hint, which must immediately
    # precede a loop rather than a LabelStmt. Keep the label (gotos may use it)
    # and move it above the directive block instead of deleting it.
    c_code = re.sub(
        r'((?:[ \t]*#pragma HLS[^\n]*\n)+)[ \t]*(\w+):[ \t]*(?=(?:for|while)\s*\()',
        r'\2:\n\1', c_code,
    )

    return c_code


def eval_design(work_dir: str, c_code: str, curr_design: dict, idx: int) -> Tuple[Dict[str, str], List[str]]:
    import sys as _sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from bambu_evaluator import evaluate_with_bambu

    # Apply pragma values to the C code and write to a per-design directory
    curr_dir = os.path.join(work_dir, f"{idx}/")
    curr_src_dir = os.path.join(curr_dir, "src/")
    for d in [work_dir, curr_dir, curr_src_dir]:
        os.makedirs(d, exist_ok=True)
    curr_code = c_code[:]
    for key, value in curr_design.items():
        curr_code = curr_code.replace("auto{" + key + "}", str(value))
    # Translate Merlin pragmas to Bambu-compatible #pragma HLS equivalents
    try:
        curr_code = _translate_accel_to_hls(curr_code)
    except ValueError as exc:
        reason = str(exc)
        with open(os.path.join(curr_dir, "evaluation.json"), "w") as fh:
            json.dump({"status": "unsupported", "reason": reason,
                       "design": curr_design}, fh, indent=2)
        print(f"INFO: Skipping unsupported design: {reason}")
        return {}, [reason]
    extension = ".cpp" if os.getenv("SHARPE_KERNEL_LANGUAGE") == "c++" else ".c"
    c_file_path = os.path.join(curr_src_dir, KERNEL_NAME + extension)
    open(c_file_path, "w").write(curr_code)

    # Copy any .h headers that live next to the benchmark .c file into the
    # per-design src/ directory so Bambu (inside Docker) can resolve local
    # #include "header.h" directives without a relative-path breakage.
    benchmark_dir = os.path.dirname(os.path.abspath(C_CODE_FILE))
    for h_file in os.listdir(benchmark_dir):
        if h_file.endswith(".h"):
            shutil.copy(os.path.join(benchmark_dir, h_file),
                        os.path.join(curr_src_dir, h_file))

    # Source-level repair intercept: if the Warning/Reflection Agent rewrote
    # the C function in its last response, apply the repair to the file that
    # Bambu is about to synthesize, overriding the pragma-substituted code.
    intercept_and_update_c_code(_last_llm_output, c_file_path)

    # Extract the top-level function name from the (possibly repaired) C code.
    # Prefer the function that immediately follows "#pragma ACCEL kernel" since
    # multi-function kernel files have helpers before the actual top-level entry.
    curr_code = open(c_file_path).read()
    top_fname_match = re.search(
        r'#pragma\s+ACCEL\s+kernel[^\n]*\n\s*'
        r'(?:static\s+|inline\s+|extern\s+)*'
        r'(?:void|int|bool|float|double|char|unsigned|long)\s+(\w+)\s*\(',
        curr_code
    )
    if not top_fname_match:
        top_fname_match = re.search(r'\bvoid\s+(\w+)\s*\(', curr_code)
    top_fname = os.getenv("SHARPE_HLS_TOP") or (top_fname_match.group(1) if top_fname_match else KERNEL_NAME)

    # Source-level DSE repair can change computation. Validate the exact input
    # before every synthesis, including code intercepted from LLM responses.
    descriptor = os.getenv("SHARPE_VERIFY_DESCRIPTOR")
    if descriptor:
        from verifier import verify_kernel
        generated_host = os.getenv("SHARPE_GENERATED_HOST")
        if generated_host:
            host_snapshot = os.path.join(curr_src_dir, "generated_sw.cpp")
            shutil.copy2(generated_host, host_snapshot)
            generated_host = host_snapshot
        verification = verify_kernel(
            c_file_path, top_fname, descriptor,
            work_dir=os.path.join(curr_dir, "native_verification"),
            generated_host=generated_host)
        with open(os.path.join(curr_dir, "verification.json"), "w") as fh:
            json.dump(vars(verification), fh, indent=2)
        if not verification.ok:
            reason = "Pre-HLS functional verification failed: " + verification.detail
            with open(os.path.join(curr_dir, "evaluation.json"), "w") as fh:
                json.dump({"status": "verification_failed", "reason": reason,
                           "source": os.path.abspath(c_file_path), "top_function": top_fname}, fh, indent=2)
            return {}, [reason]

    # Application-level RTL co-simulation supplies the DSE latency metric.
    # Kernel-mode (fixed-host) descriptors cannot be co-simulated and keep the
    # static schedule; any other co-simulation problem fails the point (no
    # silent fallback to static control steps).
    cosim_plan = None
    if descriptor and os.getenv("SHARPE_COSIM", "1") != "0":
        from cosim import prepare, CosimUnavailable
        from verifier import VerifyDescriptor
        if VerifyDescriptor.load(descriptor).partition_mode == "application":
            try:
                cosim_plan = prepare(c_file_path, top_fname, descriptor, generated_host, _root)
            except CosimUnavailable as exc:
                reason = "Co-simulation unavailable: " + str(exc)
                with open(os.path.join(curr_dir, "evaluation.json"), "w") as fh:
                    json.dump({"status": "cosim_unavailable", "reason": reason,
                               "design": curr_design}, fh, indent=2)
                print(f"INFO: {reason}")
                return {}, [reason]

    bambu_result = evaluate_with_bambu(c_file_path, top_fname=top_fname, cosim=cosim_plan)

    if bambu_result["status"] == "failed":
        with open(os.path.join(curr_dir, "evaluation.json"), "w") as fh:
            json.dump({"status": "failed", "reason": bambu_result["error_log"],
                       "design": curr_design}, fh, indent=2)
        print(f"INFO: Bambu evaluation failed\n\t design: {json.dumps(curr_design, indent=2)}\n{bambu_result['error_log']}")
        return {}, [bambu_result["error_log"]]

    cycles = bambu_result["cycles"]
    # Reject degenerate/unparsed latency. Bambu succeeding but reporting no
    # positive latency (no execution cycles AND no schedule length) means the
    # kernel was not scheduled into real hardware logic (empty/dataflow shell or
    # a parse miss). Treat such a design as a failed point so the optimizer can
    # never "win" with a phantom 0-cycle result.
    if cycles is None or cycles <= 0:
        msg = (
            "Bambu produced no positive latency estimate (no execution cycles or "
            "control steps). The kernel was not scheduled into real hardware logic; "
            "rejecting this design point as degenerate."
        )
        with open(os.path.join(curr_dir, "evaluation.json"), "w") as fh:
            json.dump({"status": "failed", "reason": msg, "design": curr_design}, fh, indent=2)
        print(f"INFO: {msg}\n\t design: {json.dumps(curr_design, indent=2)}")
        return {}, [msg]

    dsps       = bambu_result["dsps"]       if bambu_result["dsps"]       is not None else 0
    flip_flops = bambu_result["flip_flops"] if bambu_result["flip_flops"] is not None else 0

    # Extended QoR fields (optimized-QoR table). Captured best-effort; a field
    # Bambu did not emit is recorded as an empty string. These are pure additions
    # to the result dict — the DSE optimizer keys off cycles/utilization only, so
    # they never affect is_valid()/get_perf(), but they DO become columns in
    # results.csv (Explorer.record_history merges the whole dict) so every
    # iteration's States/Freq/Area/Regs are preserved.
    def _q(v):
        return "" if v is None else str(v)

    # Encode results in the "value (pct%)" format the rest of LLM-DSE expects.
    # Utilization percentages are reported as 0% because Bambu does not provide
    # target-specific resource budgets; is_valid() will therefore pass for all
    # successful compilations and the optimizer focuses on minimising cycles.
    hls_results = {
        "cycles":           f"{cycles} (0%)",
        "latency_source": bambu_result.get("latency_source"),
        "lut utilization":  "0 (0%)",
        "FF utilization":   f"{flip_flops} (0%)",
        "BRAM utilization": "0 (0%)",
        "DSP utilization":  f"{dsps} (0%)",
        "URAM utilization": "0 (0%)",
        "states":           _q(bambu_result.get("states")),
        "frequency (MHz)":  _q(bambu_result.get("frequency")),
        "estimated area":   _q(bambu_result.get("estimated_area")),
        "registers":        _q(bambu_result.get("registers")),
        "static control steps": _q(bambu_result.get("static_control_steps")),
        "rtl executions":   _q(bambu_result.get("rtl_executions")),
        "rtl avg cycles":   _q(bambu_result.get("rtl_avg_cycles")),
    }
    with open(os.path.join(curr_dir, "evaluation.json"), "w") as fh:
        json.dump({"status": "success", "design": curr_design,
                   "metrics": bambu_result, "source": os.path.abspath(c_file_path), "top_function": top_fname}, fh, indent=2)
    print(f"INFO: Bambu evaluation succeeded {json.dumps(hls_results, indent=2)}\n\t design: {json.dumps(curr_design, indent=2)}")
    return hls_results, []

def get_openai_response(prompt, agent_name: str, model=GPT_MODEL, temperature=0.7) -> str:
    global _last_llm_output
    if DEBUG_OPENAI:
        response = input(f"{prompt}\nENTER response: ")
    else:
        client = OpenAI()
        response = complete(client, model, [
            {"role": "system", "content": "You are an expert in design HLS codes."},
            {"role": "user", "content": prompt}
        ], temperature=temperature, agent_name=agent_name).text
    with open(OPENAI_LOGFILE, "a") as fh:
        fh.write("\n" + "=" * 80 + "\n" + agent_name + "\n" + prompt + "\n" + "-" * 80 + "\n" + response)
    _last_llm_output = response
    return response


def handle_response_exceptions(func):
    def wrapper(response: str):
        try:
            return func(response)
        except Exception:
            print(f"WARNING: invalid response received {response}")
            traceback.print_exc()
            raise Exception("Invalid response received.")
    return wrapper

@handle_response_exceptions
def retrieve_code_from_response(response: str) -> str:
    return response.replace("```c++", "").replace("```", "").strip()

@handle_response_exceptions
def retrieve_dict_from_response(response: str) -> dict:
    design = json.loads(re.findall(r'```json\s*(.*?)\s*```', response, re.DOTALL)[0])
    return design

@handle_response_exceptions
def retrieve_list_from_response(response: str) -> List[dict]:
    return [json.loads(match) for match in re.findall(r'```json\s*(.*?)\s*```', response, re.DOTALL)]

@handle_response_exceptions
def retrieve_index_from_response(response: str) -> int:
    return int(response.strip())

@handle_response_exceptions
def retrieve_indices_from_response(response: str) -> List[int]:
    return [int(x) for x in response.strip().split(",")]

def compile_best_design_prompt(c_code: str, candidates: list, pragma_type: str) -> str:
    n_best_designs: int = min(NUM_BEST_DESIGNS, len(candidates))
    if pragma_type == "tile":
        return "\n".join([
            f"For the given C code\n ```c++ \n{c_code}\n```\n with some pragma placeholders for high-level synthesis (HLS), your task is to choose the top {n_best_designs} best designs among the following options.",
            *[f"{i}: " + format_example(x["design"], x["result"], [])  + " The remaining search space is: " + str(x["remaining space"])
              for i, x in enumerate(candidates)],
            *KNOWLEDGE_DATABASE['best_design'],
            f"Note that you are doing a design space exploration, and you must find the design that can be further optimized.",
            REGULATE_OUTPUT("index list", len(candidates), n_best_designs),
        ])
    return "\n".join([
        f"For the given C code\n ```c++ \n{c_code}\n```\n with some pragma placeholders for high-level synthesis (HLS), your task is to choose the top {n_best_designs} best designs among the following options.",
        *[f"{i}: " + format_example(x["design"], x["result"], [], x["reflection"]) + " The remaining search space is: " + str(x["remaining space"])
          for i, x in enumerate(candidates)],
        *KNOWLEDGE_DATABASE['best_design'],
        f"Note that you are doing a design space exploration, and you must find the design that can be further optimized.",
        REGULATE_OUTPUT("index list", len(candidates), n_best_designs),
    ])
    
def compile_general_reflection_prompt(c_code: str, prev_design: dict, curr_design: dict, prev_hls_results: Dict[str, str], prev_pragma_warnings: Dict[str, List[str]], curr_hls_results: Dict[str, str], curr_pragma_warnings: Dict[str, List[str]], pragma_names: List[str]) -> str:
    return "\n".join([
        f"For the given C code\n ```c++ \n{c_code}\n```\n with some pragma placeholders for high-level synthesis (HLS), your task is to reflect on the two following designs.", 
        format_example(prev_design, prev_hls_results, prev_pragma_warnings),
        format_example(curr_design, curr_hls_results, curr_pragma_warnings), 
        *KNOWLEDGE_DATABASE['objective'],
        f"Your task is to output a JSON string with the pragma name as the key and the list of reflections as the value.", 
        *KNOWLEDGE_DATABASE['reflection'], 
        f"The list of pragma names is:",
        "\n".join([f"\t{i}. {pragma_name}" for i, pragma_name in enumerate(pragma_names)]),
        f"You must output a JSON string with the pragma name as the key and the list of reflection strings.",
        f"You don't need to cover all the pragmas, only the ones that has REALLY constructive suggestion.", 
        f"You could generate at most {SELF_REFLECTION_LIMIT} reflections for each pragma, and each reflection should be a sentence with at most {SELF_REFLECTION_WORD_LIMIT} words.",
        f"Never output the reasoning and you must make sure the JSON string is valid.",
    ])
    
def compile_pruning_reflection_prompt(prev_design: dict, curr_design: dict, prev_hls_results: Dict[str, str], curr_hls_results: Dict[str, str]) -> str:
    return "\n".join([
        f"You task is to decide whether a new design is useful or useless to be updated in the exploration history of a design space exploration process.", 
        *KNOWLEDGE_DATABASE['objective'],        
        f"The previous design is {format_design(prev_design)} with the results {format_results(prev_hls_results)}",
        f"The new design is {format_design(curr_design)} with the results {format_results(curr_hls_results)}",
        *KNOWLEDGE_DATABASE['pruning_reflection'],
        f"Output a comment no longer than {SELF_REFLECTION_WORD_LIMIT} words for the current design.",
        f"The design is: "
    ])

def compile_warning_analysis_prompt(warnings: List[str], pragma_names: List[str]) -> str:
    return "\n".join([
        f"You must decide for each pragma below a list of warnings that you should consider when updating the pragma.",
        *KNOWLEDGE_DATABASE['warning_analysis'],
        f"Based on the HLS compilation log, there are some warnings that you should assign to pragmas:",
        "\n".join([f"\t{i}. {warning}" for i, warning in enumerate(warnings)]),
        f"The list of pragmas is:",
        "\n".join([f"\t{i}. {pragma_name}" for i, pragma_name in enumerate(pragma_names)]),
        f"You must output a JSON string with the pragma name as the key and the list of original warnings as the value.",
        f"You don't need to include all the warnings, only the ones that are relevant to a pragma.",
        f"Never output the reasoning and you must make sure the JSON string is valid.",
    ])

def compile_pragma_update_prompt(best_design: dict, hls_results: Dict[str, str], pragma_name: str, c_code: str, all_options: List[str], pragma_type: str, hls_warnings: List[str], explored: Dict[str, str], self_reflection: List[str] = []) -> str:
    n_optimizations: int = min(NUM_OPTIMIZATIONS, len(all_options) - 1) if pragma_type != "pipeline" else 1
    return "\n".join([
        f"For the given C code\n ```c++ \n{c_code}\n```\n with some pragma placeholders for high-level synthesis (HLS), your task is to update the {pragma_type} pragma {pragma_name}.",
        f"You must choose {n_optimizations} values among ({format_list(all_options)})",
        *KNOWLEDGE_DATABASE['objective'],
        format_example(best_design, hls_results, hls_warnings),
        "\n".join([f"when changing {pragma_name} to {k}, the results are: {v}" for k, v in explored.items()]),
        *KNOWLEDGE_DATABASE[pragma_type], 
        (f"Based on the previous experience, you should consider the following reflections:\n" + "\n".join(self_reflection) if self_reflection != [] else ""),
        f"Your response should not contain the reasoning and only output at most {n_optimizations} separate JSON strings, i.e., ```json{{\"{pragma_name}\": <value>}}```, with {n_optimizations} different values."
    ])

def compile_arbitrator_prompt(c_code: str, pragma_updates: List[tuple]) -> str:
    n_designs: int = min(NUM_CHOSENS, len(pragma_updates))
    return "\n".join([
        f"For the given C code\n ```c++ \n{c_code}\n```\n with some pragma placeholders for high-level synthesis (HLS), your task is to choose {n_designs} single updates from the following updates that optimize clock cycles the most.",
        "\n".join([f"({i}): change {k} from {d[k]} to {v} while {format_design(d, exclude=[k])}" 
            for i, (d, k, v) in enumerate(pragma_updates)]),
        *KNOWLEDGE_DATABASE['general'],
        *KNOWLEDGE_DATABASE['parallel'],
        *KNOWLEDGE_DATABASE['pipeline'],
        *KNOWLEDGE_DATABASE['tile'],
        *KNOWLEDGE_DATABASE['arbitrator'],
        REGULATE_OUTPUT("index list", len(pragma_updates), n_designs),
    ])



def _parse_options(pragma_name: str, options: str) -> List[str]:
    option_list = eval(re.search(r'\[([^\[\]]+)\]', options).group(0))
    if "PARA" in pragma_name: return [str(x) for x in option_list if option_list[-1] % x == 0]
    return [str(x) for x in option_list]

def compile_design_space(config_file: str) -> dict:
    config_dict = json.load(open(config_file, "r"))["design-space.definition"]
    return {p: _parse_options(p, config_dict[p]['options']) for p in config_dict}

def get_pragma_type(pragma_name: str) -> str:
    return "parallel" if "PARA" in pragma_name else "tile" if "TILE" in pragma_name else "pipeline"

def get_loop_name(pragma_name: str) -> str:
    return pragma_name.split('__')[-1]

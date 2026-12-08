"""
sharpe.py — Software-Hardware Agentic Repair & Partitioning Engine

Master orchestrator for the multi-agent HW/SW co-design framework.

Architecture — The Double Loop
================================
Outer Loop  (Mapper, max OUTER_MAX_ITER iterations)
  └─ Inner Loop  (DSE/Repair, max INNER_MAX_RETRIES attempts)

Flow:
  1. Mapper partitions the input C/C++ file into SW host + HW kernel.
     If a previous failure log exists the prompt is enriched so the mapper
     produces a more conservative (synthesizable) partition.
  2. inject_pragmas.py annotates the kernel and produces the LLM-DSE config.
  3. run_llm_dse() drives src/main.py for up to INNER_MAX_RETRIES attempts.
     - Success  → copy outputs to output/, break both loops.
     - Failure  → capture the error, feed it back to the Mapper (outer loop).
  4. If the outer loop exhausts all retries, exit with a diagnostic message.

Usage
-----
    python sharpe.py <input_source.cpp>
    python sharpe.py rendering_sw.cpp
"""

import argparse
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import ast
import operator
from pathlib import Path

import dotenv
import openai

from partition_metrics import compute_partition_metrics, format_ctc_feedback, ctc_improvement
from verifier import verify_kernel
from llm_client import complete, configured_model
from telemetry import record_stage

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
dotenv.load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sharpe")

# ---------------------------------------------------------------------------
# Configuration — tweak these to change loop behaviour
# ---------------------------------------------------------------------------
OUTER_MAX_ITER     = 3      # max mapper re-partitioning attempts
INNER_MAX_RETRIES  = 2      # max DSE attempts per partition
REPAIR_MAX_ATTEMPTS = 2     # max in-loop Kernel Repair Agent rewrites per partition
REFINE_EPS_DEFAULT = 0.0    # min RELATIVE CTC improvement to accept a refinement (0 = any strict decrease)
DSE_TIMEOUT_SEC    = int(os.environ.get("SHARPE_DSE_TIMEOUT_SEC", "3600"))  # wall-clock budget per DSE run (seconds); override via env for slow (e.g. emulated) synthesis
LLM_MODEL          = configured_model("mapper")
OUTPUT_DIR         = os.getenv("SHARPE_OUTPUT_DIR", "output")

# Intermediate file names (written to cwd = repo root)
HW_KERNEL_RAW      = "target_hw_kernel.cpp"
SW_HOST_RAW        = "target_sw_host.cpp"
KERNEL_READY_CPP   = "kernel_ready_for_dse.cpp"
KERNEL_READY_JSON  = "kernel_ready_for_dse.json"
DSE_BENCHMARK      = "kernel_ready_for_dse"
DSE_DATA_FOLDER    = "data/sharpe_run"
VERIFY_DESCRIPTOR  = "verify.json"   # looked up next to the input file by default
WORK_ROOT          = ".sharpe_work"  # scratch dir for verification build artifacts
PARTITION_METRICS_JSON = "partition_metrics.json"  # per-round computed CTC history

# ---------------------------------------------------------------------------
# Mapper system prompt
# ---------------------------------------------------------------------------
_MAPPER_BASE_SYSTEM_PROMPT = """\
You are an expert Hardware/Software Co-design Architect and Compiler Engineer.
Your task is to analyze the provided C/C++ source code and perform Function Outlining. \
You must identify the compute-intensive blocks (e.g., nested loops, heavy arithmetic) \
that should be offloaded to an FPGA via High-Level Synthesis (HLS), and separate them \
from the control-heavy software logic.

HARD CONSTRAINTS FOR HW KERNEL:
1. The extracted hardware code MUST NOT contain system calls (e.g., `printf`, `fopen`, `exit`).
2. The extracted hardware code MUST NOT contain dynamic memory allocation (`malloc`, `free`).
3. Encapsulate the identified hardware logic into a clean, standalone C/C++ function.
4. Ensure all variables used inside the block are passed as arguments (pointers or \
pass-by-value) to this new function.
5. INCLUDE POLICY: Do NOT use any relative #include paths (e.g., "../host/typedefs.h"). \
If custom types or structs are needed, use a single local include: #include "typedefs.h" \
(no path prefix). This file will be placed in the same directory as the kernel. \
For standard C types add #include <stdint.h> and #include <stdbool.h> as needed.
6. SELF-CONTAINED: The hw_kernel_code MUST include ALL helper/sub-functions called \
directly or transitively by the main kernel function. The output must compile as a \
complete standalone C file (only depending on typedefs.h). Do NOT leave any function \
call unresolved.
7. INTERFACE CONTRACT: Preserve application-visible inputs, outputs and behavior.
Choose a meaningful computational region as the HW top and make the generated SW
call it with a matching declaration and arguments. Keep computation outside the
chosen region in SW. For an existing function boundary, preserve its signature;
for a newly outlined region, define an explicit interface. Never duplicate the
selected HW computation in SW or replace HW calls with CPU fallbacks. A legacy
fixed-kernel verification contract, if supplied below, takes precedence.
8. SIZED HW INTERFACE: every array or pointer parameter of the HW top function must be declared as an array with constant dimensions (e.g. `double q[64]`, `bit8 out[MAX_X][MAX_Y]`, `int buf[N * M]` using the existing macros/constants). Do not use bare pointers (`T *p`) or unsized arrays (`T p[]`) in the HW top signature. Scalars and structs passed by value are fine. The RTL co-simulation registers each buffer's size from these declarations.


PARTITIONING OBJECTIVE — MINIMIZE THE COMMUNICATION-TO-COMPUTATION (CTC) RATIO:
Beyond legality, choose the partition boundary that offloads the MOST computation \
while moving the LEAST data across the host<->kernel interface. The interface-capacity proxy counts each argument once per call; actual traffic \
depends on directions, repeated calls, aliasing and residency. Prefer useful \
computation relative to interface capacity (low communication-to-computation ratio). Concretely, prefer a \
boundary that:
1. Cuts the call graph where the interface is NARROW — pass small, dense arguments \
(scalars, small fixed arrays, or the single array a loop already reads/writes) rather \
than many large buffers or wide structs.
2. Keeps whole hot loop nests INSIDE the kernel so intermediate/temporary arrays stay \
on-chip and are never streamed back and forth across the boundary (do not split a loop \
in a way that forces a large intermediate result to cross the interface each call).
3. Avoids offloading a shallow region whose data volume rivals its compute (a high-CTC \
partition): if a candidate block would transfer nearly as much data as it computes on, \
prefer a larger enclosing region that amortizes that transfer.
4. When two legal partitions are otherwise equivalent, pick the one with the SMALLER \
total interface data volume (fewer/narrower array arguments).
This objective is a preference, not a hard constraint: never violate the DROP-IN \
INTERFACE rule to reduce traffic — keep the exact top-level signature of the function \
you accelerate, and pursue a low communication-to-computation ratio when selecting WHICH function/region to \
outline.

CTC IS AN ESTIMATE, NOT A TIMING MEASUREMENT: The framework COMPUTES your partition's CTC after you \
respond — it parses the kernel's top-level signature to estimate the boundary data \
capacity proxy B_sig (bytes/call) and divides by your `est_ops` estimate to obtain CTC = B / W_ops \
(bytes per operation; LOWER is preferred by this heuristic, not proof of a hardware bottleneck). If your partition is \
re-requested, the ESTIMATED CTC of your previous attempt is fed back to you so you can \
evaluate it consistently; changing an operation estimate alone does not prove a performance gain. Provide an honest `est_ops`: a static estimate of the \
total arithmetic/logic operations the kernel executes per top-level call (sum over loop \
nests of trip-count x operations in the loop body). DERIVE IT — do NOT output a round \
placeholder like 1000000. Read the ACTUAL loop bounds (resolve the #define/const macros, \
e.g. NUM_TRAINING, MAX_HEIGHT) and multiply the nested trip counts by the number of \
arithmetic ops in the innermost body. Worked example: an outer loop of NUM_TEST=2000 \
containing an inner loop of NUM_TRAINING=18000 whose body does ~40 ops gives \
est_ops = 2000 * 18000 * 40 = 1_440_000_000. Your value must reflect THIS kernel; there is no preferred magnitude. Use null \
if you cannot justify a positive integer estimate. Unresolved interface dimensions or \
types make CTC unknown. Do not invent array lengths or alter the interface to obtain a score. \
For otherwise unchanged source and context, changing est_ops alone will not replace \
the incumbent. CTC is not arithmetic intensity, measured traffic or measured latency.

HARD CONSTRAINTS FOR SW HOST:
1. If the input has `main()`, retain its I/O in SW. Otherwise preserve the externally visible application entry and its signature across the generated SW/HW pair.
2. Replace the extracted compute block in the SW host with a function call to the new \
HW kernel.

OUTPUT FORMAT:
You must output ONLY a valid JSON object with no additional text. The JSON schema must be:
{{
  "hw_kernel_name": "name_of_the_extracted_function",
  "hw_kernel_code": "The complete, standalone C/C++ code for the HLS hardware kernel.",
  "sw_host_code": "The modified original code that now calls the hw_kernel.",
  "sw_reasoning": "A brief explanation of why this specific block was chosen for HW acceleration, including how the chosen boundary minimizes the estimated communication-to-computation (CTC) ratio (why the interface data volume is small relative to the work offloaded).",
  "extracted_interfaces": ["list", "of", "arguments", "passed", "to", "the", "kernel"],
  "est_ops": <positive integer or null: product of the REAL nested loop trip counts x ops-per-iteration for THIS kernel, e.g. 2000*18000*40=1440000000 — NOT a round placeholder>
}}
where `est_ops` is a positive integer estimate (or null if unknown) of the kernel's dynamic operation count per \
top-level call (sum over loop nests of trip-count x body-ops), used to compute CTC. It \
MUST be derived from actual loop bounds, not an arbitrary placeholder.
"""

_REPAIR_ADDENDUM = """\

CRITICAL — PREVIOUS SYNTHESIS FAILURE:
The last partition you produced FAILED Bambu HLS synthesis with the following error log:
--- BEGIN ERROR LOG ---
{error_log}
--- END ERROR LOG ---

You MUST revise your partitioning strategy to avoid these errors. Specifically:
- If the error mentions unsupported pointer arithmetic, dynamic dispatch, or \
recursion, move that logic BACK to the SW host.
- If the error says an operation has "no functional unit in the resource library" \
or reports "Vertices not completely allocated" for a math intrinsic (e.g. `expf`, \
`exp`, `logf`, `log`, `sinf`, `cosf`, `powf`, `sqrtf`, `tanhf`), Bambu CANNOT \
synthesize that transcendental function. You MUST either (a) replace the call with \
a synthesizable approximation implemented inline in the HW kernel — a lookup table \
(LUT) or a bounded polynomial/piecewise-linear approximation using only +, -, *, / \
and array indexing — or (b) move ONLY that computation to the SW host while keeping \
the rest of the loop in HW. Whichever you choose, KEEP every required `#include` \
(e.g. `#include <math.h>`) so the kernel still compiles; do NOT drop includes.
- If the error is a compile-time "undeclared library function" / "implicit function \
declaration", you removed a needed header — restore the appropriate `#include`.
- Produce a simpler, more conservative HW kernel that Bambu can synthesize without errors.
- Only offload loops with static, bounded iteration counts and simple array indexing.
"""

_CTC_FEEDBACK_ADDENDUM = """\

--- ESTIMATED CTC OF YOUR PREVIOUS PARTITION ---
{feedback}--- END ESTIMATED CTC ---
Use these ESTIMATED numbers (not intuition alone) to choose a partition with a LOWER \
CTC on this attempt, without ever breaking the drop-in interface rule.
"""

_SELF_CONTAINED_ADDENDUM = """\

CRITICAL — MISSING HELPER DEFINITIONS (compile error):
Your previous hw_kernel_code CALLED the following function(s) but did NOT DEFINE \
them, so the kernel failed to compile as a standalone unit:
    {names}
These are NOT library functions — their definitions exist in the SOURCE you were \
given. You MUST paste the COMPLETE body of every one of these functions (and any \
helpers THEY call, transitively) into hw_kernel_code, so the kernel compiles on its \
own with no undeclared identifiers. Do NOT merely declare them; include full \
definitions. The kernel must depend on nothing beyond `typedefs.h` and standard \
headers.
{definitions}"""

# ---------------------------------------------------------------------------
# Kernel Repair Agent — rewrites ONLY the extracted HW kernel (never the
# benchmark/input) to make it synthesizable, preserving the exact interface.
# ---------------------------------------------------------------------------
_KERNEL_REPAIR_SYSTEM_PROMPT = """\
You are an expert HLS (High-Level Synthesis) Repair Engineer for the Bambu tool.
You are given a single, standalone C/C++ HARDWARE KERNEL and the Bambu error log
it produced. Your job is to REWRITE THE KERNEL so it becomes synthesizable, while
keeping it functionally equivalent to the original computation.

STRICT RULES:
1. Do NOT change the top-level function's name, signature, argument order, or types.
   Do NOT change any other function's signature. The kernel must remain a drop-in
   replacement (the surrounding software host is fixed and cannot change).
2. Only modify the minimum necessary to remove the synthesis error.
3. UNSUPPORTED MATH INTRINSICS: Bambu has NO functional unit for transcendental
   functions (e.g. `expf`, `exp`, `logf`, `log`, `sinf`, `cosf`, `powf`, `tanhf`).
   If the error says an operation "does not exist a functional unit in the resource
   library" or "Vertices not completely allocated" for such a call, you MUST replace
   that call with a synthesizable, self-contained approximation that uses ONLY
   +, -, *, /, comparisons, and array indexing. The resulting kernel must NOT call
   the unsupported intrinsic anywhere.
   PREFER AN EXISTING EXACT TABLE: if the "AVAILABLE KERNEL HEADERS" section below
   provides a lookup-table header (e.g. `lut.h`) whose table implements exactly the
   function you must replace (e.g. a sigmoid LUT for `expf`-based logistic), you MUST
   `#include` that header and index its table rather than inventing your own
   approximation — this preserves numerical accuracy and passes functional
   verification. Only when no matching table is provided may you synthesize your own
   ACCURATE approximation (an inline fixed-size lookup table you define and populate
   with literal constants plus linear interpolation, or a high-order piecewise
   polynomial) that stays numerically close to the exact function.
4. Keep every `#include` the kernel still needs so it compiles cleanly. If the error
   is a compile-time "undeclared library function", restore the missing header.
5. DYNAMIC MEMORY: replace malloc/calloc/realloc/free and new/delete with fixed-size
   local or static arrays sized from the existing #define/const bounds. The kernel
   must not allocate or release memory at run time.
6. RECURSION: rewrite every recursive call as a bounded loop (with an explicit
   fixed-size stack if needed). Preserve the original evaluation order and results.
7. OTHER FRONT-END ERRORS: fix only the construct named in the log (e.g. an
   unsupported C++ feature or a type error) without changing the computation.
8. The output MUST be the COMPLETE kernel file (all helper functions included), ready
   to compile as-is. Output ONLY the code inside a single ```cpp ... ``` fenced block,
   with no prose before or after.
"""


def _detect_unsupported_op(error_log: str) -> str | None:
    """Return the name of an unsynthesizable intrinsic named by Bambu, or None."""
    m = re.search(
        r"does not exist a functional unit in the resource library:\s*"
        r"([A-Za-z_][A-Za-z0-9_]*)",
        error_log,
    )
    if m:
        return m.group(1)
    # Fallback: a known transcendental appears alongside an allocation failure.
    if "not completely allocated" in error_log or "functional unit" in error_log:
        for fn in ("expf", "exp", "logf", "log", "sinf", "cosf",
                   "tanhf", "tanh", "powf", "pow", "sqrtf"):
            if re.search(rf"\b{fn}\b", error_log):
                return fn
    return None


def _calls_intrinsic(source: str, name: str) -> bool:
    """Ignore comments and literals when checking for a forbidden call."""
    code = re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  ' ', source)
    return bool(re.search(rf"\b{re.escape(name)}\s*\(", code))


def _detect_undeclared_fn(error_log: str) -> str | None:
    """Return a function name flagged as undeclared (missing header), or None."""
    m = re.search(r"undeclared (?:library )?function '([A-Za-z_][A-Za-z0-9_]*)'",
                  error_log)
    return m.group(1) if m else None


def _mask_code(source: str) -> str:
    """Blank out comments and string/char literals, preserving offsets."""
    return re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  lambda m: ''.join('\n' if c == '\n' else ' ' for c in m.group(0)), source)


_DYNAMIC_MEMORY_RE = re.compile(
    r"\b(malloc|calloc|realloc|free)\s*\(|\b(new)\b\s*[A-Za-z_(\[]|\b(delete)\b")
_CONTROL_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "do", "else"}


def _uses_dynamic_memory(source: str) -> str | None:
    """Return the first dynamic-allocation construct used in source, or None."""
    m = _DYNAMIC_MEMORY_RE.search(_mask_code(source))
    return next(g for g in m.groups() if g) if m else None


def _recursive_functions(source: str) -> list[str]:
    """Names of functions whose own body calls them directly."""
    code = _mask_code(source)
    found = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\([^;{}()]*(?:\([^()]*\)[^;{}()]*)*\)\s*(?:const\s*)?\{", code):
        name = m.group(1)
        if name in _CONTROL_KEYWORDS:
            continue
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += (code[i] == "{") - (code[i] == "}")
            i += 1
        if re.search(rf"\b{re.escape(name)}\s*\(", code[m.end():i]):
            found.append(name)
    return sorted(set(found))


# Compiler-style diagnostics only ("file:line:col: error: ..." or Bambu "error -> ...").
# Bambu's generic "Warning: Returned error code!" is not a diagnosis.
_FRONTEND_ERROR_RE = re.compile(r"(?m)^(?:\S+:\d+:\d+:\s*(?:fatal )?error:.*|error -> .*)$")
# Run-time limits of synthesis or RTL co-simulation: rewriting the source cannot
# fix these, so they go straight back to the Mapper.
_NON_REPAIRABLE_RE = re.compile(
    r"Simulation not terminated|simulation does not end correctly|Simulation exceeds \d+ cycles|"
    r"HLS timeout after|DSE timed out|Co-simulation finished without a cycle report", re.IGNORECASE)


def _classify_hls_failure(error_log: str, kernel_source: str = "") -> dict:
    """Classify an HLS failure into a Repair Agent class.

    Classes (checked in order): unsupported_intrinsic, undeclared_function,
    dynamic_memory, recursion, frontend_error. Log-named causes come first;
    dynamic memory and recursion are confirmed from the kernel source because
    Bambu does not report them with a stable message. Timeouts and logs without
    an error are not repairable (class None).
    """
    log_text = error_log or ""
    op = _detect_unsupported_op(log_text)
    if op:
        return {"class": "unsupported_intrinsic", "symbol": op}
    fn = _detect_undeclared_fn(log_text)
    if fn:
        return {"class": "undeclared_function", "symbol": fn}
    if not log_text or "timed out" in log_text.lower() or not re.search(r"(?i)\berror\b", log_text):
        return {"class": None, "symbol": None}
    if _NON_REPAIRABLE_RE.search(log_text):
        return {"class": None, "symbol": "runtime_limit"}
    dyn = _uses_dynamic_memory(kernel_source)
    if dyn:
        return {"class": "dynamic_memory", "symbol": dyn}
    rec = _recursive_functions(kernel_source)
    if rec:
        return {"class": "recursion", "symbol": ", ".join(rec)}
    m = _FRONTEND_ERROR_RE.search(log_text)
    if m:
        return {"class": "frontend_error", "symbol": m.group(0).strip()[:300]}
    return {"class": None, "symbol": None}


def _record_repair_event(event: dict) -> None:
    """Append one Repair Agent attempt to WORK_DIR/repair_events.jsonl."""
    path = os.path.join(os.environ.get("WORK_DIR") or WORK_ROOT, "repair_events.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **event}) + "\n")


def _undeclared_identifiers(error_log: str) -> set:
    """Return every identifier the compiler reported as undeclared in the log.

    Catches the verification compile error emitted when the Mapper extracts a
    kernel that calls a helper it never inlined, e.g.
    "error: use of undeclared identifier 'int_sqrt'". Used to tell the Mapper
    exactly which helper definitions it must paste in on re-partition.
    """
    return set(re.findall(
        r"use of undeclared identifier '([A-Za-z_][A-Za-z0-9_]*)'", error_log))


def _extract_function_defs(source_code: str, names) -> str:
    """Return the verbatim source of each named function definition in
    `source_code`, brace-matched to include the full body.

    Used to embed the EXACT bodies of helpers the Mapper failed to inline (e.g.
    `int_sqrt`, `weakClassifier`) directly into the re-partition prompt, so the
    model only has to copy them rather than regenerate them. Returns "" when no
    definition is found for any name.
    """
    blocks = []
    for name in sorted(set(names)):
        # Find a DEFINITION: <return-type ...> name ( ... ) {  (not a call, which
        # is followed by ';' or is inside an expression). Scan every candidate and
        # keep the first one whose parameter list is followed by a body '{'.
        for m in re.finditer(rf"(^|\n)[ \t]*[A-Za-z_][\w\s\*&:<>,]*?\b"
                              rf"{re.escape(name)}\s*\(", source_code):
            start = m.start() if m.group(1) == "" else m.start() + 1
            # Locate the ')' that closes the parameter list, then the body '{'.
            paren = source_code.find("(", m.end() - 1)
            depth, i = 0, paren
            while i < len(source_code):
                if source_code[i] == "(":
                    depth += 1
                elif source_code[i] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            j = i + 1
            while j < len(source_code) and source_code[j] in " \t\r\n":
                j += 1
            if j >= len(source_code) or source_code[j] != "{":
                continue  # a declaration/prototype or a call — not a definition
            depth, k = 0, j
            while k < len(source_code):
                if source_code[k] == "{":
                    depth += 1
                elif source_code[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            blocks.append(source_code[start:k + 1].strip())
            break
    if not blocks:
        return ""
    return ("\nHere are the EXACT definitions from the source — copy each one "
            "VERBATIM into hw_kernel_code:\n```cpp\n"
            + "\n\n".join(blocks) + "\n```\n")


def _available_kernel_headers() -> str:
    """Format any table/data headers sitting next to the kernel (cwd) for the
    Repair Agent prompt, so it can reuse an EXACT provided table (e.g. a sigmoid
    `lut.h`) instead of inventing a lossy approximation. `typedefs.h` is excluded
    (types only) and huge headers are truncated. Returns "" when none apply."""
    kernel_dir = os.path.dirname(os.path.abspath(HW_KERNEL_RAW)) or "."
    blocks = []
    for path in sorted(glob.glob(os.path.join(kernel_dir, "*.h"))):
        name = os.path.basename(path)
        if name == "typedefs.h":
            continue
        try:
            content = open(path).read()
        except OSError:
            continue
        # Only surface headers that actually define a usable table/constant
        # (a `lut[...] = { ... }`), so we don't flood the prompt with unrelated
        # declaration headers.
        if not re.search(r"\b(?:const\s+)?\w+\s+\w+\s*\[[^\]]*\]\s*=\s*\{", content):
            continue
        if len(content) > 8000:
            content = content[:8000] + "\n/* ...truncated... */\n"
        blocks.append(f"// ==== {name} (include as: #include \"{name}\") ====\n{content}")
    if not blocks:
        return ""
    return ("\n\n--- AVAILABLE KERNEL HEADERS (already staged next to the kernel; "
            "prefer reusing an exact table over inventing one) ---\n"
            + "\n\n".join(blocks) + "\n--- END AVAILABLE HEADERS ---")



@record_stage("kernel_repair")
def run_kernel_repair(kernel_name: str | None, error_log: str,
                      descriptor_path: str | None, work_dir: str) -> tuple[bool, str]:
    """In-loop Kernel Repair Agent.

    Rewrites the CURRENT extracted HW kernel (HW_KERNEL_RAW) to remove a Bambu
    synthesizability error (e.g. an unsupported transcendental intrinsic), WITHOUT
    touching the benchmark/input. On success the repaired kernel is re-verified
    (functional C-sim) and pragmas are re-injected so DSE can retry immediately.

    Returns (repaired, detail). repaired=True only when a rewritten kernel passed
    functional verification and pragma injection. On any failure the original
    kernel is restored so the caller can fall back to the Mapper.
    """
    if not os.path.exists(HW_KERNEL_RAW):
        _record_repair_event({"class": None, "outcome": "no_kernel"})
        return False, "No extracted kernel file to repair."

    original_src = open(HW_KERNEL_RAW).read()
    failure = _classify_hls_failure(error_log, original_src)
    failure_class, symbol = failure["class"], failure["symbol"]
    event = {"kernel": kernel_name, "class": failure_class, "symbol": symbol}

    def _finish(ok: bool, outcome: str, detail: str, **extra) -> tuple[bool, str]:
        _record_repair_event({**event, "outcome": outcome, "detail": detail[:500], **extra})
        return ok, detail

    if not failure_class:
        return _finish(False, "not_repairable",
                       "Error is not a recognised kernel-repair class (no unsupported intrinsic, "
                       "missing header, dynamic memory, recursion, or front-end error detected).")

    problem = {
        "unsupported_intrinsic": f"Bambu cannot synthesize the intrinsic '{symbol}'.",
        "undeclared_function": f"The kernel calls '{symbol}' without declaring it (missing header).",
        "dynamic_memory": f"The kernel uses dynamic memory ('{symbol}'), which is not synthesizable.",
        "recursion": f"The kernel uses recursion ({symbol}), which is not synthesizable.",
        "frontend_error": f"The HLS front-end reported an error: {symbol}",
    }[failure_class]
    log.info("Kernel Repair Agent [%s]: %s Rewriting the extracted kernel.", failure_class, problem)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return _finish(False, "no_api_key", "OPENAI_API_KEY not set; cannot run Kernel Repair Agent.")

    user_msg = (
        f"FAILURE CLASS: {failure_class}\n{problem}\n\n"
        f"--- BAMBU ERROR LOG (truncated) ---\n{error_log[:6000]}\n--- END ---\n\n"
        f"--- CURRENT HW KERNEL ({HW_KERNEL_RAW}) ---\n```cpp\n{original_src}\n```"
        f"{_available_kernel_headers()}\n"
        "Rewrite this kernel per the rules and return ONLY the full corrected file."
    )

    client = openai.OpenAI(api_key=api_key)
    try:
        response = complete(client,
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _KERNEL_REPAIR_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1, agent_name="kernel_repair",
        )
    except openai.OpenAIError as exc:
        return _finish(False, "api_error", f"Kernel Repair Agent API call failed: {exc}")

    new_code = _strip_markdown_json(response.text or "")
    if not new_code.strip():
        return _finish(False, "empty_output", "Kernel Repair Agent returned empty output.")
    repair_dir = os.environ.get("WORK_DIR") or work_dir
    os.makedirs(repair_dir, exist_ok=True)
    repair_file = os.path.join(repair_dir, f"kernel_repair_{time.time_ns()}.cpp")
    with open(repair_file, "w") as fh:
        fh.write(new_code)
    event["repair_file"] = repair_file

    # Guardrails: the construct that caused the failure must be gone.
    if failure_class == "unsupported_intrinsic" and _calls_intrinsic(new_code, symbol):
        return _finish(False, "rejected_guardrail",
                       f"Repair rejected: rewritten kernel still calls '{symbol}'.")
    if failure_class == "dynamic_memory" and _uses_dynamic_memory(new_code):
        return _finish(False, "rejected_guardrail",
                       f"Repair rejected: rewritten kernel still uses '{_uses_dynamic_memory(new_code)}'.")
    if failure_class == "recursion" and _recursive_functions(new_code):
        return _finish(False, "rejected_guardrail",
                       "Repair rejected: rewritten kernel is still recursive ("
                       + ", ".join(_recursive_functions(new_code)) + ").")

    # Apply the rewrite, then re-verify + re-inject; revert on any failure.
    open(HW_KERNEL_RAW, "w").write(new_code)

    verified, verify_log = run_verification(kernel_name, descriptor_path, work_dir)
    if not verified:
        open(HW_KERNEL_RAW, "w").write(original_src)
        return _finish(False, "verification_failed",
                       "Repaired kernel failed functional verification:\n" + verify_log[:400])

    if not run_inject_pragmas(kernel_name=kernel_name):
        open(HW_KERNEL_RAW, "w").write(original_src)
        return _finish(False, "pragma_injection_failed", "Pragma injection failed on the repaired kernel.")

    return _finish(True, "repaired",
                   f"Kernel repaired ({failure_class}: {symbol}), re-verified, and re-injected.")


# ---------------------------------------------------------------------------
# Helpers — JSON / markdown stripping
# ---------------------------------------------------------------------------

def _strip_markdown_json(text: str) -> str:
    """Strip an optional ```lang ... ``` fence (json, cpp, c, …) if present."""
    m = re.search(r"```[A-Za-z0-9_+-]*\s*(.*?)\s*```", text, re.DOTALL)
    return m.group(1) if m else text.strip()


def _sanitize_json_numbers(text: str) -> str:
    """Remove Python-style digit separators from numeric literals.

    gpt-4o occasionally emits ``"est_ops": 2_000_000_000`` (underscore separators
    that are legal in Python but invalid JSON), which aborts json.loads. Stripping
    only underscores that sit BETWEEN two digits is safe: it cannot touch string
    identifiers such as NUM_FEATURES (letter-underscore) or the surrounding JSON.
    """
    return re.sub(r"(?<=\d)_(?=\d)", "", text)


_ARITH_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_arith(expr: str):
    """Evaluate a pure-arithmetic expression via a whitelisted AST walk.

    Returns the numeric result, or None if the expression contains anything other
    than numbers and +,-,*,/,//,%,**,() (e.g. an unresolved identifier). No
    builtins or names are ever evaluated, so this is safe on untrusted text.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_OPS:
            return _ARITH_OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ARITH_OPS:
            return _ARITH_OPS[type(node.op)](_ev(node.operand))
        raise ValueError("non-arithmetic node")

    try:
        return _ev(tree)
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def _coerce_est_ops(json_text: str, macro_text: str) -> str:
    """Coerce a non-numeric ``est_ops`` value into a plain JSON integer.

    gpt-4o sometimes returns ``est_ops`` as an UNEVALUATED expression rather than
    an integer, e.g. ``1000000 * 18000 * (NUM_FEATURES * 2)`` — valid Python but
    invalid JSON, which aborts json.loads. We resolve integer ``#define`` macros
    from the source/headers, safely evaluate the arithmetic, and substitute the
    resulting integer (or JSON ``null`` if it still cannot be resolved, which the
    CTC computation tolerates).
    """
    m = re.search(r'("est_ops"\s*:\s*)([^,\n}]+)', json_text)
    if not m:
        return json_text
    raw_val = m.group(2).strip()
    if re.fullmatch(r"-?\d+", raw_val):
        return json_text  # already a plain integer
    expr = raw_val
    for name, val in re.findall(r"#define\s+(\w+)\s+\(?\s*(-?\d+)", macro_text or ""):
        expr = re.sub(rf"\b{re.escape(name)}\b", val, expr)
    value = _safe_arith(expr)
    replacement = str(int(value)) if value is not None else "null"
    return json_text[:m.start(2)] + replacement + json_text[m.end(2):]


# ---------------------------------------------------------------------------
# Outer Loop — Mapper
# ---------------------------------------------------------------------------

def build_mapper_base_prompt() -> str:
    """Mapper system prompt before any feedback addenda (shared with the one-shot baseline)."""
    system_prompt = _MAPPER_BASE_SYSTEM_PROMPT
    if os.environ.get("SHARPE_KERNEL_LANGUAGE") == "c":
        system_prompt += "\nThis oracle compiles ISO C99. Emit C code only: no C++ references, classes, templates, or overloaded functions.\n"
    if os.environ.get("SHARPE_PARTITION_MODE") == "application":
        system_prompt += ("\nAPPLICATION PARTITION VERIFICATION: You may choose the HW boundary; it is NOT fixed to the original entry. "
                          "sw_host_code must contain all remaining software computation and matching HW declarations/calls. "
                          "It is compiled and executed with hw_kernel_code. No original CPU computation is substituted. "
                          "If the input contains main(), preserve its I/O. Otherwise preserve the application entry "
                          + os.environ.get("SHARPE_APPLICATION_ENTRY", "")
                          + " and its exact signature in the generated SW, unless that entry itself is the HW top. "
                          "A separate fixed test driver supplies inputs and captures outputs. "
                          "Do not redefine the HW top in SW.\n")
    elif os.environ.get("SHARPE_VERIFY_TOP"):
        system_prompt += ("\nVerification contract: this run uses a fixed original host. "
                          "Extract the complete entry function " + os.environ["SHARPE_VERIFY_TOP"]
                          + " with its EXACT original signature and all transitive helper definitions. "
                          "Do not select an internal helper as the top; this oracle cannot validate "
                          "a different partition boundary. Copy computation faithfully, without simplification.\n")
    if os.path.exists("typedefs.h"):
        system_prompt += "\nStaged type definitions and actual dimension macros:\n```c\n" + open("typedefs.h").read() + "\n```\n"
    if os.getenv('SHARPE_DISABLE_CTC') == '1':
        system_prompt = re.sub(r'PARTITIONING OBJECTIVE.*?(?=HARD CONSTRAINTS FOR SW HOST:)', '', system_prompt, flags=re.DOTALL)
    return system_prompt


@record_stage("mapper")
def run_mapper(input_file: str, previous_failure_log: str | None = None,
               ctc_feedback: str | None = None) -> dict:
    """Call GPT-4o to partition input_file into SW host + HW kernel.

    If previous_failure_log is provided the repair addendum is appended to the
    system prompt so the model produces a more conservative partition. If
    ctc_feedback is provided (the ESTIMATED CTC of the previous partition), it is
    injected so the Mapper optimizes the estimated CTC rather than a purely
    qualitative objective.

    Returns the parsed mapping dict with keys:
        hw_kernel_name, hw_kernel_code, sw_host_code,
        sw_reasoning, extracted_interfaces, est_ops, ctc_metrics
    Raises RuntimeError on API or parse failure.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not set. Add it to your .env file in the project root."
        )

    source_code = open(input_file).read()

    system_prompt = build_mapper_base_prompt()
    if os.getenv('SHARPE_DISABLE_CTC') == '1':
        ctc_feedback = None
    if previous_failure_log:
        system_prompt += _REPAIR_ADDENDUM.format(error_log=previous_failure_log)
        # If the last partition failed because it CALLED helper functions it never
        # DEFINED (verification compile error "use of undeclared identifier 'X'"),
        # name those functions explicitly so the Mapper pastes their full bodies in.
        missing = _undeclared_identifiers(previous_failure_log)
        if missing:
            system_prompt += _SELF_CONTAINED_ADDENDUM.format(
                names=", ".join(sorted(missing)),
                definitions=_extract_function_defs(source_code, missing))
            log.info("Mapper: %d undefined helper(s) flagged for inlining: %s",
                     len(missing), ", ".join(sorted(missing)))
        log.info("Mapper: enriched prompt with previous failure log (%d chars).",
                 len(previous_failure_log))
    if ctc_feedback:
        system_prompt += _CTC_FEEDBACK_ADDENDUM.format(feedback=ctc_feedback)
        log.info("Mapper: injected ESTIMATED CTC feedback from the previous partition.")

    client = openai.OpenAI(api_key=api_key)
    try:
        response = complete(client,
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content":
                    f"Partition the following C/C++ code:\n\n```cpp\n{source_code}\n```"},
            ],
            temperature=0.2, agent_name="mapper",
        )
    except openai.OpenAIError as exc:
        raise RuntimeError(f"OpenAI API call failed: {exc}") from exc

    raw = response.text
    cleaned = _sanitize_json_numbers(_strip_markdown_json(raw))
    # The Mapper sometimes returns est_ops as an unevaluated arithmetic expression
    # (optionally referencing #define macros); coerce it to a plain integer using
    # the source and any staged typedefs.h so json.loads does not abort.
    macro_text = source_code
    if os.path.exists("typedefs.h"):
        try:
            macro_text += "\n" + open("typedefs.h").read()
        except OSError:
            pass
    cleaned = _coerce_est_ops(cleaned, macro_text)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Mapper returned malformed JSON: {exc}\nRaw response:\n{raw}"
        ) from exc

    result["input_has_main"] = bool(re.search(r"\bmain\s*\(", source_code))
    # Persist intermediate files so inject_pragmas / DSE can read them
    open(HW_KERNEL_RAW, "w").write(result.get("hw_kernel_code", ""))
    open(SW_HOST_RAW,   "w").write(result.get("sw_host_code",   ""))
    log.info("Mapper: kernel='%s'  interfaces=%s",
             result.get("hw_kernel_name"),
             result.get("extracted_interfaces"))
    reasoning = (result.get("sw_reasoning") or "").strip()
    if reasoning:
        log.info("Mapper CTC reasoning: %s", reasoning)

    # Compute the ESTIMATED CTC of this partition (deterministic B from the kernel
    # signature + the Mapper's est_ops) and persist a per-round history so every
    # outer iteration's estimated CTC is preserved. The result is stashed on the
    # mapping dict so the orchestrator can feed it back on re-partition. The
    # staged typedefs.h (next to the kernel) supplies the typedef byte widths and
    # the input source supplies the #define dimensions used to size B.
    headers_text = ""
    if os.path.exists("typedefs.h"):
        try:
            headers_text = open("typedefs.h").read()
        except OSError:
            headers_text = ""
    metrics = compute_partition_metrics(
        result.get("hw_kernel_code", ""),
        result.get("hw_kernel_name") or "",
        result.get("est_ops"),
        source_code,
        headers_text,
    )
    result["ctc_metrics"] = metrics
    _log_and_persist_ctc(metrics)
    return result


def _log_and_persist_ctc(metrics: dict) -> None:
    """Log the computed CTC and append it to the per-round metrics history."""
    B = metrics.get("boundary_bytes_B")
    W = metrics.get("est_ops_W")
    ctc = metrics.get("ctc_bytes_per_op")
    ctc_str = f"{ctc:.5g}" if ctc is not None else "n/a"
    log.info("Mapper CTC (estimated): B_sig=%s bytes  W_ops=%s  CTC=%s bytes/op  ->  %s",
             B, W, ctc_str, metrics.get("classification"))

    history = []
    if os.path.exists(PARTITION_METRICS_JSON):
        try:
            loaded = json.load(open(PARTITION_METRICS_JSON))
            if isinstance(loaded, list):
                history = loaded
        except (OSError, json.JSONDecodeError):
            history = []
    entry = dict(metrics)
    entry["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    history.append(entry)
    try:
        json.dump(history, open(PARTITION_METRICS_JSON, "w"), indent=2)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Between loops — functional verification (native C-simulation)
# ---------------------------------------------------------------------------

def resolve_verify_descriptor(input_file: str, cli_path: str | None) -> str | None:
    """Locate the verify.json for this input.

    Priority: explicit --verify path > verify.json next to the input file > None.
    Returns None if no descriptor is found (verification is then skipped).
    """
    if cli_path:
        return cli_path if os.path.exists(cli_path) else None
    candidate = os.path.join(os.path.dirname(os.path.abspath(input_file)), VERIFY_DESCRIPTOR)
    return candidate if os.path.exists(candidate) else None


@record_stage("native_verification")
def run_verification(kernel_name: str | None, descriptor_path: str | None,
                     work_dir: str) -> tuple[bool, str]:
    """Functionally verify the extracted HW kernel against the golden software.

    Returns (passed, failure_log).
    - passed=True   when the kernel is functionally equivalent OR verification
                    was skipped (no oracle available — non-fatal, preserves the
                    previous behaviour).
    - passed=False  on a functional mismatch or a compile/run error; failure_log
                    is a Mapper-ready message describing the problem.
    """
    evidence_dir = os.environ.get("WORK_DIR") or work_dir
    os.makedirs(evidence_dir, exist_ok=True)
    stamp = str(time.time_ns())
    res = verify_kernel(HW_KERNEL_RAW, kernel_name or "", descriptor_path,
                        work_dir=os.path.join(evidence_dir, "verify_" + stamp),
                        generated_host=SW_HOST_RAW)
    with open(os.path.join(evidence_dir, "verification_" + stamp + ".json"), "w") as fh:
        json.dump(vars(res), fh, indent=2)
    shutil.copy2(HW_KERNEL_RAW, os.path.join(evidence_dir, "kernel_" + stamp + ".cpp"))
    if res.status == "pass":
        log.info("Verification: PASS — candidate matched golden on the configured tests.")
        return True, ""

    if res.status == "skipped":
        log.warning("Verification: SKIPPED — %s", res.detail)
        return True, ""

    # mismatch / compile_error / run_error → real failure, feed back to Mapper.
    log.error("Verification: FAIL (%s).", res.status)
    if res.status == "mismatch":
        header = (
            "CRITICAL — FUNCTIONAL VERIFICATION FAILED:\n"
            "The extracted HW kernel compiled and ran, but its output does NOT match "
            "the original software (C-simulation differential test). The partition "
            "changed the program's behaviour. Re-outline the kernel so it reproduces "
            "the EXACT computation of the original code — include every helper function "
            "and do not drop, reorder, or simplify any logic.\n"
        )
    else:
        header = (
            "CRITICAL — EXTRACTED KERNEL DID NOT BUILD/RUN NATIVELY:\n"
            "The kernel must be a self-contained, compilable C function. Fix missing "
            "helpers, type mismatches, or interface errors reported below.\n"
        )
    return False, header + "\n" + res.detail


# ---------------------------------------------------------------------------
# Between loops — pragma injection
# ---------------------------------------------------------------------------

@record_stage("pragma_injection")
def run_inject_pragmas(kernel_name: str | None = None) -> bool:
    """Run inject_pragmas.py to produce kernel_ready_for_dse.cpp/.json.

    kernel_name: passed as --kernel-name so pragmas are injected only on the
                 correct top-level function in multi-function kernel files.
    Returns True on success, False on failure.
    """
    if kernel_name:
        os.environ["SHARPE_HLS_TOP"] = kernel_name
    os.makedirs(DSE_DATA_FOLDER, exist_ok=True)
    cmd = [sys.executable, "inject_pragmas.py", HW_KERNEL_RAW, "kernel_ready_for_dse"]
    if kernel_name:
        cmd += ["--kernel-name", kernel_name]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("inject_pragmas.py failed:\n%s", result.stderr)
        return False

    # Copy into the data folder LLM-DSE expects.
    # NOTE: src/config.py builds C_CODE_FILE as "<folder>/<benchmark>.c" so the
    # kernel file MUST be copied with a .c extension, not .cpp.
    if os.path.exists(KERNEL_READY_CPP):
        shutil.copy(KERNEL_READY_CPP,
                    os.path.join(DSE_DATA_FOLDER, DSE_BENCHMARK + ".c"))
    if os.path.exists(KERNEL_READY_JSON):
        shutil.copy(KERNEL_READY_JSON,
                    os.path.join(DSE_DATA_FOLDER, DSE_BENCHMARK + ".json"))

    # Copy any .h headers present in the repo root so eval_design can find them
    # and place them alongside top.c inside the Docker workspace.
    for h_file in os.listdir("."):
        if h_file.endswith(".h"):
            shutil.copy(h_file, os.path.join(DSE_DATA_FOLDER, h_file))
    log.info("inject_pragmas: pragma placeholders injected successfully.")
    return True


# ---------------------------------------------------------------------------
# Inner Loop — LLM-DSE
# ---------------------------------------------------------------------------

@record_stage("dse_subprocess")
def run_llm_dse(attempt: int, max_iter: int = 10) -> tuple[bool, str]:
    """Launch src/main.py (LLM-DSE) as a subprocess.

    max_iter: DSE iteration budget. The --no-dse option evaluates only
              the default-pragma design.

    Returns (success: bool, error_summary: str).
    success=True  means a synthesizable DSE point was found (exit code 0).
    success=False means synthesis critically failed; error_summary carries
                  the most relevant lines from stdout/stderr for the Mapper.
    """
    cmd = [
        sys.executable, "-u", "src/main.py",
        "--benchmark", DSE_BENCHMARK,
        "--folder",    DSE_DATA_FOLDER,
        "--max-iter",  str(max_iter),
    ]
    log.info("DSE attempt %d: running %s", attempt, " ".join(cmd))

    # Preserve both streams even when a valid baseline makes the overall DSE
    # exit successfully while individual optimization points have failed.
    log_dir = os.path.join(os.environ.get("WORK_DIR") or WORK_ROOT, "dse_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_stem = os.path.join(log_dir, f"attempt_{attempt}_{time.time_ns()}")
    inputs_dir = log_stem + '.inputs'
    os.makedirs(inputs_dir, exist_ok=True)
    for name in os.listdir(DSE_DATA_FOLDER):
        if name.endswith('.h') or name in (DSE_BENCHMARK + '.c', DSE_BENCHMARK + '.json'):
            shutil.copy2(os.path.join(DSE_DATA_FOLDER, name), os.path.join(inputs_dir, name))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=DSE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as exc:
        for suffix, data in (("stdout", exc.stdout), ("stderr", exc.stderr)):
            if isinstance(data, bytes):
                data = data.decode(errors="replace")
            with open(f"{log_stem}.{suffix}.log", "w") as fh:
                fh.write(data or "")
        return False, f"DSE timed out after {DSE_TIMEOUT_SEC}s."

    for suffix, data in (("stdout", proc.stdout), ("stderr", proc.stderr)):
        with open(f"{log_stem}.{suffix}.log", "w") as fh:
            fh.write(data)
    log.info("DSE full logs: %s.{stdout,stderr}.log", log_stem)
    combined = proc.stdout + proc.stderr

    if proc.returncode == 0:
        log.info("DSE attempt %d: SUCCESS (exit 0).", attempt)
        return True, ""

    # Extract the most informative lines for the failure log.
    # NOTE: keep the Bambu allocation line that names the unsupported operation
    # ("...does not exist a functional unit in the resource library: <op>") — it
    # carries none of the generic keywords but is exactly what the Kernel Repair
    # Agent needs to identify the offending intrinsic.
    error_lines = [
        line for line in combined.splitlines()
        if any(kw in line for kw in (
            "Error", "error", "failed", "WARNING", "unsupported",
            "functional unit", "resource library", "not completely allocated",
        ))
    ]
    error_summary = "\n".join(error_lines[-40:]) or combined[-2000:]
    log.warning("DSE attempt %d: FAILED (exit %d).", attempt, proc.returncode)
    log.debug("DSE stderr tail:\n%s", proc.stderr[-1000:])
    return False, error_summary


# ---------------------------------------------------------------------------
# Output saving
# ---------------------------------------------------------------------------

def save_outputs(mapping: dict, best_source: str | None = None) -> None:
    """Copy final SW + HW files into the output/ directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    kernel_name = mapping.get("hw_kernel_name", "hw_kernel")

    hw_out = os.path.join(OUTPUT_DIR, f"{kernel_name}.cpp")
    sw_out = os.path.join(OUTPUT_DIR, "sw_host.cpp")

    shutil.copy(best_source or HW_KERNEL_RAW, hw_out)
    if best_source:
        for header in Path(best_source).parent.glob("*.h"):
            shutil.copy2(header, Path(OUTPUT_DIR)/header.name)
    shutil.copy(HW_KERNEL_RAW, os.path.join(OUTPUT_DIR, f"{kernel_name}_raw.cpp"))
    shutil.copy(SW_HOST_RAW,   sw_out)
    shutil.copy(SW_HOST_RAW, os.path.join(OUTPUT_DIR, "sw_host.mapper.cpp"))

    # Also copy the pragma-annotated file and DSE config if they exist
    for src_file, dst_name in [
        (KERNEL_READY_CPP,  f"{kernel_name}_dse_ready.cpp"),
        (KERNEL_READY_JSON, f"{kernel_name}_dse_config.json"),
    ]:
        if os.path.exists(src_file):
            shutil.copy(src_file, os.path.join(OUTPUT_DIR, dst_name))

    log.info("Outputs saved to %s/", OUTPUT_DIR)


def write_output_manifest(mapping):
    import hashlib
    kernel = mapping.get("hw_kernel_name", "hw_kernel")
    names = [f"{kernel}.cpp", f"{kernel}_raw.cpp", f"{kernel}_dse_ready.cpp",
             f"{kernel}_dse_config.json", "sw_host.cpp", "sw_host.mapper.cpp",
             "host_integration.json", "best_design.json", "final_verification.json"]
    names += [p.name for p in Path(OUTPUT_DIR).glob('*.h')]
    names += [str(p.relative_to(OUTPUT_DIR)) for p in Path(OUTPUT_DIR, 'host').rglob('*') if p.is_file()]
    files = {name: hashlib.sha256(open(os.path.join(OUTPUT_DIR, name), "rb").read()).hexdigest()
             for name in names if os.path.isfile(os.path.join(OUTPUT_DIR, name))}
    with open(os.path.join(OUTPUT_DIR, "artifacts.json"), "w") as fh:
        json.dump({"kernel": kernel, "partition_mode": os.environ.get("SHARPE_PARTITION_MODE", "unverified"),
                   "files": files}, fh, indent=2)


def print_success_banner(mapping: dict, outer_iter: int, inner_attempt: int) -> None:
    width = 72
    lines = [
        "=" * width,
        " SHARPE — SYNTHESIS SUCCESS ".center(width, "*"),
        "=" * width,
        f"  Kernel function  : {mapping.get('hw_kernel_name')}",
        f"  Interfaces       : {mapping.get('extracted_interfaces')}",
        f"  Outer iterations : {outer_iter}",
        f"  DSE attempts     : {inner_attempt}",
        f"  Output directory : {os.path.abspath(OUTPUT_DIR)}/",
        "=" * width,
        "  HW kernel  →  " + os.path.join(OUTPUT_DIR, f"{mapping.get('hw_kernel_name')}.cpp"),
        "  SW host    →  " + os.path.join(OUTPUT_DIR, "sw_host.cpp"),
        "=" * width,
    ]
    print("\n" + "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Inner DSE/Repair retry loop (shared by legacy + refinement paths)
# ---------------------------------------------------------------------------

def _run_inner_dse_loop(kernel_name: str | None, mapping: dict, outer_iter: int,
                        args: argparse.Namespace, dse_max_iter: int,
                        verify_descriptor: str | None) -> tuple[bool, str]:
    """Run the inner DSE loop (with in-loop Kernel Repair) for one partition.

    Returns (succeeded, last_dse_error). On success, outputs are saved and the
    success banner is printed.
    """
    dse_error = ""
    inner_attempt = 0
    repairs_done = 0
    while inner_attempt < args.inner_retries:
        inner_attempt += 1
        log.info("  DSE attempt %d / %d", inner_attempt, args.inner_retries)
        success, dse_error = run_llm_dse(inner_attempt, dse_max_iter)

        if success:
            manifests = glob.glob(os.path.join(os.environ.get("WORK_DIR") or WORK_ROOT,
                                               "work_*", "best_design.json"))
            if not manifests:
                return False, "DSE exited successfully without a best-design manifest."
            manifest = max(manifests, key=os.path.getmtime)
            best = json.load(open(manifest))
            best_source = best["source"]
            if verify_descriptor:
                verification = verify_kernel(best_source, kernel_name or "", verify_descriptor,
                    work_dir=os.path.join(os.path.dirname(manifest), "verify_best"),
                    generated_host=SW_HOST_RAW)
                with open(os.path.join(os.path.dirname(manifest), "verify_best.json"), "w") as fh:
                    json.dump(vars(verification), fh, indent=2)
                if not verification.ok:
                    return False, "Best synthesized input failed verification: " + verification.detail
            save_outputs(mapping, best_source)
            if (verify_descriptor and os.environ.get("SHARPE_PARTITION_MODE") != "application"
                    and not mapping.get("input_has_main", False)):
                from host_integration import retain_and_verify_host
                retain_and_verify_host(verify_descriptor, os.path.join(OUTPUT_DIR, f"{kernel_name}.cpp"), OUTPUT_DIR,
                                       os.path.join(os.path.dirname(manifest), "verify_host"))
            shutil.copy(manifest, os.path.join(OUTPUT_DIR, "best_design.json"))
            if verify_descriptor:
                shutil.copy2(os.path.join(os.path.dirname(manifest), "verify_best.json"),
                             os.path.join(OUTPUT_DIR, "final_verification.json"))
            write_output_manifest(mapping)
            print_success_banner(mapping, outer_iter, inner_attempt)
            return True, ""

        log.warning("  DSE attempt %d failed. Error summary:\n%s",
                    inner_attempt, dse_error[:500])

        # ── In-loop Kernel Repair Agent ──────────────────────────────────
        if not args.no_repair and repairs_done < REPAIR_MAX_ATTEMPTS:
            repaired, repair_detail = run_kernel_repair(
                kernel_name, dse_error, verify_descriptor, WORK_ROOT)
            if repaired:
                repairs_done += 1
                log.info("  Kernel Repair Agent: %s Retrying DSE.", repair_detail)
                inner_attempt -= 1  # repair-driven retry is a bonus, not a penalty
                continue
            else:
                log.info("  Kernel Repair Agent skipped/failed: %s",
                         repair_detail[:300])

        if inner_attempt < args.inner_retries:
            log.info("  Retrying DSE in 5 s...")
            time.sleep(5)

    return False, dse_error


# ---------------------------------------------------------------------------
# CTC-refinement helpers
# ---------------------------------------------------------------------------

def _fmt_ctc(ctc) -> str:
    return f"{ctc:.5g}" if isinstance(ctc, (int, float)) else "n/a"


def _print_ctc_trajectory(trajectory: list[dict]) -> None:
    """Print the per-iteration CTC trajectory (the Mapper self-improvement trace)."""
    width = 72
    lines = ["=" * width,
             " CTC REFINEMENT TRAJECTORY (lower estimated CTC = heuristic preference) ".center(width, "*"),
             "=" * width,
             f"  {'iter':>4}  {'CTC (bytes/op)':>16}  {'classification':<24} {'decision'}"]
    for row in trajectory:
        lines.append(
            f"  {row['outer_iter']:>4}  {_fmt_ctc(row.get('ctc')):>16}  "
            f"{str(row.get('classification') or '-'):<24} {row.get('status')}"
        )
    lines.append("=" * width)
    print("\n" + "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SHARPE — Software-Hardware Agentic Repair & Partitioning Engine",
    )
    parser.add_argument(
        "input_file",
        help="Path to the heterogeneous C/C++ source file to partition.",
    )
    parser.add_argument(
        "--outer-iters", type=int, default=OUTER_MAX_ITER,
        help=f"Max Mapper re-partitioning attempts (default: {OUTER_MAX_ITER}).",
    )
    parser.add_argument(
        "--inner-retries", type=int, default=INNER_MAX_RETRIES,
        help=f"Max DSE attempts per partition (default: {INNER_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--verify", default=None,
        help="Path to a verify.json descriptor for functional (C-sim) verification. "
             "If omitted, a verify.json next to the input file is used when present.",
    )
    parser.add_argument(
        "--no-verify", action="store_true",
        help="Disable functional verification (not recommended).",
    )
    # ── Optional pipeline stage controls ──────
    parser.add_argument(
        "--no-repair", action="store_true",
        help="ABLATION: disable the in-loop Kernel Repair Agent. Isolates the "
             "Repair Agent's contribution to the Synthesizability/Pass rate.",
    )
    parser.add_argument(
        "--no-dse", action="store_true",
        help="ABLATION: disable pragma exploration; evaluate only the "
             "default-pragma partition (one synthesis). Isolates the DSE "
             "Agent's contribution to QoR.",
    )
    # ── Iterative CTC refinement (Mapper self-improvement demonstration) ──────
    parser.add_argument(
        "--refine-ctc", action="store_true",
        help="Do not stop at the first verified partition: keep re-invoking the "
             "Mapper (guided by the ESTIMATED CTC feedback) to seek a strictly "
             "lower estimated-CTC partition. Keeps the best verified "
             "incumbent (accept/rollback) and runs the final DSE on it. If that "
             "final DSE fails, the HLS diagnostics are fed back to the Mapper for up "
             "to --outer-iters further re-partition rounds (same as the legacy path). "
             "Produces a per-iteration CTC trajectory in partition_metrics.json.",
    )
    parser.add_argument(
        "--refine-eps", type=float, default=REFINE_EPS_DEFAULT,
        help=f"Minimum RELATIVE CTC improvement required to accept a refinement "
             f"round (default: {REFINE_EPS_DEFAULT}; 0 = accept any strict decrease).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if not os.path.exists(args.input_file):
        log.error("Input file not found: %s", args.input_file)
        sys.exit(1)

    log.info("SHARPE starting. Input: %s", args.input_file)
    log.info("Outer loop max iterations: %d  |  Inner DSE retries: %d",
             args.outer_iters, args.inner_retries)

    # Ablation configuration (self-comparison arms).
    dse_max_iter = 2 if args.no_dse else 10
    if args.no_dse:
        log.warning("ABLATION: DSE exploration DISABLED (--no-dse). "
                    "Evaluating the default-pragma partition only.")
    if args.no_repair:
        log.warning("ABLATION: Kernel Repair Agent DISABLED (--no-repair).")

    # Resolve the functional-verification descriptor (may be None → skipped).
    verify_descriptor = None if args.no_verify else resolve_verify_descriptor(
        args.input_file, args.verify)
    if args.no_verify:
        for key in ("SHARPE_VERIFY_DESCRIPTOR", "SHARPE_GENERATED_HOST", "SHARPE_PARTITION_MODE", "SHARPE_VERIFY_TOP", "SHARPE_APPLICATION_ENTRY"):
            os.environ.pop(key, None)
        log.warning("Functional verification DISABLED (--no-verify).")
    elif verify_descriptor:
        contract = json.load(open(verify_descriptor))
        mode = contract.get("partition_mode", "kernel")
        if mode not in ("kernel", "application"):
            raise ValueError("Unknown partition_mode in verification descriptor: " + mode)
        os.environ["SHARPE_PARTITION_MODE"] = mode
        os.environ["SHARPE_APPLICATION_ENTRY"] = contract["original_top"]
        if mode == "kernel":
            os.environ["SHARPE_VERIFY_TOP"] = contract["original_top"]
        else:
            os.environ.pop("SHARPE_VERIFY_TOP", None)
        os.environ["SHARPE_KERNEL_LANGUAGE"] = contract.get("language", "c++")
        os.environ["SHARPE_VERIFY_DESCRIPTOR"] = os.path.abspath(verify_descriptor)
        os.environ["SHARPE_GENERATED_HOST"] = os.path.abspath(SW_HOST_RAW)
        log.info("Functional verification descriptor: %s", verify_descriptor)
    else:
        raise RuntimeError("No verification descriptor found. Supply --verify for a checked run, "
                           "or explicitly use --no-verify for an unverified diagnostic run.")

    previous_failure_log: str | None = None
    previous_ctc_feedback: str | None = None
    succeeded = False

    # ── CTC-refinement state (only used when --refine-ctc is set) ────────────
    incumbent: dict | None = None          # best verified partition so far
    ctc_trajectory: list[dict] = []        # per-iteration CTC trace (for the paper)
    snap_dir = os.path.join(WORK_ROOT, "incumbent")
    if args.refine_ctc:
        log.info("CTC REFINEMENT ENABLED: seeking a strictly lower CTC across "
                 "outer iterations (accept/rollback; final DSE runs once on the "
                 "best verified partition). refine-eps=%.4g", args.refine_eps)

    # ── Outer Loop (Mapper) ──────────────────────────────────────────────────
    for outer_iter in range(1, args.outer_iters + 1):
        log.info("=" * 60)
        log.info("OUTER ITERATION %d / %d", outer_iter, args.outer_iters)
        log.info("=" * 60)

        # Step 1 — Partition
        try:
            mapping = run_mapper(args.input_file, previous_failure_log,
                                 previous_ctc_feedback)
        except RuntimeError as exc:
            log.error("Mapper failed: %s", exc)
            log.error("Cannot continue without a valid partition. Aborting.")
            sys.exit(1)

        kernel_name = mapping.get("hw_kernel_name")
        this_metrics = mapping.get("ctc_metrics") or {}
        this_ctc = this_metrics.get("ctc_bytes_per_op")
        # Carry the ESTIMATED CTC of this partition forward so a re-partition is
        # guided by the computed estimate, not just the qualitative objective.
        previous_ctc_feedback = None if os.getenv('SHARPE_DISABLE_CTC') == '1' else format_ctc_feedback(this_metrics)

        # Step 1.5 — Functional verification gate (native C-simulation).
        # HLS pragmas do not change functionality, so verifying the extracted
        # kernel HERE (before any Bambu work) is enough to reject a wrong or
        # degenerate ("empty shell") partition and route it back to the Mapper.
        verified, verify_log = run_verification(kernel_name, verify_descriptor, WORK_ROOT)
        if not verified:
            log.warning("Partition rejected by functional verification. "
                        "Re-partitioning (outer loop).")
            previous_failure_log = verify_log
            ctc_trajectory.append({"outer_iter": outer_iter, "ctc": this_ctc,
                                   "classification": this_metrics.get("classification"),
                                   "accepted": False, "status": "verify_fail"})
            continue
        previous_failure_log = None  # verified OK — do not carry a stale repair log

        # ── CTC REFINEMENT PATH ───────────────────────────────────────────
        # Do NOT run DSE per iteration; instead keep the best verified partition
        # and drive the Mapper (via the estimated-CTC feedback) toward a lower CTC.
        if args.refine_ctc:
            improved, decision_reason = ctc_improvement(
                this_metrics, incumbent["mapping"].get("ctc_metrics", {}) if incumbent else {},
                args.refine_eps,
            )
            if incumbent is None or improved:
                prev_ctc = incumbent["ctc"] if incumbent else None
                os.makedirs(snap_dir, exist_ok=True)
                shutil.copy(HW_KERNEL_RAW, os.path.join(snap_dir, HW_KERNEL_RAW))
                shutil.copy(SW_HOST_RAW,   os.path.join(snap_dir, SW_HOST_RAW))
                incumbent = {"mapping": mapping, "ctc": this_ctc,
                             "kernel_name": kernel_name, "outer_iter": outer_iter}
                ctc_trajectory.append({"outer_iter": outer_iter, "ctc": this_ctc,
                                       "classification": this_metrics.get("classification"),
                                       "accepted": True, "status": "accepted",
                                       "reason": decision_reason if improved else "initial_verified_candidate"})
                if prev_ctc is None:
                    log.info("Refinement: first verified partition accepted "
                             "(CTC=%s, %s).", _fmt_ctc(this_ctc),
                             this_metrics.get("classification"))
                else:
                    log.info("Refinement: ESTIMATED CTC decreased %s -> %s (accepted).",
                             _fmt_ctc(prev_ctc), _fmt_ctc(this_ctc))
                continue  # seek an even lower CTC next round
            else:
                ctc_trajectory.append({"outer_iter": outer_iter, "ctc": this_ctc,
                                       "classification": this_metrics.get("classification"),
                                       "accepted": False, "status": "no_improvement",
                                       "reason": decision_reason})
                log.info("Refinement: candidate not accepted (%s; estimated CTC %s, incumbent %s). "
                         "Stopping refinement; keeping the verified incumbent.",
                         decision_reason, _fmt_ctc(this_ctc), _fmt_ctc(incumbent["ctc"]))
                break

        # ── LEGACY PATH (stop at the first synthesizable, verified partition) ─
        # Step 2 — Inject pragmas
        if not run_inject_pragmas(kernel_name=kernel_name):
            log.error("Pragma injection failed. Skipping DSE for this partition.")
            previous_failure_log = (
                "inject_pragmas.py could not detect any synthesizable loops in the "
                "extracted HW kernel. The kernel may be too complex or contain "
                "unsupported constructs. Please produce a simpler HW function."
            )
            continue

        # Step 3 — Inner Loop (DSE / Repair)
        succeeded, dse_error = _run_inner_dse_loop(
            kernel_name, mapping, outer_iter, args, dse_max_iter, verify_descriptor)
        if succeeded:
            break

        # All inner retries exhausted — feed error back to Mapper
        log.warning(
            "All %d DSE attempts failed for outer iteration %d. "
            "Feeding error back to Mapper for re-partitioning.",
            args.inner_retries, outer_iter,
        )
        previous_failure_log = dse_error

    # ── Final DSE on the best refined partition (refinement mode only) ────────
    if args.refine_ctc and incumbent is not None:
        log.info("=" * 60)
        log.info("REFINEMENT COMPLETE — best partition from outer iteration %d "
                 "(CTC=%s). Running the final DSE once on it.",
                 incumbent["outer_iter"], _fmt_ctc(incumbent["ctc"]))
        log.info("=" * 60)
        _print_ctc_trajectory(ctc_trajectory)
        # Later Mapper calls overwrote the working files — restore the incumbent.
        shutil.copy(os.path.join(snap_dir, HW_KERNEL_RAW), HW_KERNEL_RAW)
        shutil.copy(os.path.join(snap_dir, SW_HOST_RAW),   SW_HOST_RAW)
        best_kernel = incumbent["kernel_name"]
        final_error = ""
        if run_inject_pragmas(kernel_name=best_kernel):
            succeeded, final_error = _run_inner_dse_loop(
                best_kernel, incumbent["mapping"], incumbent["outer_iter"],
                args, dse_max_iter, verify_descriptor)
        else:
            log.error("Pragma injection failed on the best partition; cannot "
                      "produce a final synthesizable design.")
            final_error = (
                "inject_pragmas.py could not detect any synthesizable loops in the "
                "extracted HW kernel. The kernel may be too complex or contain "
                "unsupported constructs. Please produce a simpler HW function."
            )

        # ── Fallback: re-partition after a synthesis failure (matches legacy) ──
        # Like the legacy path, a failed inner loop sends the HLS diagnostics back
        # to the Mapper. The fallback has its own budget of --outer-iters rounds,
        # each of which is map -> verify -> pragma injection -> inner loop.
        previous_failure_log = final_error or previous_failure_log
        rounds_used = len(ctc_trajectory)
        fallback_budget = 0 if succeeded else args.outer_iters
        for fallback_iter in range(1, fallback_budget + 1):
            log.info("=" * 60)
            log.info("FALLBACK RE-PARTITION %d / %d (final DSE failed on the CTC incumbent)",
                     fallback_iter, args.outer_iters)
            log.info("=" * 60)
            try:
                mapping = run_mapper(args.input_file, previous_failure_log,
                                     previous_ctc_feedback)
            except RuntimeError as exc:
                log.error("Mapper failed: %s", exc)
                log.error("Cannot continue without a valid partition. Aborting.")
                sys.exit(1)
            kernel_name = mapping.get("hw_kernel_name")
            this_metrics = mapping.get("ctc_metrics") or {}
            previous_ctc_feedback = None if os.getenv('SHARPE_DISABLE_CTC') == '1' else format_ctc_feedback(this_metrics)
            row = {"outer_iter": rounds_used + fallback_iter,
                   "ctc": this_metrics.get("ctc_bytes_per_op"),
                   "classification": this_metrics.get("classification"), "accepted": False}
            verified, verify_log = run_verification(kernel_name, verify_descriptor, WORK_ROOT)
            if not verified:
                ctc_trajectory.append({**row, "status": "fallback_verify_fail"})
                previous_failure_log = verify_log
                continue
            if not run_inject_pragmas(kernel_name=kernel_name):
                ctc_trajectory.append({**row, "status": "fallback_pragma_injection_fail"})
                previous_failure_log = (
                    "inject_pragmas.py could not detect any synthesizable loops in the "
                    "extracted HW kernel. The kernel may be too complex or contain "
                    "unsupported constructs. Please produce a simpler HW function."
                )
                continue
            succeeded, dse_error = _run_inner_dse_loop(
                kernel_name, mapping, rounds_used + fallback_iter, args, dse_max_iter,
                verify_descriptor)
            ctc_trajectory.append({**row, "accepted": succeeded,
                                   "status": "fallback_synthesized" if succeeded else "fallback_dse_fail"})
            if succeeded:
                break
            log.warning("Fallback round %d: all DSE attempts failed. Feeding error back to Mapper.",
                        fallback_iter)
            previous_failure_log = dse_error
        if ctc_trajectory and ctc_trajectory[-1]["status"].startswith("fallback"):
            _print_ctc_trajectory(ctc_trajectory)

    # ── Final outcome ────────────────────────────────────────────────────────
    if not succeeded:
        log.error("=" * 60)
        log.error("SHARPE FAILED: could not find a synthesizable partition after "
                  "%d outer iterations × %d DSE retries.",
                  args.outer_iters, args.inner_retries)
        log.error("Last DSE error summary:\n%s", previous_failure_log)
        log.error("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()

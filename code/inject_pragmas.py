"""
inject_pragmas.py — Pragma Placeholder Injector for LLM-DSE

Reads target_hw_kernel.cpp, injects:
  - #pragma ACCEL kernel above the top-level function definition
  - #pragma ACCEL PARALLEL FACTOR=auto{__PARA__LX} above each outermost loop

The Bambu backend searches loop unrolling only. Its function-pipeline directive
is not an implementation of Merlin's loop-pipeline/flatten options.

Saves the annotated code to kernel_ready_for_dse.cpp and also generates
the companion <benchmark>.json design-space config required by LLM-DSE.

Usage:
    python inject_pragmas.py [input.cpp] [output_stem]

    input.cpp    — defaults to target_hw_kernel.cpp
    output_stem  — stem for output files (default: kernel_ready_for_dse)
                   produces <stem>.cpp and <stem>.json
"""

import re
import sys
import json
import os

# ---------------------------------------------------------------------------
# Design-space options written into the companion JSON
# ---------------------------------------------------------------------------
PARA_OPTIONS  = "[x for x in [1,2,4,8]]"
PARA_DEFAULT  = 1

# Regex that matches a C/C++ top-level function definition line.
# Handles plain functions and templated/qualified ones conservatively.
FUNC_DEF_RE = re.compile(
    r'^\s*(?:(?:static|inline|extern|__attribute__\S*)\s+)*'
    r'(?:void|int|float|double|bool|char|unsigned|long|short|auto)\s+'
    r'\w+\s*\('
)

# Matches a for/while loop line, optionally preceded by a C label (e.g. TRIANGLES:)
LOOP_RE = re.compile(r'^\s*(?:\w+\s*:\s*)?(?:for|while)\s*[\(\{]')


def _count_braces(line: str) -> int:
    """Net brace count for a single line (ignores strings/comments heuristically)."""
    # Strip single-line comments before counting
    stripped = re.sub(r'//.*', '', line)
    # Strip string literals before counting
    stripped = re.sub(r'"(?:[^"\\]|\\.)*"', '', stripped)
    return stripped.count('{') - stripped.count('}')


def inject(source: str, kernel_name: str | None = None) -> tuple:
    """
    Returns (annotated_source: str, design_space: dict).
    design_space maps placeholder names to their LLM-DSE config dicts.

    kernel_name: if provided, only THIS function receives #pragma ACCEL kernel
                 and PARALLEL pragmas. All other functions are passed
                 through unchanged.  If None, the LAST top-level function is used.
    """
    # ── Pass 1: find which line each top-level function definition starts on ──
    # We need this so we can target the correct function in pass 2.
    lines = source.splitlines(keepends=True)
    depth = 0
    toplevel_funcs: list[tuple[int, str]] = []   # (line_index, func_name)
    for idx, line in enumerate(lines):
        if depth == 0 and FUNC_DEF_RE.match(line):
            m = re.search(r'\b(\w+)\s*\(', line)
            if m:
                toplevel_funcs.append((idx, m.group(1)))
        depth += _count_braces(line)

    # Determine the target function
    if kernel_name:
        target_func_lines = {li for li, fn in toplevel_funcs if fn == kernel_name}
        if not target_func_lines:
            raise ValueError("Requested HW top was not found by pragma injection: " + kernel_name)
    else:
        # Default: last top-level function in the file
        target_func_lines = {toplevel_funcs[-1][0]} if toplevel_funcs else set()

    # ── Pass 2: inject pragmas only for the target function ──────────────────
    out = []
    design_space: dict = {}

    depth = 0
    in_target_func = False   # True only while inside the target function body
    entered_body   = False   # True once depth has gone > 0 after func detection
    loop_idx = 0

    i = 0
    while i < len(lines):
        line = lines[i]

        # ── Detect top-level function definitions ────────────────────────────
        if depth == 0 and FUNC_DEF_RE.match(line):
            if i in target_func_lines:
                out.append('#pragma ACCEL kernel\n')
                in_target_func = True
                entered_body   = False   # reset: haven't seen { yet
            else:
                in_target_func = False
                entered_body   = False

        # ── Detect outermost loops INSIDE the target function only ───────────
        if in_target_func and depth == 1 and LOOP_RE.match(line):
            lname = f'L{loop_idx}'
            para_key = f'__PARA__{lname}'

            out.append(f'#pragma ACCEL PARALLEL FACTOR=auto{{{para_key}}}\n')

            design_space[para_key] = {
                "default":  PARA_DEFAULT,
                "ds_type":  "PARALLEL",
                "options":  PARA_OPTIONS,
                "order":    "0 if x&(x-1)==0 else 1",
            }
            loop_idx += 1

        out.append(line)
        depth += _count_braces(line)

        # Mark that we've entered the function body once depth > 0
        if in_target_func and depth > 0:
            entered_body = True

        # Reset only after the function body has been fully closed
        # (depth returns to 0 AFTER having gone above 0).
        if in_target_func and entered_body and depth == 0:
            in_target_func = False
            entered_body   = False

        i += 1

    return ''.join(out), design_space


def build_json(kernel_name: str, design_space: dict) -> dict:
    return {
        "design-space.definition": design_space,
        "kernel": kernel_name,
    }


def extract_kernel_name(source: str) -> str:
    m = re.search(r'\bvoid\s+(\w+)\s*\(', source)
    return m.group(1) if m else "kernel"


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Inject #pragma ACCEL placeholders for LLM-DSE")
    parser.add_argument("input_file",  nargs="?", default="target_hw_kernel.cpp",
                        help="Input C/C++ kernel file (default: target_hw_kernel.cpp)")
    parser.add_argument("output_stem", nargs="?", default="kernel_ready_for_dse",
                        help="Output file stem — produces <stem>.cpp and <stem>.json")
    parser.add_argument("--kernel-name", default=None,
                        help="Name of the top-level HLS kernel function. "
                             "If omitted the last top-level function is used.")
    args = parser.parse_args()

    input_file  = args.input_file
    output_stem = args.output_stem

    if not os.path.exists(input_file):
        print(f"[ERROR] Input file not found: {input_file}")
        sys.exit(1)

    source = open(input_file).read()
    kernel_name = args.kernel_name or extract_kernel_name(source)
    annotated, design_space = inject(source, kernel_name=kernel_name)

    if not design_space:
        print("[WARN] No loops were detected — no PARALLEL pragmas injected.")
        print("       Check that the file contains a top-level C function with for/while loops.")

    # Write annotated C file
    cpp_out = f"{output_stem}.cpp"
    open(cpp_out, "w").write(annotated)
    print(f"[OK] Annotated kernel written to: {cpp_out}")

    # Write companion JSON design-space config
    json_out = f"{output_stem}.json"
    open(json_out, "w").write(json.dumps(build_json(kernel_name, design_space), indent=4))
    print(f"[OK] Design-space config written to: {json_out}")

    print(f"\n--- Injection Summary ---")
    print(f"Kernel function  : {kernel_name}")
    print(f"Loops annotated  : {len(design_space)}")
    print("Backend scope   : loop unrolling; loop pipeline/flatten unsupported")
    for k in design_space:
        print(f"  {k:25s} default={design_space[k]['default']!r}")
    print(f"\nNext step:")
    print(f"  cp {cpp_out} data/<your_folder>/{output_stem}.cpp")
    print(f"  cp {json_out} data/<your_folder>/{output_stem}.json")
    print(f"  python src/main.py --benchmark {output_stem} --folder data/<your_folder>")


if __name__ == "__main__":
    main()

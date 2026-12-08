"""Application-level RTL co-simulation for Bambu (ELF testbench mode).

The whole application (fixed driver + generated SW) is linked against a shared
library that exports the HW top. Bambu runs it with
``--generate-tb=elf:<app> --simulate``: every call of the HW top is intercepted
and executed in RTL simulation, so the reported cycles are the dynamic cycles of
the real workload, summed over all calls.

A generated shim registers the byte size of every array parameter with the MDPI
driver before each call (``m_param_alloc``); Bambu otherwise maps only one byte
per pointer parameter. Array parameters therefore need constant dimensions.
Everything here runs inside the Bambu container; nothing is linked from the
original CPU kernel.
"""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from typing import List

from verifier import VerifyDescriptor

CONTAINER_WORK = "/tmp/sharpe"          # bambu_evaluator copies the design dir here
COSIM_DIR = "cosim"


class CosimUnavailable(ValueError):
    """The design cannot be co-simulated (unsupported interface or descriptor)."""


@dataclass
class CosimPlan:
    tb_args: List[str]
    app: str                           # container path of the executable
    mounts: List[str] = field(default_factory=list)   # host paths mounted read-only


def _mask(source: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/',
                  lambda m: ''.join('\n' if c == '\n' else ' ' for c in m.group(0)), source)


def _split_params(text: str) -> List[str]:
    params, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += ch in "([<"
        depth -= ch in ")]>"
        if ch == "," and depth == 0:
            params.append(text[start:i])
            start = i + 1
    params.append(text[start:])
    params = [p.strip() for p in params]
    return [] if params in ([""], ["void"]) else params


def parse_top_signature(source: str, top: str):
    """Return (return_prefix, params_text, params) for the definition of ``top``."""
    masked = _mask(source)
    defs = list(re.finditer(r"\b" + re.escape(top) + r"\s*\(", masked))
    for m in reversed(defs):
        depth, i = 1, m.end()
        while i < len(masked) and depth:
            depth += (masked[i] == "(") - (masked[i] == ")")
            i += 1
        if re.match(r"\s*(?:const\s*)?\{", masked[i:]):
            close = i - 1
            break
    else:
        raise CosimUnavailable(f"No definition of HW top '{top}' found")
    boundary = max(masked.rfind(";", 0, m.start()), masked.rfind("}", 0, m.start()))
    # Use the masked text: comments between the previous statement and the name are blanked.
    prefix_lines = [l for l in masked[boundary + 1:m.start()].splitlines()
                    if not l.strip().startswith("#")]
    prefix = " ".join(prefix_lines)
    # `extern "C"` on the definition (or an enclosing `extern "C" {` block) gives the top C linkage.
    c_linkage = bool(re.search(r'\bextern\s*"C"', prefix)) or _inside_extern_c_block(masked, source, m.start())
    prefix = re.sub(r'\bextern\s*"C"\s*\{?|\b(?:static|inline|extern)\b', " ", prefix).strip()
    if not prefix:
        raise CosimUnavailable(f"Could not determine the return type of '{top}'")
    params_text = source[m.end():close]
    return prefix, params_text, _split_params(params_text), c_linkage


def _inside_extern_c_block(masked: str, source: str, pos: int) -> bool:
    """True if pos lies inside an unclosed `extern "C" {` block."""
    depth_stack = []
    for m in re.finditer(r'extern\s*"C"\s*\{|\{|\}', source[:pos]):
        if masked[m.start()] == " ":          # inside a comment/literal
            continue
        token = m.group(0)
        if token == "}":
            if depth_stack:
                depth_stack.pop()
        else:
            depth_stack.append(token != "{")
    return any(depth_stack)


def generate_shim(source: str, top: str, kernel_include: str, c_linkage: bool,
                  pointer_sizes: dict | None = None) -> str:
    """pointer_sizes: optional {param: C++ byte-size expression} for unsized pointer/array params."""
    pointer_sizes = pointer_sizes or {}
    prefix, params_text, params, top_c_linkage = parse_top_signature(source, top)
    c_linkage = c_linkage or top_c_linkage
    allocs, args = [], []
    for idx, p in enumerate(params):
        if "&" in p or "(" in p:
            raise CosimUnavailable(f"Unsupported HW-top parameter for co-simulation: '{p}'")
        bare = re.search(r"([A-Za-z_]\w*)\s*(?:\[\s*\])?\s*$", p)
        if bare and bare.group(1) in pointer_sizes and ("*" in p or re.search(r"\[\s*\]", p)):
            allocs.append(f"    m_param_alloc({idx}, (unsigned long)({pointer_sizes[bare.group(1)]}));")
            args.append(bare.group(1))
            continue
        if "[" in p:
            name = re.search(r"([A-Za-z_]\w*)\s*\[", p)
            if not name or re.search(r"\[\s*\]", p):
                raise CosimUnavailable(f"HW-top array parameter needs constant dimensions: '{p}'")
            alias = f"__sharpe_t{idx}"
            typedef = p[:name.start(1)] + alias + p[name.end(1):]
            allocs.append(f"    typedef {typedef};\n    m_param_alloc({idx}, sizeof({alias}));")
            args.append(name.group(1))
        elif "*" in p:
            raise CosimUnavailable(f"HW-top pointer parameter has no known size: '{p}' "
                                   "(declare it as a constant-size array)")
        else:
            name = re.search(r"([A-Za-z_]\w*)\s*$", p)
            if not name:
                raise CosimUnavailable(f"Unnamed HW-top parameter: '{p}'")
            args.append(name.group(1))
    linkage = 'extern "C" ' if c_linkage else ""
    return (
        "// Generated by SHARPE cosim.py: registers HW-top buffer sizes, then calls the HW top.\n"
        f"#define {top} __sharpe_shadow_{top}\n"
        f'#include "{kernel_include}"\n'
        f"#undef {top}\n"
        'extern "C" void m_param_alloc(unsigned char idx, unsigned long size) __attribute__((weak));\n'
        f"{linkage}{prefix} {top}({params_text});\n"
        # The SW's own declaration of the top (renamed to the entry) carries the same linkage.
        f"{linkage}{prefix} __sharpe_entry_{top}({params_text}) {{\n"
        "  if (m_param_alloc) {\n" + "\n".join(allocs) + "\n  }\n"
        f"  return {top}({', '.join(args)});\n"
        "}\n"
    )


def prepare(kernel_path: str, top: str, descriptor_path: str, generated_host: str,
            repo_root: str, pointer_sizes: dict | None = None) -> CosimPlan:
    """Write cosim/{shim.cpp,build.sh} next to the kernel and return the Bambu plan."""
    desc = VerifyDescriptor.load(descriptor_path)
    if not generated_host or not os.path.isfile(generated_host):
        raise CosimUnavailable("Co-simulation requires the generated SW host")
    if desc.partition_mode != "application" or desc.candidate_sources is None:
        raise CosimUnavailable("Co-simulation requires an application-mode descriptor")
    absp = lambda p: p if os.path.isabs(p) else os.path.join(repo_root, p)
    design_dir = os.path.dirname(os.path.abspath(kernel_path))
    kernel_name = os.path.basename(kernel_path)
    c_linkage = desc.language == "c" or kernel_name.endswith(".c")
    source = open(kernel_path).read()
    os.makedirs(os.path.join(design_dir, COSIM_DIR), exist_ok=True)
    with open(os.path.join(design_dir, COSIM_DIR, "shim.cpp"), "w") as fh:
        fh.write(generate_shim(source, top, "../" + kernel_name, c_linkage, pointer_sizes))
    host_copy = os.path.join(design_dir, COSIM_DIR, "generated_sw.cpp")
    with open(generated_host) as src, open(host_copy, "w") as dst:
        dst.write(src.read())

    work = CONTAINER_WORK + "/" + COSIM_DIR
    sw_sources = [absp(s) for s in desc.candidate_sources] + [work + "/generated_sw.cpp"]
    includes = [CONTAINER_WORK, os.path.dirname(absp(generated_host))] + [absp(d) for d in desc.include_dirs]
    flags = ["-m64", "-O2", "-w", f"-std={desc.std}", *desc.cxxflags,
             *[f"-D{d}" for d in desc.defines]]
    for header in desc.force_includes:
        flags += ["-include", header]
    for inc in includes:
        flags += ["-I", inc]
    q = lambda xs: " ".join(shlex.quote(x) for x in xs)
    lib_cc = "gcc -x c" if c_linkage else "g++"
    lines = ["set -e", f"cd {work}",
             f"{lib_cc} {q(flags if not c_linkage else [f for f in flags if not f.startswith('-std=')])} "
             f"-fPIC -shared -Wl,-Bsymbolic {q([CONTAINER_WORK + '/' + kernel_name])} -o libhw.so -lm"]
    objs = []
    for i, src in enumerate(sw_sources):
        obj = f"sw{i}.o"
        lines.append(f"g++ {q(flags)} -D{top}=__sharpe_entry_{top} -c {q([src])} -o {obj}")
        objs.append(obj)
    lines.append(f"g++ {q(flags)} -c shim.cpp -o shim.o")
    lines.append(f"g++ -m64 {' '.join(objs)} shim.o -L. -lhw -Wl,-rpath,{work} -lm -o app")
    with open(os.path.join(design_dir, COSIM_DIR, "build.sh"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    tb_args = [a.replace("{root}", repo_root) for a in desc.run_args]
    referenced = [absp(s) for s in desc.candidate_sources] + [absp(d) for d in desc.include_dirs]
    referenced += [a for a in tb_args if os.path.isabs(a)]
    mount = os.path.commonpath([os.path.abspath(repo_root)] + [os.path.abspath(p) for p in referenced])
    return CosimPlan(tb_args=tb_args, app=work + "/app", mounts=[mount])

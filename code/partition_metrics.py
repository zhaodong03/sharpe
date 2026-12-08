"""Estimated communication-to-computation (CTC): B_sig / estimated W_ops.

B_sig sums interface capacities once per argument under an LP64 byte-width model
(ap/ac payloads use ceil(bits/8)). It is not measured transfer traffic: directions,
repeated calls, aliasing and residency are not modeled. Unknown dimensions/types
make the total and ratio unknown. W_ops is a positive integer supplied by the
Mapper, not an independently measured operation count. Lower ratios are preferred
as a heuristic; ratio bands do not establish compute/memory bottlenecks or speedup.
Historical JSON keys remain compatible; explicit basis fields describe the metric.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re

# Byte widths for the primitive C/C++ types we expect on kernel interfaces.
# Unknown/custom types without a resolved width remain unknown.
_TYPE_BYTES = {
    "bool": 1, "char": 1, "signed char": 1, "unsigned char": 1,
    "short": 2, "short int": 2, "unsigned short": 2, "unsigned short int": 2,
    "int": 4, "signed int": 4, "unsigned int": 4, "unsigned": 4,
    "long": 8, "long int": 8, "unsigned long": 8, "unsigned long int": 8,
    "long long": 8, "unsigned long long": 8,
    "float": 4, "double": 8, "long double": 16,
    "int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2,
    "int32_t": 4, "uint32_t": 4, "int64_t": 8, "uint64_t": 8,
    "size_t": 8, "ssize_t": 8, "ptrdiff_t": 8,
}

# Legacy numeric thresholds retained as descriptive ratio bands only.
_LOW_CTC_MAX = 0.005
_MODERATE_CTC_MAX = 0.05
_HIGH_CTC_MAX = 0.15


def _primitive_bytes(base_type: str):
    """Byte width of a primitive C type spelling, or None if not primitive."""
    bt = " ".join(base_type.split()).strip()
    if bt in _TYPE_BYTES:
        return _TYPE_BYTES[bt]
    return None


def _type_bytes(base_type: str, type_table: dict | None = None) -> int | None:
    """Byte width of an interface argument type: custom typedef -> primitive ->
    unknown if unresolved."""
    bt = " ".join((base_type or "").split()).strip()
    table = type_table or {}
    # Match the full spelling; never infer a width from a partial type name.
    if bt in table:
        return table[bt]
    prim = _primitive_bytes(bt)
    if prim is not None:
        return prim
    return None


# --- macro (#define) resolution -------------------------------------------
_INT_EXPR_RE = re.compile(r"^[\s\d+\-*/()%]*$")


def _collect_defines(*texts: str) -> dict:
    """Collect object-like ``#define NAME value`` macros from the given texts."""
    defines: dict[str, str] = {}
    for text in texts:
        if not text:
            continue
        for m in re.finditer(
                r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+(.+?)[ \t]*$",
                text, re.MULTILINE):
            name, val = m.group(1), m.group(2)
            val = re.sub(r"/\*.*?\*/", "", val)
            val = val.split("//")[0].strip()
            defines[name] = val
    return defines


def _eval_int(expr: str | None, defines: dict):
    """Evaluate an integer dimension expression, substituting #define macros.

    Returns an int, or None if the expression cannot be resolved to a constant.
    """
    if not expr:
        return None
    e = expr.strip()
    for _ in range(24):
        if not re.search(r"[A-Za-z_]", e):
            break
        new = re.sub(
            r"[A-Za-z_]\w*",
            lambda m: "(" + defines[m.group(0)] + ")" if m.group(0) in defines
            else m.group(0),
            e)
        if new == e:
            break
        e = new
    if re.search(r"[A-Za-z_]", e) or not _INT_EXPR_RE.match(e):
        return None
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, (ast.Div, ast.Mod)):
                # C integer division truncates toward zero, including negatives.
                quotient = (abs(left) // abs(right)) * (-1 if (left < 0) != (right < 0) else 1)
                return quotient if isinstance(node.op, ast.Div) else left - quotient * right
        raise ValueError('unsupported dimension expression')

    try:
        return evaluate(ast.parse(e, mode='eval').body)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return None


def _collect_type_bytes(text: str, defines: dict) -> dict:
    """Resolve ``typedef`` byte widths (primitives, ap_*/ac_* HLS types, chains)."""
    table: dict[str, int] = {}
    if not text:
        return table
    raw: dict[str, str] = {}
    for m in re.finditer(r"\btypedef\b([^;{}]+?)\b([A-Za-z_]\w*)\s*;", text):
        raw[m.group(2).strip()] = m.group(1).strip()

    def resolve(base: str, _depth: int = 0):
        if _depth > 24 or not base:
            return None
        b = base.strip()
        if any(c in b for c in '*&[]'):
            return None  # A typedef pointer/reference is not one payload element.
        # Arbitrary-precision HLS types: width in bits -> ceil(bits/8).
        mm = (re.search(r"\bap_u?int\s*<\s*([^,>]+)", b)
              or re.search(r"\bap_u?fixed\s*<\s*([^,>]+)", b)
              or re.search(r"\bac_u?int\s*<\s*([^,>]+)", b)
              or re.search(r"\bac_u?fixed\s*<\s*([^,>]+)", b))
        if mm:
            n = _eval_int(mm.group(1), defines)
            if n is not None and n > 0:
                return (n + 7) // 8
        prim = _primitive_bytes(re.sub(r"[*&]", " ", b))
        if prim is not None:
            return prim
        cand_tokens = re.sub(r"<.*", "", b).split()
        if cand_tokens:
            cand = cand_tokens[-1]
            if cand in table:
                return table[cand]
            if cand in raw:
                return resolve(raw[cand], _depth + 1)
        return None

    for name, base in raw.items():
        val = resolve(base)
        if val is not None:
            table[name] = val
    return table



def _loc(text: str | None) -> int:
    return sum(1 for ln in (text or "").splitlines() if ln.strip())


def _find_param_string(code: str, top_name: str) -> str | None:
    """Return the raw parameter list of the top function's DEFINITION, or None.

    Matches ``<type> top_name ( ... ) {`` (definition), not a call site (which is
    followed by ``;`` or an expression rather than ``{``).
    """
    if not top_name:
        return None
    m = re.search(r"\b" + re.escape(top_name) + r"\s*\(([^;{]*?)\)\s*\{",
                  code, re.DOTALL)
    return m.group(1) if m else None


def _split_params(param_str: str) -> list[str]:
    """Split a C parameter list on top-level commas (ignoring commas in []/())."""
    params, depth, cur = [], 0, ""
    for ch in param_str:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            params.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        params.append(cur)
    return [p.strip() for p in params if p.strip()]


def _parse_param(param: str, defines: dict, type_table: dict) -> dict | None:
    p = param.strip()
    if p in ("void", ""):
        return None

    dims = re.findall(r"\[([^\]]*)\]", p)
    elem_count = 1
    unbounded = False
    for d in dims:
        v = _eval_int(d, defines)
        if v is None or v <= 0:
            unbounded = True          # macro/expr we cannot resolve to a constant
        else:
            elem_count *= v

    declarator = re.sub(r"\[[^\]]*\]", " ", p)
    if any(marker in declarator for marker in ('*', '&', '(', ')', '...')):
        unbounded = True  # Unsupported declarator or unknown payload extent.

    t = re.sub(r"\[[^\]]*\]", " ", p)  # drop array dims
    t = t.replace("*", " ")
    t = re.sub(r"\b(const|volatile|restrict|__restrict|__restrict__|register)\b",
               " ", t)
    tokens = t.split()
    if len(tokens) > 1:
        name = tokens[-1]
        type_tokens = tokens[:-1]
    else:
        name = ""
        type_tokens = tokens
    base_type = " ".join(type_tokens)
    bytes_each = _type_bytes(base_type, type_table)
    return {
        "name": name,
        "type": base_type,
        "elements": None if unbounded else elem_count,
        "bytes_each": bytes_each,
        "bytes": elem_count * bytes_each if not unbounded and bytes_each is not None else None,
        "unbounded": unbounded,
        "unknown_reason": ('unresolved or unsupported extent/declarator' if unbounded
                           else 'unresolved element type' if bytes_each is None else None),
    }


def boundary_bytes(code: str, top_name: str, defines: dict | None = None,
                   type_table: dict | None = None):
    """Return (total_bytes, per-argument breakdown) for the kernel interface.

    total_bytes is None when any parameter extent/type is unresolved or the signature is missing.
    """
    defines = defines or {}
    type_table = type_table or {}
    ps = _find_param_string(code, top_name)
    if ps is None:
        return None, []
    breakdown = [i for raw in _split_params(ps)
                 if (i := _parse_param(raw, defines, type_table))]
    total = None if any(i['bytes'] is None for i in breakdown) else sum(i['bytes'] for i in breakdown)
    return total, breakdown


def classify_ctc(ctc: float | None) -> str:
    if ctc is None:
        return "unknown"
    if ctc < _LOW_CTC_MAX:
        return "low estimated CTC"
    if ctc < _MODERATE_CTC_MAX:
        return "moderate estimated CTC"
    if ctc < _HIGH_CTC_MAX:
        return "high estimated CTC"
    return "very high estimated CTC"


def _without_comments(text: str) -> str:
    # Keep literals intact so their contents cannot become comments or signatures.
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/',
                  lambda m: ' ' if m[0].startswith(('//', '/*')) else m[0], text)


def _source_fingerprint(*texts: str) -> str:
    token_pattern = r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|\d+(?:\.\d+)?|>>|<<|\+\+|--|->|==|!=|<=|>=|&&|\|\||\S'
    tokens = [re.findall(token_pattern, _without_comments(t or '')) for t in texts]
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def ctc_improvement(candidate: dict, incumbent: dict, relative_epsilon: float = 0.0):
    """Return (accepted, reason) for estimated-CTC ranking, not measured QoR.

    Reject changed operation estimates for otherwise identical source/context.
    A different fingerprint is NOT proof of a semantically improved partition.
    """
    current, previous = candidate.get('ctc_bytes_per_op'), incumbent.get('ctc_bytes_per_op')
    if current is None or not math.isfinite(current) or current < 0:
        return False, 'unknown_ctc'
    if (candidate.get('source_fingerprint') and
            candidate['source_fingerprint'] == incumbent.get('source_fingerprint') and
            candidate.get('est_ops_W') != incumbent.get('est_ops_W')):
        return False, 'operation_estimate_only'
    if previous is None:
        return True, 'first_available_estimate'
    if current < previous * (1.0 - relative_epsilon):
        return True, 'lower_estimated_ctc'
    return False, 'no_estimated_improvement'


def compute_partition_metrics(kernel_code: str, top_name: str,
                              est_ops, source_code: str | None = None,
                              headers_text: str | None = None) -> dict:
    """Compute B, CTC, classification (and rho) for one proposed partition.

    ``source_code`` / ``headers_text`` supply the ``#define`` macros and
    ``typedef`` declarations needed to resolve array dimensions and element byte
    widths in the kernel signature (e.g. ``Data[NUM_TRAINING * DIGIT_WIDTH]`` with
    ``typedef unsigned long long DigitType``).
    """
    raw_context = (kernel_code or '', headers_text or '', source_code or '')
    kernel_code, headers_text, source_code_clean = map(_without_comments, raw_context)
    defines = _collect_defines(source_code_clean, headers_text, kernel_code)
    type_table = _collect_type_bytes(
        "\n".join(filter(None, [headers_text, source_code_clean, kernel_code])), defines)
    B, breakdown = boundary_bytes(kernel_code or "", top_name or "",
                                  defines, type_table)
    try:
        est = int(est_ops) if not isinstance(est_ops, bool) and re.fullmatch(r'[+]?[0-9]+', str(est_ops)) else None
        if est is not None and est <= 0:
            est = None
    except (TypeError, ValueError, OverflowError):
        est = None
    try:
        ctc = (B / est) if B is not None and est is not None else None
        if ctc is not None and (not math.isfinite(ctc) or (B > 0 and ctc == 0)):
            ctc = None
    except OverflowError:
        ctc = None
    metrics = {
        "hw_kernel_name": top_name,
        "boundary_bytes_B": B,
        "interface_breakdown": breakdown,
        "est_ops_W": est,
        "ctc_bytes_per_op": ctc,
        "classification": classify_ctc(ctc),
        "metric_definition": "estimated communication-to-computation; B_sig / estimated W_ops; bytes/op; lower preferred",
        "boundary_basis": "signature capacity per call, each argument counted once; not measured transfer traffic",
        "type_width_model": "LP64 primitive widths; ap/ac widths use ceil(bits/8); unknown types have no fallback",
        "operations_basis": "mapper_estimate_not_independently_verified",
        "classification_basis": "heuristic ratio bands, not hardware bottleneck measurements",
        "source_fingerprint": _source_fingerprint(*raw_context),
        "unknown_reasons": (["unresolved_interface"] if B is None else []) + (["invalid_or_missing_operations"] if est is None else []) + (["unrepresentable_ratio"] if ctc is None and B is not None and est is not None else []),
    }
    if source_code is not None and B is not None:
        metrics["offload_ratio_rho"] = round(
            _loc(kernel_code) / max(_loc(source_code), 1), 3)
    return metrics


def format_ctc_feedback(metrics: dict | None) -> str | None:
    """Render estimated communication-to-computation feedback for the Mapper."""
    if not metrics:
        return None
    B = metrics.get("boundary_bytes_B")
    W = metrics.get("est_ops_W")
    ctc = metrics.get("ctc_bytes_per_op")
    cls = metrics.get("classification")
    lines = []
    for it in metrics.get("interface_breakdown", []):
        tag = f" ({it['unknown_reason']})" if it.get("unknown_reason") else ""
        lines.append(
            f"    - {it.get('name') or '<arg>'}: {it.get('type')} "
            f"x {it.get('elements')} = {it.get('bytes')} B{tag}")
    breakdown = "\n".join(lines) if lines else "    (interface could not be parsed)"
    ctc_str = f"{ctc:.5g} bytes/op" if ctc is not None else "unknown (unresolved interface or invalid operation estimate)"
    return (
        "PREVIOUS PARTITION — ESTIMATED COMMUNICATION-TO-COMPUTATION (CTC):\n"
        f"  Interface capacity proxy B_sig = {B if B is not None else 'unknown'} bytes per call\n"
        f"  Mapper-estimated W_ops = {W if W is not None else 'unknown'} ops per call\n"
        f"  CTC = B / W_ops = {ctc_str}  ->  {cls}\n"
        "  Per-argument interface bytes:\n"
        f"{breakdown}\n"
        "Each argument is counted once: transfer direction, repeated calls and data residency are not modeled.\n"
        "This is not measured traffic, arithmetic intensity, latency, or a compute/memory bottleneck diagnosis.\n"
        "Changing est_ops alone for unchanged code is not an improvement and will not replace the incumbent.\n"
        "GOAL: LOWER this estimated CTC. Shrink the "
        "boundary volume B (fewer/narrower array arguments; keep intermediate "
        "arrays on-chip) and/or offload MORE compute per call (enclose whole hot "
        "loop nests). Never violate the drop-in interface rule to achieve this.\n"
    )

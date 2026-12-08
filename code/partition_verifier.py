"""Native application partition checks; instrumentation never enters HLS inputs."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re


def _definition_body(source, name):
    # Preserve offsets while hiding comments and literals. Reject unsupported or
    # ambiguous top definitions rather than instrumenting a call/prototype.
    masked = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/',
                    lambda m: ''.join('\n' if c == '\n' else ' ' for c in m[0]), source)
    definitions = list(re.finditer(r'\b' + re.escape(name) + r'\s*\([^;{}]*\)\s*\{', masked))
    if len(definitions) != 1:
        raise ValueError('HW top must have exactly one supported, non-overloaded definition: ' + name)
    start = definitions[0].end() - 1
    depth = 1
    for end in range(start + 1, len(masked)):
        depth += (masked[end] == '{') - (masked[end] == '}')
        if depth == 0:
            return start, end
    raise ValueError('Unbalanced HW top body')


def prepare_application_candidate(desc, kernel_file, top, host, base):
    if not re.fullmatch(r'[A-Za-z_]\w*', top or ''):
        raise ValueError('Invalid HW top identifier')
    base = Path(base).resolve()
    base.mkdir(parents=True, exist_ok=True)
    source = Path(kernel_file).read_text()
    start, end = _definition_body(source, top)
    marker = base / 'hw_calls.txt'
    marker.unlink(missing_ok=True)
    # Count calls in memory and write once at exit (a file write per call made
    # fine-grained HW tops with millions of calls exceed the run timeout).
    instrument = ('\n{ struct sharpe_dump { static long &count() { static long c = 0; return c; }'
                  ' static void run() { FILE *f = fopen(' + json.dumps(str(marker)) + ', "w");'
                  ' if (!f) abort(); fprintf(f, "calls %ld\\n", count()); fclose(f); } };'
                  ' static int sharpe_once = atexit(sharpe_dump::run); (void)sharpe_once; sharpe_dump::count()++; }\n')
    checked = base / ('checked_kernel' + Path(kernel_file).suffix)
    checked.write_text('#include <stdio.h>\n#include <stdlib.h>\n' + source[:start+1] + instrument + source[start+1:])
    includes = list(dict.fromkeys([str(Path(kernel_file).resolve().parent), str(Path(host).resolve().parent), *desc.include_dirs]))
    # No original computational sources are automatically linked on this path.
    candidate = replace(desc, candidate_sources=[*desc.candidate_sources, str(Path(host).resolve())], include_dirs=includes)
    (base / 'partition_contract.json').write_text(json.dumps({
        'mode': 'application', 'actual_top': top,
        'kernel_sha256': hashlib.sha256(Path(kernel_file).read_bytes()).hexdigest(),
        'generated_host_sha256': hashlib.sha256(Path(host).read_bytes()).hexdigest(),
        'candidate_sources': candidate.candidate_sources, 'original_top_renamed': False,
    }, indent=2))
    return candidate, str(checked)


def check_application_execution(candidate, kernel_file, top, host, base, golden):
    from verifier import _compile_and_run, compare_artifacts
    base = Path(base).resolve()
    checked = base / ('checked_kernel' + Path(kernel_file).suffix)
    traced, log, _ = _compile_and_run(candidate, str(checked), str(base/'trace'), label='candidate')
    if not traced:
        return 'HW execution instrumentation could not build/run: ' + log
    marker = base / 'hw_calls.txt'
    text = marker.read_text() if marker.exists() else ""
    m = re.match(r"calls (\d+)", text)
    calls = int(m.group(1)) if m else len(text.splitlines())
    if not calls:
        return 'Generated SW never executed the selected HW top.'
    # Removing the top body must affect outputs. This catches CPU bypasses,
    # decorative HW calls, and empty/irrelevant offloads on the tested inputs.
    source = Path(kernel_file).read_text()
    start, end = _definition_body(source, top)
    knockout = base / ('knockout_kernel' + Path(kernel_file).suffix)
    # For a non-void return, value-initialize it in C++, or return 0 in C.
    prefix = source[max(0, source.rfind('}', 0, start)+1):start]
    return_value = '' if re.search(r'\bvoid\s+' + re.escape(top) + r'\s*\(', prefix) else ('return {};' if candidate.language != 'c' else 'return 0;')
    knockout.write_text(source[:start+1] + return_value + source[end:])
    ok, log, artifact = _compile_and_run(candidate, str(knockout), str(base/'knockout'), label='candidate')
    if not ok:
        # A compile error is not evidence that outputs depend on the HW result.
        return 'HW knockout could not build/run; influence check inconclusive: ' + log
    same, _, _ = compare_artifacts(candidate, golden, artifact)
    (base/'hw_execution.json').write_text(json.dumps({'calls': calls, 'knockout_changes_outputs': not same}, indent=2))
    if same:
        return 'Removing the HW top body leaves golden outputs unchanged: bypass, empty offload, or insufficient test coverage.'
    return ''

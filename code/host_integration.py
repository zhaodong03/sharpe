"""Preserve the real application host when partition input is kernel-only."""
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
from verifier import VerifyDescriptor, _compile_and_run, compare_artifacts


def retain_and_verify_host(descriptor, kernel, output_dir, work_dir):
    desc = VerifyDescriptor.load(descriptor)
    output = Path(output_dir).resolve()
    host = output / 'sw_host.cpp'
    mains = [Path(s) for s in desc.sources if re.search(r'\bmain\s*\(', Path(s).read_text())]
    if len(mains) != 1:
        raise ValueError('Expected exactly one reference application main')
    original = mains[0]
    # Kernel-only input has no application main for the Mapper to preserve.
    # Keep its proposed host separately and retain the real host deterministically.
    if host.exists() and not (output / 'sw_host.mapper.cpp').exists():
        shutil.copy2(host, output / 'sw_host.mapper.cpp')
    host_dir = output / 'host'
    host_dir.mkdir(exist_ok=True)
    for header in original.parent.glob('*.h'):
        shutil.copy2(header, host_dir / header.name)
    text = original.read_text()
    def include(match):
        target = (original.parent / match.group(1)).resolve()
        if target.exists():
            shutil.copy2(target, host_dir / target.name)
            return '#include "' + target.name + '"'
        return match.group(0)
    text = re.sub(r'#\s*include\s*"([^"\n]*\.\./[^"\n]+)"', include, text)
    (host_dir / 'sw_host.cpp').write_text(text)
    host.write_text('#include "host/sw_host.cpp"\n')
    sources = [str(host) if Path(s) == original else s for s in (getattr(desc, 'candidate_sources', None) if getattr(desc, 'candidate_sources', None) is not None else desc.sources)]
    candidate = replace(desc, sources=sources, candidate_sources=sources,
                        include_dirs=[str(output), *desc.include_dirs])
    work = Path(work_dir).resolve()
    gok, glog, gold = _compile_and_run(desc, desc.original_kernel, str(work/'golden'), label='golden')
    cok, clog, cand = _compile_and_run(candidate, str(Path(kernel).resolve()), str(work/'candidate'), label='candidate')
    diff = ''
    if gok and cok:
        ok, detail, _ = compare_artifacts(desc, gold, cand)
        diff = '' if ok else detail
    report = {'status': 'pass' if gok and cok and not diff else 'failed',
              'host_policy': 'Original application host retained for kernel-only partition input; Mapper host archived separately.',
              'original_host': str(original), 'kernel': str(kernel),
              'golden_log': glog, 'candidate_log': clog, 'diff': diff,
              'golden_artifact': gold, 'candidate_artifact': cand,
              'candidate_sources': sources, 'include_dirs': candidate.include_dirs}
    (work/'integration.json').write_text(json.dumps(report, indent=2))
    (output/'host_integration.json').write_text(json.dumps(report, indent=2))
    if report['status'] != 'pass':
        raise RuntimeError('Application host integration failed: ' + glog + clog + diff)
    return report

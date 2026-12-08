"""Summarize recorded API usage; missing usage remains explicitly unknown."""
import argparse
import json
from pathlib import Path

FIELDS=['input_tokens','output_tokens','total_tokens','cached_input_tokens','cache_write_tokens','reasoning_tokens']


def summarize(files):
    rows=[]
    for path in files:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    groups={}
    for row in rows:
        key=row['requested_model']
        group=groups.setdefault(key,{'attempts':0,'successful_attempts':0,'attempts_without_usage':0,
                                    'api_attempt_seconds':0.0,'known_tokens':{f:0 for f in FIELDS},
                                    'missing_field_attempts':{f:0 for f in FIELDS}})
        group['attempts']+=1
        group['successful_attempts']+=row['status']=='success'
        group['attempts_without_usage']+=not row.get('usage_available',False)
        group['api_attempt_seconds']+=row['seconds']
        for field in FIELDS:
            value=row.get(field)
            if isinstance(value,int):group['known_tokens'][field]+=value
            else:group['missing_field_attempts'][field]+=1
    return {'recorded_attempts':len(rows),'logical_calls':len({r['call_id'] for r in rows}),
            'models':groups,'files':[str(p) for p in files],
            'coverage':'Only recorded attempts. Missing usage/fields are unknown, not zero. '
                       'Reasoning tokens are included in output; cached tokens are included in input. '
                       'Attempt seconds exclude retry backoff and are not total wall time.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    files=[args.path] if args.path.is_file() else sorted(args.path.rglob('api_usage.jsonl'))
    report=summarize(files)
    destination=args.output or (args.path.parent if args.path.is_file() else args.path)/'usage_summary.json'
    destination.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

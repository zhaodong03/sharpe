"""Process-shared trial admission limits; unset limits preserve normal behavior."""
import fcntl
import json
import os
from pathlib import Path


def reserve(kind):
    cap = int(os.getenv('SHARPE_TRIAL_' + kind.upper() + '_CAP', '0'))
    if not cap:
        return True
    root = Path(os.getenv('SHARPE_TRIAL_BUDGET_DIR') or os.environ['WORK_DIR'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'trial_budget.json').open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        state = json.loads(f.read() or '{}')
        if state.get(kind, 0) >= cap:
            return False
        state[kind] = state.get(kind, 0) + 1
        f.seek(0)
        f.truncate()
        json.dump(state, f)
        f.flush()
    return True

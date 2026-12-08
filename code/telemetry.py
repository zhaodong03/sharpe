"""Stage timings independent of API request timings."""
from datetime import datetime, timezone
from functools import wraps
import fcntl
import json
import os
from pathlib import Path
import time


def record_stage(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            started = time.monotonic()
            event = {'stage':name,'started_utc':datetime.now(timezone.utc).isoformat(),
                     'run_id':os.getenv('SHARPE_RUN_ID'),'status':'returned'}
            try:
                return function(*args, **kwargs)
            except BaseException as exc:
                event.update(status='raised',error_type=type(exc).__name__)
                raise
            finally:
                event['seconds']=time.monotonic()-started
                path=Path(os.getenv('WORK_DIR') or '.sharpe_work')/'stage_timing.jsonl'
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('a') as stream:
                    fcntl.flock(stream,fcntl.LOCK_EX)
                    stream.write(json.dumps(event)+'\n')
                    stream.flush()
                    fcntl.flock(stream,fcntl.LOCK_UN)
        return wrapped
    return decorate

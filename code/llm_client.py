"""Shared request schemas, bounded retries, and secret-free API telemetry."""
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Any
import uuid
import openai
from experiment_budget import reserve

MODEL_PRESETS = {
    'gpt-4o': {'endpoint': 'chat_completions'},
    'gpt-6-luna': {'endpoint': 'responses'},
    'gpt-6-astra': {'endpoint': 'responses'},
}


def configured_model(role=None):
    return (os.getenv('SHARPE_' + role.upper() + '_MODEL') if role else None) or os.getenv('SHARPE_MODEL', 'gpt-4o')


def usage_path():
    return Path(os.getenv('SHARPE_USAGE_FILE') or str(Path(os.getenv('WORK_DIR') or '.sharpe_work')/'api_usage.jsonl'))


def append_event(event):
    path = usage_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # fcntl serializes writers across Mapper and DSE processes on this platform.
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(event, allow_nan=False) + '\n')
        stream.flush()
        fcntl.flock(stream, fcntl.LOCK_UN)


def usage_fields(raw):
    usage = getattr(raw, 'usage', None)
    data = usage.model_dump() if usage is not None else None
    if data is None:
        return {'usage': None, 'usage_available': False}
    details = data.get('input_tokens_details') or data.get('prompt_tokens_details') or {}
    output_details = data.get('output_tokens_details') or data.get('completion_tokens_details') or {}
    return {'usage': data, 'usage_available': True,
            'input_tokens': data.get('input_tokens', data.get('prompt_tokens')),
            'output_tokens': data.get('output_tokens', data.get('completion_tokens')),
            'total_tokens': data.get('total_tokens'),
            'cached_input_tokens': details.get('cached_tokens'),
            'cache_write_tokens': details.get('cache_write_tokens'),
            'reasoning_tokens': output_details.get('reasoning_tokens')}


@dataclass
class Completion:
    text: str
    raw: Any
    endpoint: str


def complete(client, model, messages, *, temperature=0.2, max_output_tokens=None, agent_name='unspecified'):
    if max_output_tokens is None:
        max_output_tokens = int(os.getenv('SHARPE_MAX_OUTPUT_TOKENS', '10000'))
    reasoning_model = model.startswith('gpt-6')
    endpoint = 'responses' if reasoning_model else 'chat_completions'
    effort = os.getenv('SHARPE_REASONING_EFFORT', 'low') if reasoning_model else None
    if reasoning_model and (effort not in ('none','low','medium','high','xhigh','max') or
                            model == 'gpt-6-astra' and effort == 'none'):
        raise ValueError('Unsupported SHARPE_REASONING_EFFORT for requested model')
    attempts = int(os.getenv('SHARPE_API_MAX_ATTEMPTS', '3'))
    timeout = float(os.getenv('SHARPE_API_TIMEOUT_SEC', '180'))
    if attempts < 1 or timeout <= 0:
        raise ValueError('API attempts and timeout must be positive')
    client = client.with_options(max_retries=0, timeout=timeout)
    call_id = str(uuid.uuid4())
    for attempt in range(1, attempts+1):
        if not reserve('api'):
            raise RuntimeError('Trial API attempt budget exhausted')
        started = time.monotonic()
        raw = None
        event = {'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'call_id':call_id,
                 'run_id':os.getenv('SHARPE_RUN_ID'), 'benchmark':os.getenv('SHARPE_BENCHMARK'),
                 'agent':agent_name, 'requested_model':model, 'endpoint':endpoint,
                 'reasoning_effort':effort, 'attempt':attempt, 'max_attempts':attempts,
                 'timeout_seconds':timeout, 'max_output_tokens':max_output_tokens}
        try:
            if reasoning_model:
                raw = client.responses.create(model=model,input=messages,
                    reasoning={'effort':effort},max_output_tokens=max_output_tokens)
                text = raw.output_text
                valid = raw.status == 'completed'
                event['response_status'] = raw.status
            else:
                raw = client.chat.completions.create(model=model,messages=messages,
                    temperature=temperature,max_tokens=max_output_tokens)
                text = raw.choices[0].message.content
                valid = raw.choices[0].finish_reason == 'stop'
                event['finish_reason'] = raw.choices[0].finish_reason
            event.update(usage_fields(raw), returned_model=getattr(raw,'model',None),
                         response_id=getattr(raw,'id',None),request_id=getattr(raw,'_request_id',None))
            if not valid or not text:
                event['status']='invalid_output'
                raise RuntimeError('Model request did not complete with nonempty text')
            event['status']='success'
            return Completion(text,raw,endpoint)
        except openai.OpenAIError as exc:
            code = getattr(exc,'status_code',None)
            retryable = isinstance(exc,(openai.APIConnectionError,openai.RateLimitError)) or code is not None and code >= 500
            event.update(status='api_error',error_type=type(exc).__name__,status_code=code,
                         request_id=getattr(exc,'request_id',None),usage=None,usage_available=False,
                         retrying=bool(retryable and attempt<attempts))
            if not event['retrying']:
                raise
        except Exception as exc:
            event.setdefault('status','error')
            event['error_type']=type(exc).__name__
            event.setdefault('usage',None)
            event.setdefault('usage_available',False)
            raise
        finally:
            event['seconds']=time.monotonic()-started
            append_event(event)
        time.sleep(min(2**(attempt-1),8))

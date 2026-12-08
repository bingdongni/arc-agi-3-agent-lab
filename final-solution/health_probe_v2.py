"""Diagnostic-only HTTP readiness evidence; never part of the production source.

Every actual model call still requires a fresh HTTP 200. Failed measurements are
recorded and retried within a fixed bound, rather than mislabeled as calls made
before initial readiness. This cannot change an earlier diagnostic result.
"""
import math


INSTRUMENT = '''from inference.agent.tool_agent import ToolAgent as _ProbeAgent
from urllib.request import urlopen as _probe_health_urlopen
from urllib.error import HTTPError as _ProbeHTTPError
_original_completion = _ProbeAgent._chat_completion
_PROBE_HEALTH_POLICY = 'fresh_http_200_before_every_call_bounded_retries_v2'
_PROBE_HEALTH_ATTEMPTS = []
_PROBE_HEALTH_BLOCKED = []
_PROBE_HEALTH_CALL_INDEX = 0
_PROBE_HEALTH_TIMEOUT = 5.0
_PROBE_HEALTH_MAX_ATTEMPTS = 3

def _probe_completion(self, messages, **kwargs):
    global _PROBE_HEALTH_CALL_INDEX
    with _PROBE_LOCK:
        _PROBE_HEALTH_CALL_INDEX += 1
        call_index = _PROBE_HEALTH_CALL_INDEX
    confirmed = False
    for attempt in range(1, _PROBE_HEALTH_MAX_ATTEMPTS + 1):
        remaining = _PROBE_START + 2400 - time.time()
        if remaining <= 0:
            break
        started = time.monotonic()
        status = None
        error_type = None
        try:
            with _probe_health_urlopen(
                    f'http://127.0.0.1:{SERVED_MODEL_PORT}/health',
                    timeout=min(_PROBE_HEALTH_TIMEOUT, remaining)) as response:
                status = response.status
        except _ProbeHTTPError as exc:
            status = exc.code
            error_type = type(exc).__name__
        except OSError as exc:
            error_type = type(exc).__name__
        row = {'call_index': call_index, 'attempt': attempt,
               't': time.time() - _PROBE_START,
               'latency_seconds': time.monotonic() - started,
               'status': status, 'error_type': error_type}
        with _PROBE_LOCK:
            _PROBE_HEALTH_ATTEMPTS.append(row)
        _probe_event('model_health_probe', **row)
        if status == 200:
            confirmed = True
            break
        remaining = _PROBE_START + 2400 - time.time()
        if attempt < _PROBE_HEALTH_MAX_ATTEMPTS and remaining > 0:
            time.sleep(min(0.25, remaining))
    if not confirmed:
        with _PROBE_LOCK:
            _PROBE_HEALTH_BLOCKED.append(call_index)
        _probe_event('model_request_blocked', call_index=call_index)
        raise RuntimeError('Diagnostic could not confirm HTTP 200 before model call')
    with _PROBE_LOCK:
        _PROBE_MODEL_CALLS.append({'t': time.time() - _PROBE_START,
                                  'ready': True, 'call_index': call_index})
    _probe_event('model_request', ready=True, call_index=call_index)
    return _original_completion(self, messages, **kwargs)

_ProbeAgent._chat_completion = _probe_completion
_probe_event('benchmark_admitted')
'''


RESULT_EXTENSION = '''    _passed = _passed and not _PROBE_HEALTH_BLOCKED
    _result.update(state='PASS' if _passed else 'FAIL', health_gate={
        'schema_version': 2, 'policy': _PROBE_HEALTH_POLICY,
        'timeout_seconds': _PROBE_HEALTH_TIMEOUT,
        'max_attempts': _PROBE_HEALTH_MAX_ATTEMPTS,
        'attempts': _PROBE_HEALTH_ATTEMPTS,
        'blocked_calls': _PROBE_HEALTH_BLOCKED,
        'confirmed_calls': _PROBE_MODEL_CALLS})
'''


def validate_health_gate(summary):
    """Require raw, consistent HTTP-200 evidence for every actual model call."""
    gate = summary.get('health_gate')
    if not isinstance(gate, dict):
        raise RuntimeError('Missing detailed diagnostic health evidence')
    if (gate.get('schema_version') != 2 or
            gate.get('policy') != 'fresh_http_200_before_every_call_bounded_retries_v2' or
            gate.get('timeout_seconds') != 5.0 or gate.get('max_attempts') != 3 or
            gate.get('blocked_calls') != []):
        raise RuntimeError('Wrong health policy or blocked model calls')
    calls, attempts = gate.get('confirmed_calls'), gate.get('attempts')
    count = summary.get('model_requests')
    if (type(count) is not int or count < 1 or not isinstance(calls, list) or
            len(calls) != count or not isinstance(attempts, list)):
        raise RuntimeError('Missing model-call/health counts')

    def finite_number(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    expected = set(range(1, count + 1))
    by_call = {}
    for call in calls:
        if (not isinstance(call, dict) or type(call.get('call_index')) is not int or
                call['call_index'] not in expected or call['call_index'] in by_call or
                call.get('ready') is not True or not finite_number(call.get('t'))):
            raise RuntimeError('Invalid, duplicate or unready model call')
        by_call[call['call_index']] = call
    if set(by_call) != expected:
        raise RuntimeError('Missing model-call health identity')
    grouped = {i: [] for i in expected}
    for row in attempts:
        if (not isinstance(row, dict) or type(row.get('call_index')) is not int or
                row['call_index'] not in expected or type(row.get('attempt')) is not int or
                not 1 <= row['attempt'] <= 3 or not finite_number(row.get('t')) or
                not finite_number(row.get('latency_seconds')) or
                (row.get('status') is not None and type(row['status']) is not int) or
                (row.get('error_type') is not None and not isinstance(row['error_type'], str))):
            raise RuntimeError('Invalid raw health-attempt evidence')
        grouped[row['call_index']].append(row)
    for index, rows in grouped.items():
        rows.sort(key=lambda row: row['attempt'])
        if (not rows or [row['attempt'] for row in rows] != list(range(1, len(rows) + 1)) or
                rows[-1]['status'] != 200 or rows[-1]['error_type'] is not None or
                any(row['status'] == 200 for row in rows[:-1]) or
                rows[-1]['t'] > by_call[index]['t'] or
                any(a['t'] > b['t'] for a, b in zip(rows, rows[1:]))):
            raise RuntimeError('Model call lacks a fresh preceding HTTP 200')
    events = [e for e in summary.get('events', []) if e.get('kind') == 'model_request']
    if (len(events) != count or {e.get('call_index') for e in events} != expected or
            any(e.get('ready') is not True for e in events)):
        raise RuntimeError('Model events disagree with confirmed health calls')
    return {'actual_model_calls': count, 'http_attempts': len(attempts),
            'failed_attempts': sum(row['status'] != 200 for row in attempts),
            'blocked_calls': 0, 'all_calls_preceded_by_http_200': True}

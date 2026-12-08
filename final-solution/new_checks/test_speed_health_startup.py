import ast
import copy
import json
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

import build
import health_probe_v2 as health
import speed_health_startup as final


def instrument():
    calls, events = [], []
    module = types.ModuleType('inference.agent.tool_agent')

    class Agent:
        def _chat_completion(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return {'actual_model_call': True}

    module.ToolAgent = Agent
    clock = types.SimpleNamespace(time=time.time, monotonic=time.monotonic, sleep=lambda _: None)
    scope = {'_PROBE_LOCK': threading.Lock(), '_PROBE_START': time.time(),
             '_PROBE_MODEL_CALLS': [], 'SERVED_MODEL_PORT': 8001, 'time': clock,
             '_probe_event': lambda kind, **data: events.append({'kind': kind, **data})}
    with patch.dict(sys.modules, {'inference.agent.tool_agent': module}):
        exec(health.INSTRUMENT, scope)
    return Agent(), scope, calls, events


class Response:
    status = 200
    def __enter__(self): return self
    def __exit__(self, *args): return None


def test_actual_call_requires_a_real_successful_probe():
    agent, scope, calls, events = instrument()
    scope['_probe_health_urlopen'] = Mock(return_value=Response())
    assert agent._chat_completion(['prompt'], value=1) == {'actual_model_call': True}
    assert calls == [(['prompt'], {'value': 1})]
    assert scope['_PROBE_MODEL_CALLS'][0]['ready'] is True
    assert scope['_PROBE_HEALTH_ATTEMPTS'][0]['status'] == 200
    assert len([e for e in events if e['kind'] == 'model_request']) == 1


@pytest.mark.parametrize('failure', [TimeoutError('busy'), HTTPError('http://localhost/health', 503, 'busy', {}, None)])
def test_transient_measurement_failure_is_recorded_then_http200_is_required(failure):
    agent, scope, calls, _ = instrument()
    scope['_probe_health_urlopen'] = Mock(side_effect=[failure, Response()])
    agent._chat_completion(['prompt'])
    assert len(calls) == 1
    attempts = scope['_PROBE_HEALTH_ATTEMPTS']
    assert len(attempts) == 2
    assert attempts[0]['error_type'] == type(failure).__name__
    assert attempts[-1]['status'] == 200
    assert not scope['_PROBE_HEALTH_BLOCKED']


def test_unconfirmed_health_fails_closed_and_does_not_call_model():
    agent, scope, calls, events = instrument()
    scope['_probe_health_urlopen'] = Mock(side_effect=TimeoutError('unavailable'))
    with pytest.raises(RuntimeError, match='could not confirm'):
        agent._chat_completion(['prompt'])
    assert calls == [] and scope['_PROBE_MODEL_CALLS'] == []
    assert len(scope['_PROBE_HEALTH_ATTEMPTS']) == 3
    assert scope['_PROBE_HEALTH_BLOCKED'] == [1]
    assert not [e for e in events if e['kind'] == 'model_request']


def test_concurrent_calls_have_distinct_health_evidence():
    agent, scope, calls, _ = instrument()
    scope['_probe_health_urlopen'] = Mock(return_value=Response())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: agent._chat_completion([i]), range(20)))
    assert len(calls) == 20
    assert {r['call_index'] for r in scope['_PROBE_MODEL_CALLS']} == set(range(1, 21))
    assert {r['call_index'] for r in scope['_PROBE_HEALTH_ATTEMPTS']} == set(range(1, 21))


def test_local_delayed_http200_reproduces_short_timeout_false_without_server_failure():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(0.2)
            try:
                self.send_response(200)
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self, *args): pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        source = (build.ROOT / 'release/runtime.py').read_text(encoding='utf-8')
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'server_healthy')
        scope = {'urlopen': urlopen}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<original-health>', 'exec'), scope)
        url = f'http://127.0.0.1:{server.server_port}/health'
        assert scope['server_healthy'](url, timeout_s=0.05) is False
        agent, measured, calls, _ = instrument()
        measured['SERVED_MODEL_PORT'] = server.server_port
        agent._chat_completion(['prompt'])
        assert len(calls) == 1
        assert measured['_PROBE_HEALTH_ATTEMPTS'][0]['status'] == 200
        assert measured['_PROBE_HEALTH_ATTEMPTS'][0]['latency_seconds'] >= 0.15
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def summary_fixture():
    calls = [{'call_index': i, 't': 10.0 + i, 'ready': True} for i in [1, 2]]
    attempts = [{'call_index': i, 'attempt': 1, 't': 9.5 + i,
                 'latency_seconds': 0.1, 'status': 200, 'error_type': None} for i in [1, 2]]
    return {'model_requests': 2, 'events': [{'kind': 'model_request', **c} for c in calls],
            'health_gate': {'schema_version': 2,
                'policy': 'fresh_http_200_before_every_call_bounded_retries_v2',
                'timeout_seconds': 5.0, 'max_attempts': 3, 'blocked_calls': [],
                'confirmed_calls': calls, 'attempts': attempts}}


def test_validate_complete_per_call_health_evidence():
    assert health.validate_health_gate(summary_fixture())['all_calls_preceded_by_http_200']


@pytest.mark.parametrize('mutation', [
    lambda s: s.pop('health_gate'),
    lambda s: s['health_gate'].update(blocked_calls=[1]),
    lambda s: s['health_gate']['attempts'].pop(),
    lambda s: s['health_gate']['attempts'][0].update(status=503),
    lambda s: s['health_gate']['attempts'][0].update(t=100),
    lambda s: s['health_gate']['confirmed_calls'][0].update(ready=False),
    lambda s: s['health_gate']['attempts'][0].update(latency_seconds=float('nan')),
    lambda s: s['health_gate']['attempts'].append(copy.deepcopy(s['health_gate']['attempts'][0])),
    lambda s: s['events'][0].update(call_index=2),
])
def test_incomplete_corrupt_or_unready_health_evidence_is_rejected(mutation):
    summary = summary_fixture()
    mutation(summary)
    with pytest.raises(RuntimeError): health.validate_health_gate(summary)


def test_prior_real_fail_cannot_be_promoted_by_new_validator():
    path = build.ROOT / 'reports/speed-startup-output/cold-start-summary.json'
    previous = final.read_json(path)
    sealed = final.read_json(build.ROOT / 'experiments/speed-cold-start/diagnostic-build.json')
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match='not a matching PASS'):
        final.validate_summary(previous, sealed)
    assert path.read_bytes() == before


def test_new_probe_preserves_production_and_original_diagnostic(tmp_path):
    dist = build.ROOT / 'candidates/speed-20261102'
    original = build.ROOT / 'experiments/speed-cold-start/arc3-speed-startup.ipynb'
    old_hash = final.digest(original)
    candidate_hash = final.digest(dist / build.NOTEBOOK_NAME)
    folder = tmp_path / 'independent'
    sealed = final.prepare(dist, folder)
    final.verify_packet(folder, dist)
    assert final.digest(original) == old_hash
    assert final.digest(dist / build.NOTEBOOK_NAME) == candidate_hash
    assert sealed['kind'] == 'candidate_bound_speed_health_startup_not_formal_score_v2'
    assert sealed['server_timeout_seconds'] == 5400
    assert sealed['parquet_sink_tested'] is False
    probe = final.read_json(folder / final.NOTEBOOK_NAME)
    before = final.code_cells(final.read_json(dist / build.NOTEBOOK_NAME))
    after = final.code_cells(probe)
    for key in before.keys() - {'arc3-original-20'}:
        assert after[key] == before[key]
    assert health.INSTRUMENT in after['speed-startup-run']
    for source in after.values(): compile(source, '<new-probe>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    with pytest.raises(FileExistsError): final.prepare(dist, folder)


def test_existing_push_claim_stops_before_remote_action(tmp_path):
    folder = tmp_path / 'probe'; folder.mkdir()
    (folder / 'push-receipt.json').write_text('{}')
    api = Mock()
    with pytest.raises(RuntimeError, match='never retry'):
        final.launch(api, folder, tmp_path / 'dist', tmp_path / 'summary')
    api.kernels_push.assert_not_called()


def test_changed_new_probe_is_rejected(tmp_path):
    dist = build.ROOT / 'candidates/speed-20261102'; folder = tmp_path / 'probe'
    final.prepare(dist, folder)
    path = folder / final.NOTEBOOK_NAME
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(RuntimeError, match='Sealed diagnostic changed'):
        final.verify_packet(folder, dist)

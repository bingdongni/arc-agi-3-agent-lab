"""Cold-start regression: readiness must precede inference, not just be watched."""
import copy
import hashlib
import io
import json
import pickle
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from inference.framework.model_startup import ModelStartupGate
from inference.framework.solver import HarnessSolver


def test_startup_owner_keeps_alive_until_ready_and_stops_resets():
    started = time.monotonic()
    resets = []
    gate = ModelStartupGate('http://localhost/health', timeout_s=2,
                            poll_s=.01, reset_s=.02,
                            probe=lambda: time.monotonic() - started > .08)
    assert gate.wait(should_stop=lambda: False, stop_event=threading.Event(),
                     reset=lambda: resets.append(time.monotonic()))
    assert len(resets) >= 2
    count = len(resets)
    assert gate.wait(should_stop=lambda: False, stop_event=threading.Event(),
                     reset=lambda: resets.append(time.monotonic()))
    assert len(resets) == count


def test_shared_gate_probes_once_for_many_waiters_after_ready():
    probes = []
    gate = ModelStartupGate('http://localhost/health', probe=lambda: probes.append(1) or True)
    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(lambda _: gate.wait(should_stop=lambda: False,
                            stop_event=threading.Event()), range(110)))
    assert all(results) and probes == [1]


def test_startup_timeout_is_bounded():
    gate = ModelStartupGate('http://localhost/health', timeout_s=.03,
                            poll_s=.01, probe=lambda: False)
    with pytest.raises(TimeoutError, match='Model startup health'):
        gate.wait(should_stop=lambda: False, stop_event=threading.Event())


def test_cancelled_startup_issues_no_reset_or_inference():
    gate = ModelStartupGate('http://localhost/health', probe=lambda: pytest.fail('cancelled probe'))
    assert not gate.wait(should_stop=lambda: True, stop_event=threading.Event(),
                         reset=lambda: pytest.fail('cancelled RESET'))


@pytest.mark.parametrize('options', [{'poll_s': 0}, {'reset_s': float('nan')},
                                    {'timeout_s': float('inf')}])
def test_invalid_startup_configuration_fails(options):
    with pytest.raises(ValueError):
        ModelStartupGate('http://localhost/health', **options)


def test_solver_gate_is_not_copied_or_pickled(monkeypatch):
    monkeypatch.setenv('ARC3_ANALYZER_HEALTH_URL', 'http://localhost/health')
    solver = HarnessSolver(concurrency=1)
    solver.setup()
    try:
        assert solver._model_startup_gate is not None
        cloned = copy.deepcopy(solver)
        restored = pickle.loads(pickle.dumps(solver))
        assert cloned._model_startup_gate is None
        assert restored._model_startup_gate is None
        # TAAF deliberately preserves the already-setup lifecycle bit. A fresh
        # pre-setup snapshot is the input used by the Kaggle launcher.
        restored = pickle.loads(pickle.dumps(HarnessSolver(concurrency=1)))
        restored.setup()
        try:
            assert restored._model_startup_gate is not None
        finally:
            restored.teardown()
    finally:
        solver.teardown()


def test_original_kaggle_pickle_runs_with_new_startup_fields(tmp_path, monkeypatch):
    import test_scoring_path as transport
    from inference.agent.tool_agent import ToolAgent, _ChatCompletionResult

    class PortableUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'pathlib' and name == 'PosixPath' and pathlib.os.name == 'nt':
                return pathlib.WindowsPath
            return super().find_class(module, name)

    root = pathlib.Path(__file__).resolve().parents[1]
    payload = (root / 'frozen/benchmark_initial.pkl').read_bytes()
    assert hashlib.sha256(payload).hexdigest() == '7f619ac0831bfc4d138365681fc46de2f7107b54e2d62bbb3194b65d9aec1d67'
    bm = PortableUnpickler(io.BytesIO(payload)).load()
    assert '_model_startup_gate' in bm.solver.__dict__
    assert bm.solver._model_startup_gate is None
    bm.solver.concurrency = 120
    bm.solver.max_runtime_s_per_game = 532 * 60
    bm.solver.analyzer_timeout = 900
    monkeypatch.delenv('ARC3_ANALYZER_HEALTH_URL', raising=False)
    monkeypatch.setenv('ARC3_MAX_ACTIVE_STREAMS', '2')
    monkeypatch.setenv('ARC3_SANDBOX_TEMP_DIR', str(tmp_path))

    def completion(self, messages, **kwargs):
        return _ChatCompletionResult(message={
            'role': 'assistant', 'content': 'Test UP.', 'tool_calls': [{
                'id': 'original_pickle_action', 'type': 'function', 'function': {
                    'name': 'python', 'arguments': json.dumps({'code': "action(['UP'])"})}}],
        }, finish_reason='tool_calls', usage={'completion_tokens': 1, 'prompt_tokens': 1})

    monkeypatch.setattr(ToolAgent, '_chat_completion', completion)
    bm.solver.analyzer_factory = lambda game, index: ToolAgent(
        model='fixture', provider='vllm', base_url='http://127.0.0.1:1/v1', timeout=1)
    actual, _ = transport.exercise_generated_scoring(tmp_path, monkeypatch, bm.solver)
    assert len(actual.game_runs) == 2
    assert all(run.state == 'won' for run in actual.game_runs)


@pytest.mark.parametrize('gated', [False, True])
def test_delayed_http_model_against_generated_scoring_cells(tmp_path, monkeypatch, gated):
    """The old path gives up before readiness; the gate waits and then wins.

    The real solver/agent/sandbox and competition REST are used. Only model
    responses, the two-action-free toy game and the external parquet sink are
    fixtures. Delays are scaled; this does not identify a real submission cause.
    """
    import test_scoring_path as transport
    import inference.framework.solver as solver_module
    from inference.agent.tool_agent import ToolAgent, _ChatCompletionResult

    observations = {'ready_at': None, 'early_requests': 0, 'requests': 0, 'probes': 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            observations['probes'] += 1
            if observations['ready_at'] is None:
                observations['ready_at'] = time.monotonic() + .18
            ready = time.monotonic() >= observations['ready_at']
            self.send_response(200 if ready else 503)
            self.end_headers()
            self.wfile.write(b'ready' if ready else b'loading')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    if gated:
        monkeypatch.setenv('ARC3_ANALYZER_HEALTH_URL', f'http://127.0.0.1:{server.server_port}/health')
    else:
        monkeypatch.delenv('ARC3_ANALYZER_HEALTH_URL', raising=False)
    monkeypatch.setenv('ARC3_MODEL_STARTUP_POLL_SECONDS', '.02')
    monkeypatch.setenv('ARC3_MODEL_STARTUP_TIMEOUT_SECONDS', '3')
    monkeypatch.setenv('ARC3_STARTUP_RESET_SECONDS', '.06')
    monkeypatch.setenv('ARC3_MAX_ACTIVE_STREAMS', '2')
    monkeypatch.setenv('ARC3_EVIDENCE_MEMORY', '1')
    monkeypatch.setenv('ARC3_EPISODE_NOTEBOOK', '1')
    monkeypatch.setenv('ARC3_ACTION_EVIDENCE', '1')
    monkeypatch.setenv('ARC3_MODEL_CHECKS', '0')
    monkeypatch.setenv('ARC3_SANDBOX_TEMP_DIR', str(tmp_path))
    monkeypatch.setattr(solver_module, 'WARMUP_ACTION_GAMES', 1)
    monkeypatch.setattr(solver_module, 'MAX_CONSECUTIVE_ANALYZER_FAILURES', 0)

    def completion(self, messages, **kwargs):
        observations['requests'] += 1
        if observations['ready_at'] is None or time.monotonic() < observations['ready_at']:
            observations['early_requests'] += 1
            raise requests.ConnectionError('fixture model is still loading')
        return _ChatCompletionResult(message={
            'role': 'assistant', 'content': 'Test UP.',
            'tool_calls': [{'id': f'call_{observations["requests"]}', 'type': 'function',
                           'function': {'name': 'python', 'arguments': json.dumps({'code': "action(['UP'])"})}}],
        }, finish_reason='tool_calls', usage={'completion_tokens': 1, 'prompt_tokens': 1})

    monkeypatch.setattr(ToolAgent, '_chat_completion', completion)
    factory = lambda game, index: ToolAgent(model='fixture', provider='vllm',
                                            base_url='http://127.0.0.1:1/v1', timeout=1)
    solver = HarnessSolver(model='fixture', concurrency=2, max_runtime_s_per_game=10,
                            analyzer_timeout=1, analyzer_factory=factory)
    try:
        if gated:
            bm, _ = transport.exercise_generated_scoring(tmp_path, monkeypatch, solver)
            assert all(run.state == 'won' for run in bm.game_runs)
            assert observations['early_requests'] == 0
            assert observations['requests'] == 2
            resets = [a for r in bm.game_runs for a in r.history if a.action.id.name == 'RESET']
            assert len(resets) >= 2
        else:
            with pytest.raises(RuntimeError, match='zero non-RESET actions'):
                transport.exercise_generated_scoring(tmp_path, monkeypatch, solver)
            assert observations['early_requests'] == 2
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

from types import SimpleNamespace

import pytest

from inference.agent.python_tool_sandbox import run_sandboxed_python
from inference.utils.model_verification import verify_observed_model


def transition(before, after, *, action='RIGHT', step=0, level=1, **result):
    return SimpleNamespace(
        action=action,
        before_frame=SimpleNamespace(level=level, step=step, grid=[[before]]),
        after_frame=SimpleNamespace(level=level, step=step + 1, grid=[[after]]),
        result=result,
    )


def test_falsifies_a_rule_and_checks_both_ends_of_repetitive_history():
    history = [transition(i, i + 1, step=i) for i in range(30)]
    history[0] = transition(0, 3)
    result = verify_observed_model(history, lambda f, a: f.grid[0][0] + 1,
                                   lambda f: f.grid[0][0], limit=2)
    assert result['checked'] == 2
    assert result['sampled'] is True
    assert result['status'] == 'counterexamples_found'
    assert result['failed'] == 1
    assert result['counterexamples'][0]['before_step'] == 0


def test_selection_covers_rare_action_and_level_groups():
    history = [transition(i, i + 1, step=i) for i in range(30)]
    history += [transition(4, 2, action='LEFT'), transition(3, 8, level=2)]
    result = verify_observed_model(history, lambda f, a: f.grid[0][0] + 1,
                                   lambda f: f.grid[0][0], limit=3)
    assert result['checked'] == 3
    assert result['failed'] == 2


def test_callbacks_receive_copies_and_empty_evidence_is_not_certified():
    history = [transition(1, 2)]

    def predict(frame, action):
        frame.grid[0][0] = 99
        return 2

    result = verify_observed_model(history, predict, lambda f: f.grid[0][0])
    assert result['matched'] == 1
    assert history[0].before_frame.grid == [[1]]
    assert verify_observed_model([], predict, lambda f: 2)['status'] == 'insufficient_evidence'
    result = verify_observed_model(history, lambda f, a: {}, lambda f: {})
    assert result['matched'] == 0
    assert 'nonempty' in result['counterexamples'][0]['error']


def test_filters_reset_refused_and_automatic_events_and_reports_constant_features():
    history = [transition(1, 2), transition(0, 0, action='RESET'),
               transition(0, 0, executed=False), transition(0, 0, automatic=True),
               transition(1, 2, level=2)]
    result = verify_observed_model(history, lambda f, a: 2, lambda f: 2, level=1)
    assert result['eligible'] == 1
    assert result['distinct_observed_features'] == 1
    assert result['status'] == 'consistent_on_checked_transitions'


@pytest.mark.parametrize('limit', [0, -1, 129, True, 1.5])
def test_invalid_bounds_are_rejected(limit):
    with pytest.raises(ValueError):
        verify_observed_model([], lambda f, a: 0, lambda f: 0, limit=limit)


def sandbox_state():
    def frame(value, step):
        return {'ascii': str(value), 'step': step, 'level': 1, 'shape': [1, 1], 'grid': [[value]]}
    return {'current_frame': frame(3, 2), 'history': [
        {'action': '', 'frame': frame(0, 0), 'result': {}},
        {'action': 'RIGHT', 'frame': frame(1, 1), 'result': {'executed': True}},
        {'action': 'RIGHT', 'frame': frame(3, 2), 'result': {'executed': True}},
    ], 'valid_actions': ['RIGHT']}


def test_real_isolated_sandbox_returns_counterexample_without_acting(monkeypatch):
    monkeypatch.setenv('ARC3_MODEL_CHECKS', '1')
    calls = []
    result = run_sandboxed_python(
        code='def predict(f,a): return f._grid[0][0]+1\ndef observe(f): return f._grid[0][0]\nresult=verify_model(predict, observe)',
        timeout_seconds=10, initial_state=sandbox_state(), action_handler=lambda *a, **kw: calls.append(a),
    )
    assert not result.get('error'), result
    assert result['result']['matched'] == 1
    assert result['result']['failed'] == 1
    assert result['model_checks'][0]['failed'] == 1
    assert calls == []


def test_verifier_cannot_spend_an_action_even_from_a_callback(monkeypatch):
    monkeypatch.setenv('ARC3_MODEL_CHECKS', '1')
    calls = []
    result = run_sandboxed_python(
        code='def predict(f,a): return action(["RIGHT"])\nresult=verify_model(predict, lambda f: 1)',
        timeout_seconds=10, initial_state=sandbox_state(), action_handler=lambda *a, **kw: calls.append(a),
    )
    assert not result.get('error'), result
    assert result['result']['failed'] == 2
    assert 'read-only' in result['result']['counterexamples'][0]['error']
    assert calls == []


def test_disabled_feature_preserves_original_sandbox_surface(monkeypatch):
    monkeypatch.delenv('ARC3_MODEL_CHECKS', raising=False)
    result = run_sandboxed_python(code='verify_model', timeout_seconds=10,
                                  initial_state=sandbox_state(), action_handler=lambda *a, **kw: None)
    assert 'NameError' in result['error']

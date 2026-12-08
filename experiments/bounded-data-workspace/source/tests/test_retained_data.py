import copy
import json
import math
import random
from types import SimpleNamespace

import pytest

from inference.agent.python_tool_sandbox import run_sandboxed_python
from inference.utils.retained_data import encode_data_namespace, decode_data_namespace, data_scope


EMPTY = {'version': 1, 'roots': {}, 'nodes': []}


def roundtrip(data):
    encoded, dropped = encode_data_namespace(data)
    assert not dropped, dropped
    return decode_data_namespace(json.loads(json.dumps(encoded)))


def test_exact_types_keys_and_shared_references_survive_roundtrip():
    shared = [1, {('x', 2): {3, 4}}, b'\x00\xff']
    data = {'first': shared, 'second': shared,
            'nested': {'alias': shared}, 'immutable': (False, None, -0.0, 2**256, frozenset({(3, 4)}))}
    restored = roundtrip(data)
    assert restored == data
    assert restored['first'] is restored['second'] is restored['nested']['alias']
    restored['first'].append(99)
    assert restored['second'][-1] == 99
    assert math.copysign(1, restored['immutable'][2]) == -1


def test_randomized_typed_data_roundtrips_without_coercion():
    rng = random.Random(20261101)

    def sample(depth=0):
        leaves = [None, bool(rng.randrange(2)), rng.randrange(-10**12, 10**12),
                  rng.uniform(-1e6, 1e6), '字符' + str(rng.random()), bytes([rng.randrange(256)])]
        if depth >= 3 or rng.random() < .5:
            return rng.choice(leaves)
        kind = rng.choice(('list', 'tuple', 'dict', 'set', 'frozenset'))
        if kind == 'dict':
            return {(i, str(i)): sample(depth+1) for i in range(rng.randrange(5))}
        if kind in ('set', 'frozenset'):
            return {'set': set, 'frozenset': frozenset}[kind](rng.sample(range(30), rng.randrange(5)))
        return {'list': list, 'tuple': tuple}[kind](sample(depth+1) for _ in range(rng.randrange(5)))

    for _ in range(500):
        value = sample()
        restored = roundtrip({'value': value})['value']
        assert restored == value
        assert type(restored) is type(value)


def test_unsupported_values_do_not_execute_hooks_and_do_not_poison_other_roots():
    class Tricky:
        def __iter__(self):
            raise AssertionError('must not iterate arbitrary objects')

        def __reduce__(self):
            raise AssertionError('must not pickle')

    bad = Tricky()
    cyclic = []
    cyclic.append(cyclic)
    data, dropped = encode_data_namespace({'bad': bad, 'cycle': cyclic,
        'bad_nested': [{'x': bad}], 'good': {(1, 2): [3]}, 'nan': float('nan')})
    assert decode_data_namespace(data) == {'good': {(1, 2): [3]}}
    assert {item['name'] for item in dropped} == {'bad', 'cycle', 'bad_nested', 'nan'}


def test_limits_and_reserved_names_fail_closed_with_useful_survivors():
    source = {'current_frame': [99], '_private': 3, 'ok': [1], 'huge': 'x'*100_000,
              'giant_int': 1 << 5000, 'many': list(range(20_000))}
    encoded, dropped = encode_data_namespace(source, {'current_frame'})
    assert decode_data_namespace(encoded, {'current_frame'}) == {'ok': [1]}
    assert len(dropped) == 3
    encoded, dropped = encode_data_namespace({f'x{i}': i for i in range(100)})
    assert len(decode_data_namespace(encoded)) == 64
    assert len(dropped) == 36
    encoded, dropped = encode_data_namespace({f's{i}': '界'*60_000 for i in range(5)} | {'last': 1})
    assert len(json.dumps(encoded, ensure_ascii=True, separators=(',', ':')).encode()) <= 262_144
    assert decode_data_namespace(encoded)['last'] == 1


def test_shared_subgraphs_cannot_bypass_nesting_limit():
    old = [1]
    for _ in range(20):
        old = [old]
    new = old
    for _ in range(20):
        new = [new]
    payload, dropped = encode_data_namespace({'old': old, 'new': new, 'small': 3})
    assert decode_data_namespace(payload) == {'old': old, 'small': 3}
    assert [entry['name'] for entry in dropped] == ['new']


@pytest.mark.parametrize('mutation', [
    lambda p: p.update(version=True),
    lambda p: p['roots'].update(action=['int', '7']),
    lambda p: p['roots'].update(x=['ref', True]),
    lambda p: p['roots'].update(x=['ref', 10]),
    lambda p: p['roots'].update(x=['object', 'path']),
    lambda p: p['roots'].update(x=['float', float('inf')]),
    lambda p: p['nodes'].append(['list', []]),
    lambda p: p.update(nodes=[['list', [['ref', 0]]]], roots={'x': ['ref', 0]}),
    lambda p: p.update(nodes=[['dict', [[['str', 'a'], ['int', '1']], [['str', 'a'], ['int', '2']]]]], roots={'x': ['ref', 0]}),
])
def test_corrupted_or_reserved_payloads_are_rejected_atomically(mutation):
    payload = copy.deepcopy(EMPTY)
    mutation(payload)
    with pytest.raises((ValueError, TypeError)):
        decode_data_namespace(payload, {'action'})


def state(step=0, level=1):
    return {'current_frame': {'ascii': 'B', 'step': step, 'level': level, 'shape': [1, 1]},
            'history': [], 'valid_actions': ['UP']}


def run(code, data=None, functions=None, **kwargs):
    return run_sandboxed_python(code=code, timeout_seconds=8, initial_state=state(),
        action_handler=kwargs.pop('action_handler', lambda *a, **kw: None),
        retained_data=data, kept_functions=functions, retain_imports=True, **kwargs)


def sources(result):
    return [item['source'] for item in result['keepable_functions']]


def test_real_isolated_calls_reuse_data_and_function_globals_without_reexecuting_code():
    first = run('costs={(1,2): [4,5]}\nalias=costs\ndef solve(k): return costs[k]\nprint(solve((1,2)))', EMPTY, [])
    assert not first.get('error'), first
    assert sources(first)
    second = run('alias[(1,2)].append(6)\nresult=solve((1,2))', first['retained_data'], sources(first))
    assert not second.get('error'), second
    assert second['result'] == [4,5,6]
    assert decode_data_namespace(second['retained_data'])['costs'][(1,2)] == [4,5,6]


def test_disabled_feature_preserves_ephemeral_variables_and_original_surface():
    first = run('x=7', None, [])
    assert 'retained_data' not in first
    second = run('print(x)', None, [])
    assert 'NameError' in second['error']


def test_deleted_and_unsupported_reassignments_do_not_restore_old_values():
    data, _ = encode_data_namespace({'x': 1, 'y': 2})
    result = run('del x\ny=current_frame\nz=9', data, [])
    assert not result.get('error'), result
    assert decode_data_namespace(result['retained_data']) == {'z': 9}
    assert {d['name'] for d in result['data_rejected']} == {'y'}


def test_partial_error_keeps_prior_assignments_without_replaying_actions():
    calls = []
    result = run('value=3\nraise ValueError("expected failure")', EMPTY, [],
                 action_handler=lambda *a, **kw: calls.append(a))
    assert 'expected failure' in result['error']
    assert decode_data_namespace(result['retained_data']) == {'value': 3}
    assert calls == []


def test_bad_incoming_data_does_not_stop_new_code_or_override_current_runtime():
    bad = {'version': 1, 'roots': {'current_frame': ['int','123']}, 'nodes': []}
    result = run('result=current_frame.step\nx=4', bad, [])
    assert not result.get('error'), result
    assert result['result'] == 0
    assert decode_data_namespace(result['retained_data'])['x'] == 4
    assert result['data_rejected'][0]['name'] == 'all'


def test_scope_changes_on_level_or_reset_but_not_normal_actions():
    f = lambda step, level=1: SimpleNamespace(step=step, level=level)
    reset = SimpleNamespace(action='RESET', frame=f(1), result={})
    move = SimpleNamespace(action='UP', frame=f(2), result={})
    assert data_scope(f(2), [reset, move]) == data_scope(f(3), [reset, move]) == (1,1)
    assert data_scope(f(3,2), [reset,move]) != (1,1)
    assert data_scope(f(4), [reset,move,SimpleNamespace(action='RESET',frame=f(4),result={})]) == (1,4)


@pytest.fixture
def session_case(monkeypatch):
    import test_evidence_integration as fixtures
    case = fixtures.EvidenceIntegrationTest('runTest')
    case.setUp()
    monkeypatch.setenv('ARC3_PERSISTENT_DATA', '1')
    monkeypatch.setenv('ARC3_PERSISTENT_FUNCTIONS', '1')
    try:
        yield case
    finally:
        case.tearDown()


def agent_session(case, name='scratch'):
    from inference.agent.tool_agent import ToolAgent
    session = case.session(name)
    session._initialize_evidence()
    session.seed_initial_history()
    session.write_runtime_state()
    agent = ToolAgent(model='fixture', base_url='http://127.0.0.1:1/v1')
    agent._step_env_callback = session.step_env
    agent._current_valid_actions = ['UP', 'RESET']
    return agent, session


def dispatch(agent, session, code):
    return json.loads(agent._run_python_tool(session.state_path, {'code': code}).content)


def test_agent_keeps_data_across_observations_with_provenance_and_clears_on_reset(session_case):
    agent, session = agent_session(session_case)
    first = dispatch(agent, session, 'path=[1,2,3]\ndef plan(): return path\n')
    assert 'path' in first['retained_data_workspace']['names']
    second = dispatch(agent, session, 'action(["UP"])\nprint(plan())')
    assert second['stdout'].strip() == '[1, 2, 3]'
    assert len(session.game.game_run.history) == 1
    context = agent._scratch_context(session.state_path)
    assert 'do not update automatically' in context
    reset = dispatch(agent, session, 'action(["RESET"])')
    assert reset['retained_data_workspace']['names'] == []
    assert 'boundary' in reset['retained_data_workspace']['dropped'][0]['reason']
    assert 'NameError' in dispatch(agent, session, 'print(path)')['error']


def test_shared_agent_rebound_to_new_session_cannot_read_prior_data(session_case):
    agent, first = agent_session(session_case, 'one')
    dispatch(agent, first, 'secret_value=357')
    _, second = agent_session(session_case, 'two')
    agent._step_env_callback = second.step_env
    result = dispatch(agent, second, 'print(secret_value)')
    assert 'NameError' in result['error']


def test_no_result_after_timeout_clears_journal_without_retry_or_extra_action(session_case, monkeypatch):
    import inference.agent.tool_agent as module
    agent, session = agent_session(session_case)
    dispatch(agent, session, 'x=1')
    calls=[]
    def timeout(**kwargs):
        calls.append(kwargs['code'])
        return {'error': 'Tool timed out after 30s', 'action_results': []}
    monkeypatch.setattr(module, 'run_sandboxed_python', timeout)
    result=dispatch(agent, session, 'while True: pass')
    assert result['retained_data_workspace']['names'] == []
    assert calls == ['while True: pass']
    assert session.game.game_run.history == []

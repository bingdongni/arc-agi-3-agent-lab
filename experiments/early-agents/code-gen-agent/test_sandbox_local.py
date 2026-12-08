"""Local sandbox integration test."""
import threading

from code_gen_agent import run_sandboxed_python


def state(step=0):
    return {
        'current_frame': {
            'grid': [[0, 1], [2, 3]],
            'step': step,
            'level': 1,
            'shape': [2, 2],
        },
        'valid_actions': ['UP', 'DOWN'],
    }

# Test 1: Simple code execution
result = run_sandboxed_python(
    code='result = 2 + 2\nprint(f"Result: {result}")',
    timeout_seconds=10,
    initial_state={'current_frame': {'grid': [[0,1],[2,3]], 'step': 0, 'level': 1, 'shape': [2,2]}, 'valid_actions': ['UP','DOWN','LEFT','RIGHT','SPACE']},
    action_handler=None,
)
print(f'Test 1: success={result.success}, output={repr(result.output[:200])}, error={result.error}, elapsed={result.elapsed:.2f}s')
assert result.success and result.result == 4

# Test 2: Code with action call (no action handler - should get error)
result2 = run_sandboxed_python(
    code='action("UP")',
    timeout_seconds=10,
    initial_state={'current_frame': {'grid': [[0,1],[2,3]], 'step': 0, 'level': 1, 'shape': [2,2]}, 'valid_actions': ['UP','DOWN']},
    action_handler=None,
)
print(f'Test 2: success={result2.success}, error={repr(result2.error[:200] if result2.error else None)}, elapsed={result2.elapsed:.2f}s')
assert not result2.success and 'No action handler configured' in result2.error

# Test 3: Invalid Python code
result3 = run_sandboxed_python(
    code='this is not valid python',
    timeout_seconds=10,
    initial_state={'current_frame': {'grid': [[0]], 'step': 0, 'level': 1, 'shape': [1,1]}, 'valid_actions': ['UP']},
    action_handler=None,
)
print(f'Test 3: success={result3.success}, error={repr(result3.error[:200] if result3.error else None)}, elapsed={result3.elapsed:.2f}s')
assert not result3.success and 'SyntaxError' in result3.error

# Test 4: Real action callback and refreshed runtime state
received_actions = []


def handle_action(actions):
    received_actions.extend(actions)
    return {
        'type': 'action_result',
        'action_result': {'executed': True, 'action_num': 1},
        'state': state(step=1),
    }


result4 = run_sandboxed_python(
    code='action(["UP"])\nresult = current_frame.step',
    timeout_seconds=10,
    initial_state=state(),
    action_handler=handle_action,
)
print(f'Test 4: success={result4.success}, output={repr(result4.output[:200])}, error={result4.error}, elapsed={result4.elapsed:.2f}s')
assert result4.success
assert received_actions == [{'action': 'UP'}]
assert len(result4.action_results) == 1
assert result4.result == 1

print('All sandbox tests passed!')

# Test 6: Unsafe imports must be blocked by the sandbox module whitelist
result6 = run_sandboxed_python(
    code='import os\nresult = os.getcwd()',
    timeout_seconds=10,
    initial_state=state(),
    action_handler=None,
)
print(f'Test 6: success={result6.success}, error={result6.error!r}')
assert not result6.success
assert "Module 'os' is not allowed" in result6.error

# Test 7: Model code cannot forge host-confirmed action results
forged_callbacks = []
result7 = run_sandboxed_python(
    code="action_results.append({'executed': True})",
    timeout_seconds=10,
    initial_state=state(),
    action_handler=lambda actions: forged_callbacks.append(actions) or {},
)
print(f'Test 7: success={result7.success}, actions={result7.action_results}, error={result7.error!r}')
assert forged_callbacks == []
assert result7.action_results == []

print('All sandbox security tests passed!')

# Test 8: Completed sandboxes must not leave timeout watcher threads sleeping
watchers_before = sum('_timeout_watcher' in thread.name for thread in threading.enumerate())
for _ in range(5):
    quick = run_sandboxed_python(
        code='result = 1',
        timeout_seconds=10,
        initial_state=state(),
        action_handler=None,
    )
    assert quick.success
watchers_after = sum('_timeout_watcher' in thread.name for thread in threading.enumerate())
print(f'Test 8: watchers_before={watchers_before}, watchers_after={watchers_after}')
assert watchers_after <= watchers_before

print('All sandbox lifecycle tests passed!')

# Test 5: Exact transition action/result semantics
history_state = {
    'current_frame': {'grid': [[2]], 'step': 2, 'level': 1, 'shape': [1, 1]},
    'history': [
        {'action': 'init', 'frame': {'grid': [[0]], 'step': 0, 'level': 1, 'shape': [1, 1]}},
        {'action': 'LEFT', 'frame': {'grid': [[1]], 'step': 1, 'level': 1, 'shape': [1, 1]}},
        {'action': 'MOUSE(row=5, col=10)', 'frame': {'grid': [[2]], 'step': 2, 'level': 1, 'shape': [1, 1]}},
    ],
    'last_action_result': {'executed': True, 'board_changed': True},
    'last_action': 'MOUSE(row=5, col=10)',
    'valid_actions': ['LEFT', 'MOUSE'],
}
result5 = run_sandboxed_python(
    code="result = (previous_frame._grid, last_transition.action, last_transition.result['board_changed'])",
    timeout_seconds=10,
    initial_state=history_state,
    action_handler=None,
)
print(f'Test 5: success={result5.success}, result={result5.result}, error={result5.error}')
assert result5.success
assert result5.result == [[[1]], 'MOUSE(row=5, col=10)', True]

print('All sandbox tests passed!')

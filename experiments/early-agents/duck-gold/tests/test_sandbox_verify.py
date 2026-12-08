"""Direct test of the sandbox verify_model helper (run in WSL)."""
import sys
from pathlib import Path

SRC = Path("/mnt/e/Kaggle/duck-gold/bundle/src/ARC3-Inference")
sys.path.insert(0, str(SRC))

from inference.agent.python_tool_sandbox import run_sandboxed_python


def action_handler(payload):
    # minimal fake: pretend the action did nothing, return unchanged state
    return {
        "action_results": [],
        "state": payload.get("state") or {},
    }


import base64


def _frame(grid, step, level):
    rows = len(grid)
    cols = len(grid[0])
    flat = [c for row in grid for c in row]
    return {
        "grid_b64": base64.b64encode(bytes(flat)).decode(),
        "shape": [rows, cols],
        "step": step,
        "level": level,
    }


state = {
    "color_chars": "WwgGcBMPRbSYOrNp",
    "current_frame": _frame([[0, 1], [2, 3]], 2, 1),
    "history": [
        {"action": "", "frame": _frame([[0, 0], [0, 0]], 0, 1)},
        {"action": "ACTION1", "frame": _frame([[0, 1], [0, 0]], 1, 1)},
        {"action": "ACTION2", "frame": _frame([[0, 1], [2, 3]], 2, 1)},
    ],
    "valid_actions": ["ACTION1", "ACTION2"],
    "last_action_result": {},
}

code = """
def pred(before_ascii, action):
    return before_ascii
report = verify_model(pred)
print("REPORT:", report)
def pred2(before_ascii, action):
    raise ValueError("boom")
report2 = verify_model(pred2, max_cases=1)
print("REPORT2:", report2)
"""

result = run_sandboxed_python(code=code, initial_state=state, action_handler=action_handler, timeout_seconds=20)
print(result)
assert "REPORT:" in result.get("stdout", "")
assert "'cases': 2" in result["stdout"], result["stdout"]
# identity predictor: both transitions change the grid -> 0 exact
assert "'exact': 0" in result["stdout"], result["stdout"]
assert "'accuracy': 0.0" in result["stdout"], result["stdout"]
assert "'error': 'ValueError'" in result["stdout"], result["stdout"]
assert "'diff_cells'" in result["stdout"], result["stdout"]
print("verify_model sandbox test PASSED")

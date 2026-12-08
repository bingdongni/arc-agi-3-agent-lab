import sys
from pathlib import Path
SRC = Path("/mnt/e/Kaggle/duck-gold/bundle/src/ARC3-Inference")
sys.path.insert(0, str(SRC))
from inference.agent.python_tool_sandbox import run_sandboxed_python

def action_handler(payload):
    return {"action_results": [], "state": payload.get("state") or {}}

state = {
    "current_frame": {"grid": [[0, 1], [2, 3]], "step": 2, "level": 1},
    "history": [
        {"action": "", "frame": {"grid": [[0, 0], [0, 0]], "step": 0, "level": 1}},
        {"action": "ACTION1", "frame": {"grid": [[0, 1], [0, 0]], "step": 1, "level": 1}},
        {"action": "ACTION2", "frame": {"grid": [[0, 1], [2, 3]], "step": 2, "level": 1}},
    ],
    "valid_actions": ["ACTION1", "ACTION2"],
    "last_action_result": {},
}

code = """
for t in transitions:
    print("T:", repr(t.action), "before:", repr(t.before_frame.ascii if t.before_frame else None), "after:", repr(t.after_frame.ascii))
"""

result = run_sandboxed_python(code=code, initial_state=state, action_handler=action_handler, timeout_seconds=20)
print(result["stdout"])

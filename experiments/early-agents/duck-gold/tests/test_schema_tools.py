"""Tests for S8 Schema-Lite: run_backtest, run_bfs (sandbox) + ECP (solver)."""
import sys

import _stage_guard  # noqa: F401  (must precede inference.* imports)

from inference.agent.python_tool_sandbox import run_sandboxed_python

_CHARS = "WwgGcBMPRbSYOrNp"


def _frame(grid, step, level):
    # Current stage payload contract: pre-rendered letter-coded ascii rows.
    ascii_text = "\n".join("".join(_CHARS[int(cell)] for cell in row) for row in grid)
    return {
        "ascii": ascii_text,
        "grid": [list(row) for row in grid],
        "step": step,
        "level": level,
        "shape": [len(grid), len(grid[0])],
    }


def _handler(payload):
    return {"action_results": [], "state": payload.get("state") or {}}


# a tiny game world: 2x2 grid; ACTION1 flips cell (0,0) 0<->1; ACTION2 flips (1,1) 1<->0
G0 = [[0, 0], [0, 0]]
G1 = [[1, 0], [0, 0]]
G2 = [[1, 0], [0, 1]]
STATE = {
    "color_chars": "WwgGcBMPRbSYOrNp",
    "current_frame": _frame(G2, 2, 1),
    "history": [
        {"action": "", "frame": _frame(G0, 0, 1)},
        {"action": "ACTION1", "frame": _frame(G1, 1, 1)},
        {"action": "ACTION2", "frame": _frame(G2, 2, 1)},
    ],
    "valid_actions": ["ACTION1", "ACTION2"],
    "last_action_result": {},
}


def test_run_backtest_correct_model():
    code = """
def step(before_ascii, action):
    rows = [list(r) for r in before_ascii.strip().split(chr(10))]
    # ascii: W=0, w=1
    amap = {'W':'w','w':'W'}
    if action == 'ACTION1':
        rows[0][0] = amap[rows[0][0]]
    elif action == 'ACTION2':
        rows[-1][-1] = amap[rows[-1][-1]]
    return chr(10).join(''.join(r) for r in rows)
report = run_backtest(step)
print("BT:", report)
"""
    result = run_sandboxed_python(code=code, initial_state=STATE, action_handler=_handler, timeout_seconds=20)
    out = result["stdout"]
    assert "'cases': 2" in out, out
    assert "'exact': 2" in out, out
    assert "'accuracy': 1.0" in out, out
    print("PASS test_run_backtest_correct_model")


def test_run_backtest_finds_mismatch():
    code = """
def step(before_ascii, action):
    return before_ascii
report = run_backtest(step)
print("BT:", report)
"""
    result = run_sandboxed_python(code=code, initial_state=STATE, action_handler=_handler, timeout_seconds=20)
    out = result["stdout"]
    assert "'exact': 0" in out, out
    assert "first_mismatch" in out, out
    assert "'diff_cells'" in out, out
    print("PASS test_run_backtest_finds_mismatch")


def test_run_bfs_finds_plan():
    code = """
def step(before_ascii, action):
    rows = [list(r) for r in before_ascii.strip().split(chr(10))]
    amap = {'W':'w','w':'W'}
    if action == 'ACTION1':
        rows[0][0] = amap[rows[0][0]]
    elif action == 'ACTION2':
        rows[-1][-1] = amap[rows[-1][-1]]
    return chr(10).join(''.join(r) for r in rows)
def is_goal(ascii_):
    return ascii_.count('w') == 2
# start from G0 (all W)
start = 'WW' + chr(10) + 'WW'
report = run_bfs(step, is_goal, start_ascii=start)
print("BFS:", report)
"""
    result = run_sandboxed_python(code=code, initial_state=STATE, action_handler=_handler, timeout_seconds=20)
    out = result["stdout"]
    assert "'found': True" in out, out
    assert "'depth': 2" in out, out
    print("PASS test_run_bfs_finds_plan")


def test_run_bfs_no_plan():
    code = """
def step(before_ascii, action):
    return before_ascii
def is_goal(ascii_):
    return 'w' in ascii_
report = run_bfs(step, is_goal, start_ascii='WW' + chr(10) + 'WW', max_nodes=100)
print("BFS:", report)
"""
    result = run_sandboxed_python(code=code, initial_state=STATE, action_handler=_handler, timeout_seconds=20)
    out = result["stdout"]
    assert "'found': False" in out, out
    print("PASS test_run_bfs_no_plan")


# ---- ECP (solver-level, pure functions) ----

def test_ecp_check_expectation():
    sys.path.insert(0, "/mnt/e/Kaggle/duck-gold/bundle/src/tufa-arc-agi-framework/src")
    from inference.framework import solver as S
    grid = ((0, 1), (2, 3))
    # correct expectation
    assert S._gold_check_expectation([[0, 1, "w"], [1, 0, "g"]], grid) is None
    # failed expectation
    failure = S._gold_check_expectation([[0, 1, "W"]], grid)
    assert failure is not None
    assert failure["row"] == 0 and failure["col"] == 1
    assert failure["expected"] == "W" and failure["actual"] == "w"
    # malformed expectations are ignored, not fatal
    assert S._gold_check_expectation([["x", 1, "W"], [0]], grid) is None
    assert S._gold_check_expectation("garbage", grid) is None
    assert S._gold_check_expectation([[99, 99, "W"]], grid) is None
    print("PASS test_ecp_check_expectation")


def test_ecp_extract_expectations():
    from inference.framework import solver as S
    args = {"actions": [{"action": "ACTION1", "expect": [[0, 0, "W"]]}, {"action": "ACTION2"}]}
    exps = S._gold_extract_expectations(args)
    assert exps == [[[0, 0, "W"]], None]
    assert S._gold_extract_expectations({"actions": [{"action": "A"}]}) is None
    import os
    os.environ["ARC_GOLD_EXPECT_CHECK"] = "0"
    try:
        assert S._gold_extract_expectations(args) is None
    finally:
        os.environ["ARC_GOLD_EXPECT_CHECK"] = "1"
    print("PASS test_ecp_extract_expectations")


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)

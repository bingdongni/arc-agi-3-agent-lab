"""Tests for S9: cross-level certified model library (save_model + model_library)."""
import os
import sys
from pathlib import Path

import _stage_guard  # noqa: F401  (must precede inference.* imports)

from inference.agent.python_tool_sandbox import run_sandboxed_python

SRC = _stage_guard._STAGE_SRC
_CHARS = "WwgGcBMPRbSYOrNp"


def _frame(grid, step, level):
    # Sandbox payload contract: pre-rendered letter-coded ascii rows.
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


# a tiny game world: 2x2 grid; ACTION1 flips cell (0,0) 0<->1; ACTION2 flips (1,1)
G0 = [[0, 0], [0, 0]]
G1 = [[1, 0], [0, 0]]
G2 = [[1, 0], [0, 1]]

STEP_SRC = """
def step(before_ascii, action):
    rows = [list(r) for r in before_ascii.strip().split(chr(10))]
    amap = {'W': 'w', 'w': 'W'}
    if action == 'ACTION1':
        rows[0][0] = amap[rows[0][0]]
    elif action == 'ACTION2':
        rows[-1][-1] = amap[rows[-1][-1]]
    return chr(10).join(''.join(r) for r in rows)
"""


def _state(**extra):
    state = {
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
    state.update(extra)
    return state


# ---- sandbox-level tests ----

def test_save_model_roundtrip():
    saved = {}

    def _save_handler(message):
        saved[message["name"]] = message
        return {"saved": True, "library_size": len(saved)}

    code = f'''
source = {STEP_SRC!r}
def step(before_ascii, action):
    rows = [list(r) for r in before_ascii.strip().split(chr(10))]
    amap = {{'W': 'w', 'w': 'W'}}
    if action == 'ACTION1':
        rows[0][0] = amap[rows[0][0]]
    elif action == 'ACTION2':
        rows[-1][-1] = amap[rows[-1][-1]]
    return chr(10).join(''.join(r) for r in rows)
report = run_backtest(step)
assert report["accuracy"] == 1.0, report
reply = save_model("mechanics_v1", source, report["accuracy"])
print("SAVE:", reply)
'''
    result = run_sandboxed_python(
        code=code,
        initial_state=_state(model_library_enabled=True, model_library={}),
        action_handler=_handler,
        save_model_handler=_save_handler,
        timeout_seconds=20,
    )
    assert not result.get("error"), result
    assert "'saved': True" in result["stdout"], result["stdout"]
    assert "'library_size': 1" in result["stdout"], result["stdout"]
    assert "mechanics_v1" in saved
    assert "def step" in saved["mechanics_v1"]["source"]
    assert saved["mechanics_v1"]["accuracy"] == 1.0
    print("PASS test_save_model_roundtrip")


def test_model_library_global_reverify():
    library = {"mechanics_v1": {"source": STEP_SRC, "level": 1, "accuracy": 1.0}}
    code = """
entry = model_library["mechanics_v1"]
ns = {}
exec(entry["source"], ns)
step = ns["step"]
report = run_backtest(step)
print("REVERIFY:", report)
"""
    result = run_sandboxed_python(
        code=code,
        initial_state=_state(model_library_enabled=True, model_library=library),
        action_handler=_handler,
        save_model_handler=lambda m: {"saved": True},
        timeout_seconds=20,
    )
    assert not result.get("error"), result
    assert "'accuracy': 1.0" in result["stdout"], result["stdout"]
    print("PASS test_model_library_global_reverify")


def test_model_library_default_empty():
    code = """
print("LIB:", model_library)
"""
    result = run_sandboxed_python(
        code=code,
        initial_state=_state(),
        action_handler=_handler,
        timeout_seconds=20,
    )
    assert not result.get("error"), result
    assert "LIB: {}" in result["stdout"], result["stdout"]
    print("PASS test_model_library_default_empty")


def test_save_model_falls_back_to_local_store_when_disabled():
    # Current semantics: without host model_library_enabled, save_model stores
    # in the sandbox-local _wm_saved_models (L3-VCWM mode) instead of erroring.
    code = """
reply = save_model("x", "def step(a, b): return a")
print("SAVE:", reply)
"""
    result = run_sandboxed_python(
        code=code,
        initial_state=_state(),  # no model_library_enabled
        action_handler=_handler,
        save_model_handler=lambda m: {"saved": True},
        timeout_seconds=20,
    )
    assert not result.get("error"), result
    assert "'saved': True" in result["stdout"], result["stdout"]
    print("PASS test_save_model_falls_back_to_local_store_when_disabled")


def test_save_model_handler_none():
    code = """
reply = save_model("x", "def step(a, b): return a")
print("SAVE:", reply)
"""
    result = run_sandboxed_python(
        code=code,
        initial_state=_state(model_library_enabled=True),
        action_handler=_handler,
        save_model_handler=None,
        timeout_seconds=20,
    )
    assert not result.get("error"), result
    assert "'saved': False" in result["stdout"], result["stdout"]
    print("PASS test_save_model_handler_none")


# ---- host-side tests (ToolAgent library store) ----

def _make_agent():
    from inference.agent.tool_agent import ToolAgent
    return ToolAgent(model="test-model", api_key="k", base_url="http://127.0.0.1:9")


def test_host_validation_and_storage():
    agent = _make_agent()
    ok = agent._gold_save_model_entry(
        {"name": "m1", "source": "def step(a, b):\n    return a", "accuracy": 1.0},
        current_level=2,
    )
    assert ok == {"saved": True, "library_size": 1}, ok
    entry = agent._gold_model_library()["m1"]
    assert entry["level"] == 2 and entry["accuracy"] == 1.0
    # empty / long names rejected
    assert agent._gold_save_model_entry(
        {"name": "", "source": "x"}, current_level=1)["saved"] is False
    assert agent._gold_save_model_entry(
        {"name": "n" * 65, "source": "x"}, current_level=1)["saved"] is False
    # empty / oversized sources rejected
    assert agent._gold_save_model_entry(
        {"name": "m2", "source": "   "}, current_level=1)["saved"] is False
    big = agent._gold_save_model_entry(
        {"name": "m3", "source": "x" * 4001}, current_level=1)
    assert big["saved"] is False and "4000" in big["error"], big
    # overwrite same name updates in place
    ok2 = agent._gold_save_model_entry(
        {"name": "m1", "source": "def step(a, b):\n    return b", "accuracy": 0.9},
        current_level=3,
    )
    assert ok2["library_size"] == 1
    assert agent._gold_model_library()["m1"]["level"] == 3
    print("PASS test_host_validation_and_storage")


def test_host_fifo_cap():
    agent = _make_agent()
    for i in range(10):
        agent._gold_save_model_entry(
            {"name": f"m{i}", "source": f"def step(a, b):\n    return a  # {i}"},
            current_level=1,
        )
    library = agent._gold_model_library()
    assert len(library) == 8, len(library)
    assert "m0" not in library and "m1" not in library
    assert "m9" in library and "m2" in library
    print("PASS test_host_fifo_cap")


def test_status_line():
    agent = _make_agent()
    assert agent._gold_model_library_status_line() is None
    agent._gold_save_model_entry(
        {"name": "mech", "source": "def step(a, b):\n    return a", "accuracy": 1.0},
        current_level=2,
    )
    line = agent._gold_model_library_status_line()
    assert line is not None
    assert "mech" in line and "level 2" in line and "run_backtest" in line
    assert "def step" not in line  # sources stay in the sandbox, not the prompt
    print("PASS test_status_line")


def test_prompt_addendum_flag():
    src = SRC / "inference" / "agent" / "prompts.py"
    text = src.read_text(encoding="utf-8")
    assert "_MODEL_LIBRARY_RUNTIME_TEXT" in text
    assert 'ARC_GOLD_MODEL_LIBRARY' in text
    # flag off -> addendum not appended (force a true module re-exec: drop
    # both the sys.modules entry and the parent package attribute)
    import importlib
    import inference.agent as _pkg

    def _reload_prompts():
        sys.modules.pop("inference.agent.prompts", None)
        if hasattr(_pkg, "prompts"):
            delattr(_pkg, "prompts")
        return importlib.import_module("inference.agent.prompts")

    os.environ["ARC_GOLD_MODEL_LIBRARY"] = "0"
    try:
        p_off = _reload_prompts()
        assert "model_library` holds" not in p_off.STRUCTURED_RUNTIME_STATE_ADDENDUM
    finally:
        os.environ.pop("ARC_GOLD_MODEL_LIBRARY")
    os.environ["ARC_GOLD_MODEL_LIBRARY"] = "1"
    try:
        p_on = _reload_prompts()
        assert "model_library` holds" in p_on.STRUCTURED_RUNTIME_STATE_ADDENDUM
    finally:
        os.environ.pop("ARC_GOLD_MODEL_LIBRARY", None)
        _reload_prompts()
    print("PASS test_prompt_addendum_flag")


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

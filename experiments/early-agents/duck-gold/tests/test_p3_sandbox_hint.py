"""P0-4 tests: P5 object-level diff + sandbox tool exposure + zero-downside.

Covers:
- format_object_diff (P5): appeared/disappeared/moved/transformed, caps, empty.
- PLayerState.build_hint: objects, action_predictions (P3), unseen_actions (P4),
  JSON-safety, MOUSE name-level fallback, flag default OFF (zero-downside).
- Sandbox exposure: get_symbolic_hint registered in _SANDBOX_BOOTSTRAP and
  functional through run_sandboxed_python (hint present -> returned verbatim;
  hint absent -> None).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import pytest

import _stage_guard  # noqa: F401  (must precede inference.* imports)

from inference.agent import p_layer
from inference.agent.p_layer import PLayerState, format_object_diff
from inference.agent.python_tool_sandbox import (
    _SANDBOX_BOOTSTRAP,
    run_sandboxed_python,
)

# The sandbox bootstrap (~107KB) is passed via `python -c`, which exceeds the
# Windows CreateProcess command-line limit (32K). Functional subprocess tests
# run under WSL/Kaggle (Linux limit ~2MB); skip on native Windows.
_NEEDS_POSIX = pytest.mark.skipif(
    os.name == "nt", reason="sandbox -c bootstrap exceeds Windows cmdline limit; run under WSL"
)


def _grid(rows):
    return tuple(tuple(r) for r in rows)


@dataclass(frozen=True)
class _Frame:
    grid: tuple
    step: int
    level: int


@dataclass(frozen=True)
class _Entry:
    action: str
    frame: _Frame


def _entry(action, grid, step, level=1):
    return _Entry(action=action, frame=_Frame(grid=_grid(grid), step=step, level=level))


# ---------------------------------------------------------------------------
# P5: format_object_diff
# ---------------------------------------------------------------------------


def test_format_object_diff_empty():
    assert format_object_diff({}) == ""
    assert format_object_diff(None) == ""
    assert format_object_diff({"appeared": [], "disappeared": [], "moved": []}) == ""


def test_format_object_diff_appeared_disappeared():
    diff = {"appeared": [3, 5], "disappeared": [1], "moved": [], "transformed": []}
    text = format_object_diff(diff)
    assert "object #3 appeared" in text
    assert "object #5 appeared" in text
    assert "object #1 disappeared" in text
    assert "moved" not in text


def test_format_object_diff_moved_and_transformed():
    diff = {
        "appeared": [],
        "disappeared": [],
        "moved": [{"id": 7, "from": (1.0, 1.0), "to": (1.0, 2.0)}],
        "transformed": [{"id": 2, "old_value": 4, "new_value": 9}],
    }
    text = format_object_diff(diff)
    assert "object #7 moved (1.0, 1.0)->(1.0, 2.0)" in text
    assert "object #2 transformed (value 4->9)" in text


def test_format_object_diff_caps_items():
    diff = {"appeared": list(range(30)), "disappeared": [], "moved": [], "transformed": []}
    text = format_object_diff(diff, max_items=8)
    # 8 appeared items max per category.
    assert text.count("appeared") == 8


# ---------------------------------------------------------------------------
# build_hint: objects / predictions / unseen
# ---------------------------------------------------------------------------


def _played_state():
    """Two actions: UP moves the dot, LEFT is a no-op; one object tracked."""
    st = PLayerState()
    g0 = _grid([[0, 0, 0, 0], [0, 7, 0, 0], [0, 0, 0, 0]])
    g1 = _grid([[0, 7, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    st.consume_history(
        [
            _entry("", g0, step=0),
            _entry("UP", g1, step=1),
            _entry("LEFT", g1, step=2),
        ]
    )
    return st


def test_build_hint_objects_and_diff():
    st = _played_state()
    hint = st.build_hint(["UP", "DOWN", "LEFT", "RIGHT"])
    assert hint["object_count"] >= 1
    fg = [o for o in hint["objects"] if o["value"] == 7]
    assert len(fg) == 1
    assert fg[0]["area"] == 1
    assert isinstance(fg[0]["bbox"], list)
    # P5: last action (LEFT) was a no-op -> empty diff string.
    assert hint["object_diff"] == ""
    assert hint["transitions_recorded"] == 2
    assert hint["states_visited"] >= 2


def test_build_hint_action_predictions_exact_recall():
    st = _played_state()
    hint = st.build_hint(["UP", "DOWN", "LEFT", "RIGHT"])
    preds = hint["action_predictions"]
    assert set(preds) == {"UP", "DOWN", "LEFT", "RIGHT"}
    # Current state is g1. UP was tried from g0 (not g1) -> unknown here but
    # global stats show UP changed the frame 1/1; LEFT tried from g1, no-op.
    assert preds["LEFT"]["known"] is True
    assert preds["LEFT"]["changed"] is False
    assert preds["UP"]["known"] is False
    assert preds["UP"]["global_change_rate"] == 1.0
    assert preds["DOWN"]["global_tried"] == 0


def test_build_hint_unseen_actions_frontier():
    st = _played_state()
    hint = st.build_hint(["UP", "DOWN", "LEFT", "RIGHT"])
    unseen = hint["unseen_actions"]
    names = [u["action"] for u in unseen]
    # LEFT already tried from current state -> excluded.
    assert "LEFT" not in names
    assert "UP" in names and "DOWN" in names and "RIGHT" in names
    # Ordered by global change rate desc: UP (1.0) first.
    assert names[0] == "UP"


def test_build_hint_mouse_name_level_fallback():
    st = _played_state()
    hint = st.build_hint(["UP", "MOUSE"])
    mouse_pred = hint["action_predictions"]["MOUSE"]
    # Coordinate-specific memory can never match a bare MOUSE name query.
    assert mouse_pred["known"] is False
    assert mouse_pred["action"] == "MOUSE"


def test_build_hint_json_safe():
    st = _played_state()
    hint = st.build_hint(["UP", "DOWN", "LEFT", "RIGHT", "MOUSE"])
    # Must round-trip through JSON without loss (sandbox transport is JSON).
    assert json.loads(json.dumps(hint)) == hint


def test_build_hint_empty_state():
    st = PLayerState()
    hint = st.build_hint(["UP"])
    assert hint["objects"] == []
    assert hint["action_predictions"] == {}
    assert hint["unseen_actions"] == []
    assert hint["transitions_recorded"] == 0


# ---------------------------------------------------------------------------
# Zero-downside: flag default OFF
# ---------------------------------------------------------------------------


def test_p_layer_flag_default_off(monkeypatch):
    monkeypatch.delenv("ARC_GOLD_P_LAYER", raising=False)
    import importlib

    importlib.reload(p_layer)
    try:
        assert p_layer.is_enabled() is False
    finally:
        importlib.reload(p_layer)


def test_p_layer_flag_on(monkeypatch):
    monkeypatch.setenv("ARC_GOLD_P_LAYER", "1")
    import importlib

    importlib.reload(p_layer)
    try:
        assert p_layer.is_enabled() is True
    finally:
        monkeypatch.delenv("ARC_GOLD_P_LAYER", raising=False)
        importlib.reload(p_layer)


def test_tool_agent_injection_flag_gated():
    """Zero-downside structural check: p_layer_hint injection only exists
    inside the flag-gated block in tool_agent.py."""
    import inspect

    from inference.agent import tool_agent

    source = inspect.getsource(tool_agent)
    assert 'state_payload["p_layer_hint"]' in source
    # The injection must be guarded by the enabled flag.
    assert "if self._p_layer_enabled and self._p_state is not None:" in source


# ---------------------------------------------------------------------------
# Sandbox exposure
# ---------------------------------------------------------------------------


def test_sandbox_tool_registered():
    assert "get_symbolic_hint" in _SANDBOX_BOOTSTRAP
    assert 'runtime_globals["get_symbolic_hint"] = get_symbolic_hint' in _SANDBOX_BOOTSTRAP
    assert '"p_layer_hint"' in _SANDBOX_BOOTSTRAP


def _action_handler(payload):
    return {"action_results": [], "state": payload.get("state") or {}}


def _base_state():
    return {
        "current_frame": {"grid": [[0, 1], [2, 3]], "step": 2, "level": 1},
        "history": [
            {"action": "", "frame": {"grid": [[0, 0], [0, 0]], "step": 0, "level": 1}},
            {"action": "UP", "frame": {"grid": [[0, 1], [2, 3]], "step": 1, "level": 1}},
        ],
        "valid_actions": ["UP", "DOWN"],
        "last_action_result": {},
    }


@_NEEDS_POSIX
def test_sandbox_get_symbolic_hint_present():
    state = _base_state()
    state["p_layer_hint"] = {
        "objects": [{"id": 0, "value": 7, "area": 1, "bbox": [0, 1, 0, 1], "centroid": [0.0, 1.0]}],
        "object_diff": "object #0 moved (0.0, 0.0)->(0.0, 1.0)",
        "action_predictions": {"UP": {"known": True, "changed": True}},
        "unseen_actions": [{"action": "DOWN", "global_change_rate": 0.0, "global_tried": 0}],
        "states_visited": 2,
        "transitions_recorded": 1,
    }
    code = (
        "import json\n"
        "hint = get_symbolic_hint()\n"
        "print('HINT:', json.dumps(hint, sort_keys=True))\n"
    )
    result = run_sandboxed_python(
        code=code, initial_state=state, action_handler=_action_handler, timeout_seconds=20
    )
    assert not result.get("error"), result
    line = [l for l in result["stdout"].splitlines() if l.startswith("HINT: ")]
    assert line, result["stdout"]
    got = json.loads(line[0][len("HINT: "):])
    assert got["objects"][0]["id"] == 0
    assert got["action_predictions"]["UP"]["known"] is True
    assert got["transitions_recorded"] == 1


@_NEEDS_POSIX
def test_sandbox_get_symbolic_hint_absent_returns_none():
    # Zero-downside: flag off -> no p_layer_hint in payload -> tool returns None.
    code = "print('HINT:', repr(get_symbolic_hint()))\n"
    result = run_sandboxed_python(
        code=code,
        initial_state=_base_state(),
        action_handler=_action_handler,
        timeout_seconds=20,
    )
    assert not result.get("error"), result
    assert "HINT: None" in result["stdout"]

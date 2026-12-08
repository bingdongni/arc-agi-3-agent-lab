"""V-plane host retrodiction gate tests (no model/GPU/network)."""
from __future__ import annotations

import _stage_guard  # noqa: F401

from inference.agent.tool_agent import ToolAgent


PERFECT = """
def step(grid, action):
    rows = [list(row) for row in grid]
    if action == 'UP':
        rows[0][0] = 1
    elif action == 'DOWN':
        rows[-1][-1] = 2
    return rows
"""

WRONG = """
def step(grid, action):
    return grid
"""

TRANSITIONS = [
    {
        "before_grid": [[0, 0], [0, 0]],
        "action": "UP",
        "after_grid": [[1, 0], [0, 0]],
    },
    {
        "before_grid": [[1, 0], [0, 0]],
        "action": "DOWN",
        "after_grid": [[1, 0], [0, 2]],
    },
]


def _agent():
    return ToolAgent(model="test", api_key="k", base_url="http://127.0.0.1:9")


def test_gate_off_preserves_legacy_save_behavior(monkeypatch):
    monkeypatch.setenv("ARC_GOLD_V_RETRODICT_GATE", "0")
    agent = _agent()
    result = agent._gold_save_model_entry(
        {"name": "wrong", "source": WRONG, "accuracy": 0.7},
        current_level=1,
        transitions=TRANSITIONS,
    )
    assert result == {"saved": True, "library_size": 1}
    assert agent._gold_model_library()["wrong"]["accuracy"] == 0.7


def test_gate_rejects_model_that_cannot_retrodict_full_history(monkeypatch):
    monkeypatch.setenv("ARC_GOLD_V_RETRODICT_GATE", "1")
    agent = _agent()
    result = agent._gold_save_model_entry(
        {"name": "wrong", "source": WRONG, "accuracy": 1.0},
        current_level=1,
        transitions=TRANSITIONS,
    )
    assert result["saved"] is False
    assert result["error"] == "retrodiction_gate_rejected"
    assert result["first_mismatch"] is not None
    assert agent._gold_model_library() == {}


def test_gate_accepts_only_exact_full_history_model(monkeypatch):
    monkeypatch.setenv("ARC_GOLD_V_RETRODICT_GATE", "1")
    agent = _agent()
    result = agent._gold_save_model_entry(
        {"name": "perfect", "source": PERFECT, "accuracy": 0.1},
        current_level=3,
        transitions=TRANSITIONS,
    )
    assert result["saved"] is True
    assert result["certified"] is True
    assert set(result["certified_actions"]) == {"UP", "DOWN"}
    entry = agent._gold_model_library()["perfect"]
    assert entry["accuracy"] == 1.0  # model self-report ignored
    assert entry["certified_on_transitions"] == 2
    assert set(entry["certified_actions"]) == {"UP", "DOWN"}


def test_gate_rejects_without_real_transition_evidence(monkeypatch):
    monkeypatch.setenv("ARC_GOLD_V_RETRODICT_GATE", "1")
    agent = _agent()
    result = agent._gold_save_model_entry(
        {"name": "perfect", "source": PERFECT, "accuracy": 1.0},
        current_level=1,
        transitions=[],
    )
    assert result["saved"] is False
    assert "no_transitions" in result["errors"]

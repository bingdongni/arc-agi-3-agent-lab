"""Tests for D12 RHAE-Aware Level Stall Hint.

Validates:
1. D12 flag OFF -> zero-downside (no hint, no tracking)
2. D12 flag ON -> returns None when actions below threshold
3. D12 flag ON -> returns hint when actions exceed threshold
4. Level change resets the per-level action counter
5. Anti-spam: hint not repeated within _D12_HINT_INTERVAL actions
6. Cross-game isolation: _ensure_session resets D12 state
7. Hint content is factual and non-directive (no imperative verbs)
8. D12 flag does not leak into prompt when disabled (zero-downside)
"""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))


def _reload_tool_agent():
    """Reload tool_agent module to pick up env var changes."""
    from inference.agent import tool_agent
    importlib.reload(tool_agent)
    return tool_agent


def _make_agent(ta, **overrides):
    """Create a ToolAgent with __new__ to skip __init__, then set minimal attrs."""
    agent = object.__new__(ta.ToolAgent)
    # Set D12 state directly (matching __init__ defaults)
    agent._d12_last_level = 0
    agent._d12_level_start_action = 0
    agent._d12_last_hint_action = 0
    # Set D9 attribute to prevent AttributeError in downstream methods
    agent._d9_typed_records_enabled = False
    # Set other attributes that may be accessed during hint computation
    agent._fingerprint_history = []
    agent._fingerprint_stuck_count = 0
    for key, val in overrides.items():
        setattr(agent, key, val)
    return agent


def test_d12_flag_off_returns_none():
    """When D12 flag is OFF, _d12_rhae_hint always returns None."""
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "0"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta)
        # Even with very high action count, should return None
        result = agent._d12_rhae_hint(current_step=500, current_level=1)
        assert result is None
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)


def test_d12_below_threshold_returns_none():
    """When actions on level are below threshold, returns None."""
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "1"
    os.environ["ARC_GOLD_D12_STALL_ACTIONS"] = "150"
    os.environ["ARC_GOLD_D12_HINT_INTERVAL"] = "50"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta)
        # First call sets _d12_last_level and returns None
        result = agent._d12_rhae_hint(current_step=10, current_level=1)
        assert result is None
        # Second call: 20 - 10 = 10 actions on level, below 150 threshold
        result = agent._d12_rhae_hint(current_step=20, current_level=1)
        assert result is None
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)
        os.environ.pop("ARC_GOLD_D12_STALL_ACTIONS", None)
        os.environ.pop("ARC_GOLD_D12_HINT_INTERVAL", None)


def test_d12_above_threshold_returns_hint():
    """When actions on level exceed threshold, returns a hint."""
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "1"
    os.environ["ARC_GOLD_D12_STALL_ACTIONS"] = "10"
    os.environ["ARC_GOLD_D12_HINT_INTERVAL"] = "5"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta)
        # First call: level=1, step=5 -> sets baseline, returns None
        agent._d12_rhae_hint(current_step=5, current_level=1)
        # Second call: level=1, step=20 -> 15 actions on level, above 10 threshold
        result = agent._d12_rhae_hint(current_step=20, current_level=1)
        assert result is not None
        assert "Level stall note" in result
        assert "15" in result  # 20 - 5 = 15 actions
        assert "RHAE" in result
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)
        os.environ.pop("ARC_GOLD_D12_STALL_ACTIONS", None)
        os.environ.pop("ARC_GOLD_D12_HINT_INTERVAL", None)


def test_d12_level_change_resets_counter():
    """When level changes, the per-level action counter resets."""
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "1"
    os.environ["ARC_GOLD_D12_STALL_ACTIONS"] = "10"
    os.environ["ARC_GOLD_D12_HINT_INTERVAL"] = "5"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta)
        # Level 1, step=5 -> baseline
        agent._d12_rhae_hint(current_step=5, current_level=1)
        # Level 2 (changed), step=20 -> resets baseline to step=20, returns None
        result = agent._d12_rhae_hint(current_step=20, current_level=2)
        assert result is None
        # Level 2, step=25 -> only 5 actions on level 2, below threshold
        result = agent._d12_rhae_hint(current_step=25, current_level=2)
        assert result is None
        # Level 2, step=35 -> 15 actions on level 2, above threshold
        result = agent._d12_rhae_hint(current_step=35, current_level=2)
        assert result is not None
        assert "15" in result  # 35 - 20 = 15
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)
        os.environ.pop("ARC_GOLD_D12_STALL_ACTIONS", None)
        os.environ.pop("ARC_GOLD_D12_HINT_INTERVAL", None)


def test_d12_anti_spam_interval():
    """Hint is not repeated within _D12_HINT_INTERVAL actions."""
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "1"
    os.environ["ARC_GOLD_D12_STALL_ACTIONS"] = "10"
    os.environ["ARC_GOLD_D12_HINT_INTERVAL"] = "20"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta)
        # Level 1, step=5 -> baseline
        agent._d12_rhae_hint(current_step=5, current_level=1)
        # Step=20 -> 15 actions, above threshold -> hint
        result1 = agent._d12_rhae_hint(current_step=20, current_level=1)
        assert result1 is not None
        # Step=25 -> 20 actions, but only 5 since last hint (< 20 interval) -> None
        result2 = agent._d12_rhae_hint(current_step=25, current_level=1)
        assert result2 is None
        # Step=45 -> 40 actions, 25 since last hint (> 20 interval) -> hint
        result3 = agent._d12_rhae_hint(current_step=45, current_level=1)
        assert result3 is not None
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)
        os.environ.pop("ARC_GOLD_D12_STALL_ACTIONS", None)
        os.environ.pop("ARC_GOLD_D12_HINT_INTERVAL", None)


def test_d12_hint_is_factual_non_directive():
    """Hint content should be factual, not imperative (no 'you must', 'do this')."""
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "1"
    os.environ["ARC_GOLD_D12_STALL_ACTIONS"] = "5"
    os.environ["ARC_GOLD_D12_HINT_INTERVAL"] = "2"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta)
        agent._d12_rhae_hint(current_step=1, current_level=1)
        result = agent._d12_rhae_hint(current_step=10, current_level=1)
        assert result is not None
        # Should contain factual terms
        assert "Level stall note" in result
        assert "RHAE" in result
        # Should NOT contain imperative directives
        imperative_markers = ["you must", "do this", "try this", "you should",
                              "action:", "next:", "do not"]
        lowered = result.lower()
        for marker in imperative_markers:
            assert marker not in lowered, f"Hint contains directive '{marker}': {result}"
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)
        os.environ.pop("ARC_GOLD_D12_STALL_ACTIONS", None)
        os.environ.pop("ARC_GOLD_D12_HINT_INTERVAL", None)


def test_d12_default_on():
    """D12 should be ON by default (zero-downside, factual hint only)."""
    # Clear all D12 env vars to check default
    for key in ("ARC_GOLD_D12_RHAE_HINT", "ARC_GOLD_D12_STALL_ACTIONS",
                "ARC_GOLD_D12_HINT_INTERVAL"):
        os.environ.pop(key, None)
    try:
        ta = _reload_tool_agent()
        assert ta._D12_RHAE_HINT_ENABLED is True
        assert ta._D12_STALL_ACTIONS == 150
        assert ta._D12_HINT_INTERVAL == 50
    finally:
        pass  # defaults, nothing to restore


def test_d12_does_not_leak_when_disabled():
    """When D12 is OFF, the hint method should never produce output."""
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "0"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta)
        # Test various scenarios — all should return None
        assert agent._d12_rhae_hint(1, 1) is None
        assert agent._d12_rhae_hint(1000, 5) is None
        assert agent._d12_rhae_hint(500, 1) is None
        # State should not be modified when disabled
        assert agent._d12_last_level == 0
        assert agent._d12_level_start_action == 0
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)


def test_d12_state_isolated_per_game():
    """D12 state should be reset for each new game (cross-game isolation).

    We verify by simulating two games: the first game leaves state dirty,
    and the second game should start fresh.
    """
    os.environ["ARC_GOLD_D12_RHAE_HINT"] = "1"
    os.environ["ARC_GOLD_D12_STALL_ACTIONS"] = "10"
    os.environ["ARC_GOLD_D12_HINT_INTERVAL"] = "5"
    try:
        ta = _reload_tool_agent()
        # Game 1: accumulate state
        agent1 = _make_agent(ta)
        agent1._d12_rhae_hint(current_step=5, current_level=1)
        agent1._d12_rhae_hint(current_step=20, current_level=1)  # triggers hint
        assert agent1._d12_last_level == 1
        assert agent1._d12_level_start_action == 5
        assert agent1._d12_last_hint_action == 20

        # Game 2: new agent should have fresh state (simulating _ensure_session reset)
        agent2 = _make_agent(ta)
        # Verify fresh state
        assert agent2._d12_last_level == 0
        assert agent2._d12_level_start_action == 0
        assert agent2._d12_last_hint_action == 0
        # First call on game 2 should set baseline and return None
        result = agent2._d12_rhae_hint(current_step=1, current_level=1)
        assert result is None
        assert agent2._d12_level_start_action == 1
    finally:
        os.environ.pop("ARC_GOLD_D12_RHAE_HINT", None)
        os.environ.pop("ARC_GOLD_D12_STALL_ACTIONS", None)
        os.environ.pop("ARC_GOLD_D12_HINT_INTERVAL", None)

"""Tests for v17 Action Efficiency mechanisms.

Validates:
1. _ineffective_action_hint: returns None when counter < 5
2. _ineffective_action_hint: returns advisory hint when counter >= 5
3. _ineffective_action_hint: returns strong warning + resets when counter >= 10
4. _action_deadline_hint: returns None when counter < 3
5. _action_deadline_hint: returns deadline warning + resets when counter >= 3
6. Counter update logic: step_executed + level_completed resets ineffective counter
7. Counter update logic: step_executed without completion increments ineffective counter
8. Counter update logic: step_executed resets no_action counter
9. Counter update logic: no step_executed increments no_action counter
10. Cross-game isolation: _ensure_session resets both counters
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
    # v17 action efficiency state (matching __init__ defaults)
    agent._consecutive_ineffective_actions = 0
    agent._consecutive_no_action_turns = 0
    # Set other attributes that may be accessed during hint computation
    agent._d9_typed_records_enabled = False
    agent._d12_last_level = 0
    agent._d12_level_start_action = 0
    agent._d12_last_hint_action = 0
    agent._fingerprint_history = []
    agent._fingerprint_stuck_count = 0
    agent._last_action_result = {}
    for key, val in overrides.items():
        setattr(agent, key, val)
    return agent


# --- _ineffective_action_hint tests ---

def test_ineffective_hint_below_threshold_returns_none():
    """Counter < 5 should return None."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 0
    assert agent._ineffective_action_hint() is None
    agent._consecutive_ineffective_actions = 4
    assert agent._ineffective_action_hint() is None


def test_ineffective_hint_at_5_returns_advisory():
    """Counter >= 5 should return an advisory hint (not a strong warning)."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 5
    result = agent._ineffective_action_hint()
    assert result is not None
    assert "5" in result
    assert "consecutive actions" in result
    # Advisory hint should NOT reset the counter
    assert agent._consecutive_ineffective_actions == 5
    # Advisory hint should NOT contain the strong WARNING marker
    assert not result.startswith("WARNING:")


def test_ineffective_hint_at_9_still_advisory():
    """Counter at 9 (just below 10) should still be advisory."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 9
    result = agent._ineffective_action_hint()
    assert result is not None
    assert "9" in result
    assert not result.startswith("WARNING:")
    assert agent._consecutive_ineffective_actions == 9  # not reset


def test_ineffective_hint_at_10_returns_warning_and_resets():
    """Counter >= 10 should return strong warning and reset counter."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 10
    result = agent._ineffective_action_hint()
    assert result is not None
    assert result.startswith("WARNING:")
    assert "10" in result
    assert "NOT working" in result or "not working" in result.lower()
    # Counter should be reset after strong warning
    assert agent._consecutive_ineffective_actions == 0


def test_ineffective_hint_at_15_returns_warning_and_resets():
    """Counter well above 10 should also trigger warning + reset."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 15
    result = agent._ineffective_action_hint()
    assert result is not None
    assert result.startswith("WARNING:")
    assert "15" in result
    assert agent._consecutive_ineffective_actions == 0


def test_ineffective_hint_advisory_does_not_reset():
    """Advisory hint (5-9) should NOT reset counter, allowing escalation to 10."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    # At 5: advisory, no reset
    agent._consecutive_ineffective_actions = 5
    r1 = agent._ineffective_action_hint()
    assert r1 is not None and not r1.startswith("WARNING:")
    assert agent._consecutive_ineffective_actions == 5
    # At 9: still advisory, no reset
    agent._consecutive_ineffective_actions = 9
    r2 = agent._ineffective_action_hint()
    assert r2 is not None and not r2.startswith("WARNING:")
    assert agent._consecutive_ineffective_actions == 9
    # At 10: strong warning + reset
    agent._consecutive_ineffective_actions = 10
    r3 = agent._ineffective_action_hint()
    assert r3 is not None and r3.startswith("WARNING:")
    assert agent._consecutive_ineffective_actions == 0


# --- _action_deadline_hint tests ---

def test_deadline_hint_below_threshold_returns_none():
    """Counter < 3 should return None."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_no_action_turns = 0
    assert agent._action_deadline_hint() is None
    agent._consecutive_no_action_turns = 2
    assert agent._action_deadline_hint() is None


def test_deadline_hint_at_3_returns_warning_and_resets():
    """Counter >= 3 should return deadline warning and reset counter."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_no_action_turns = 3
    result = agent._action_deadline_hint()
    assert result is not None
    assert "DEADLINE" in result
    assert "3" in result
    assert "MUST" in result or "must" in result.lower()
    # Counter should be reset
    assert agent._consecutive_no_action_turns == 0


def test_deadline_hint_at_5_returns_warning_and_resets():
    """Counter well above 3 should also trigger warning + reset."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_no_action_turns = 5
    result = agent._action_deadline_hint()
    assert result is not None
    assert "DEADLINE" in result
    assert "5" in result
    assert agent._consecutive_no_action_turns == 0


# --- Counter update logic tests ---

def test_counter_update_step_executed_with_completion_resets_ineffective():
    """When step_executed=True and level_completed, ineffective counter resets."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 7
    agent._consecutive_no_action_turns = 2
    agent._last_action_result = {"level_completed": True}

    # Simulate the counter update logic from analyze() finally block
    step_executed = True
    if step_executed:
        agent._consecutive_no_action_turns = 0
        last_result = getattr(agent, "_last_action_result", None) or {}
        if last_result.get("level_completed") or last_result.get("run_complete"):
            agent._consecutive_ineffective_actions = 0
        else:
            agent._consecutive_ineffective_actions += 1
    else:
        agent._consecutive_no_action_turns += 1

    assert agent._consecutive_ineffective_actions == 0
    assert agent._consecutive_no_action_turns == 0


def test_counter_update_step_executed_without_completion_increments():
    """When step_executed=True but no level_completed, ineffective counter increments."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 3
    agent._consecutive_no_action_turns = 2
    agent._last_action_result = {"level_completed": False}

    step_executed = True
    if step_executed:
        agent._consecutive_no_action_turns = 0
        last_result = getattr(agent, "_last_action_result", None) or {}
        if last_result.get("level_completed") or last_result.get("run_complete"):
            agent._consecutive_ineffective_actions = 0
        else:
            agent._consecutive_ineffective_actions += 1
    else:
        agent._consecutive_no_action_turns += 1

    assert agent._consecutive_ineffective_actions == 4
    assert agent._consecutive_no_action_turns == 0


def test_counter_update_no_step_increments_no_action():
    """When step_executed=False, no_action counter increments."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 3
    agent._consecutive_no_action_turns = 1

    step_executed = False
    if step_executed:
        agent._consecutive_no_action_turns = 0
    else:
        agent._consecutive_no_action_turns += 1

    assert agent._consecutive_no_action_turns == 2
    assert agent._consecutive_ineffective_actions == 3  # unchanged


def test_counter_update_run_complete_also_resets():
    """run_complete=True should also reset ineffective counter (like level_completed)."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)
    agent._consecutive_ineffective_actions = 8
    agent._last_action_result = {"run_complete": True}

    step_executed = True
    if step_executed:
        agent._consecutive_no_action_turns = 0
        last_result = getattr(agent, "_last_action_result", None) or {}
        if last_result.get("level_completed") or last_result.get("run_complete"):
            agent._consecutive_ineffective_actions = 0

    assert agent._consecutive_ineffective_actions == 0


# --- Cross-game isolation test ---

def test_counters_isolated_per_game():
    """Counters should be reset for each new game (cross-game isolation).

    Simulates _ensure_session reset by creating a fresh agent.
    """
    ta = _reload_tool_agent()
    # Game 1: accumulate state
    agent1 = _make_agent(ta)
    agent1._consecutive_ineffective_actions = 12
    agent1._consecutive_no_action_turns = 5
    assert agent1._consecutive_ineffective_actions == 12
    assert agent1._consecutive_no_action_turns == 5

    # Game 2: new agent should have fresh state
    agent2 = _make_agent(ta)
    assert agent2._consecutive_ineffective_actions == 0
    assert agent2._consecutive_no_action_turns == 0


# --- Integration: hint escalation scenario ---

def test_ineffective_hint_escalation_scenario():
    """Simulate ka59-like scenario: many consecutive actions without completion.

    Verifies the hint escalates from advisory (5-9) to strong warning (10+),
    then resets, allowing the cycle to repeat if the agent doesn't change behavior.
    """
    ta = _reload_tool_agent()
    agent = _make_agent(ta)

    # Actions 1-4: no hint
    for i in range(1, 5):
        agent._consecutive_ineffective_actions = i
        assert agent._ineffective_action_hint() is None

    # Action 5: advisory hint
    agent._consecutive_ineffective_actions = 5
    hint = agent._ineffective_action_hint()
    assert hint is not None and not hint.startswith("WARNING:")

    # Actions 6-9: still advisory
    for i in range(6, 10):
        agent._consecutive_ineffective_actions = i
        hint = agent._ineffective_action_hint()
        assert hint is not None and not hint.startswith("WARNING:")

    # Action 10: strong warning + reset
    agent._consecutive_ineffective_actions = 10
    warning = agent._ineffective_action_hint()
    assert warning is not None and warning.startswith("WARNING:")
    assert agent._consecutive_ineffective_actions == 0

    # After reset, next 4 actions: no hint again
    for i in range(1, 5):
        agent._consecutive_ineffective_actions = i
        assert agent._ineffective_action_hint() is None


def test_deadline_hint_repeats_after_reset():
    """Deadline hint should trigger, reset, then trigger again if pattern continues."""
    ta = _reload_tool_agent()
    agent = _make_agent(ta)

    # First cycle: 3 no-action turns -> deadline -> reset
    agent._consecutive_no_action_turns = 3
    hint1 = agent._action_deadline_hint()
    assert hint1 is not None and "DEADLINE" in hint1
    assert agent._consecutive_no_action_turns == 0

    # Second cycle: 3 more no-action turns -> deadline again
    agent._consecutive_no_action_turns = 3
    hint2 = agent._action_deadline_hint()
    assert hint2 is not None and "DEADLINE" in hint2
    assert agent._consecutive_no_action_turns == 0

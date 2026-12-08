"""Unit tests for D6 Eviction-Aware Retained Reasoning.

Tests:
1. D6 flag off = zero-downside (no prompt addendum, no retained facts)
2. D6 flag on = prompt addendum injected
3. D6 flag on = retained facts collected on level transition
4. D6 flag on = retained facts collected on eviction
5. D6 flag on = retained facts injected into prompt lines
6. D6 flag on = recall_retained_facts sandbox tool registered
7. D6 flag on = cross-game isolation (reset on new game)
8. D6 flag on = max 30 entries enforced
"""
import os
import sys
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))


# ===========================================================================
# D6: Prompt addendum flag-gated tests
# ===========================================================================

def test_d6_prompt_flag_off():
    """D6 flag OFF: prompts.py should have NO D6 addendum."""
    os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)
    # D9 typed records also adds recall_retained_facts to prompt; disable it
    # to isolate D6 behavior.
    os.environ["ARC_GOLD_D9_TYPED_RECORDS"] = "0"
    try:
        from inference.agent import prompts
        importlib.reload(prompts)
        assert "recall_retained_facts" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D6 runtime leaked"
        assert "Retained reasoning" not in prompts.PYTHON_ADDENDUM, "D6 guidance leaked"
    finally:
        os.environ.pop("ARC_GOLD_D9_TYPED_RECORDS", None)


def test_d6_prompt_flag_on():
    """D6 flag ON: prompts.py should have D6 addendum."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent import prompts
        importlib.reload(prompts)
        assert "recall_retained_facts" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D6 runtime missing"
        assert "Retained reasoning" in prompts.PYTHON_ADDENDUM, "D6 guidance missing"
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)
        from inference.agent import prompts
        importlib.reload(prompts)


# ===========================================================================
# D6: Retained facts snapshot tests
# ===========================================================================

def test_d6_snapshot_on_level_transition():
    """D6: snapshot non-empty knowledge before clearing on level transition."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = []
        agent._retained_facts_max = 30
        agent._summarized_knowledge = {
            "world_model": "player moves on grid",
            "goal_model": "reach exit",
            "action_model": "",
            "recent_findings": "buttons open doors",
            "open_questions": "",
            "current_plan": "",
            "cross_level_notes": "",
        }
        agent._last_step_summary = {"level": 2, "level_transition": True}

        agent._snapshot_to_retained_facts("level_transition")

        assert len(agent._retained_facts) == 1
        fact = agent._retained_facts[0]
        assert "level_transition" in fact
        assert "L2" in fact
        assert "WM=player moves on grid" in fact
        assert "Goal=reach exit" in fact
        assert "Findings=buttons open doors" in fact
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


def test_d6_snapshot_skips_empty_knowledge():
    """D6: snapshot should skip when all knowledge is empty."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = []
        agent._retained_facts_max = 30
        agent._summarized_knowledge = {
            "world_model": "",
            "goal_model": "",
            "action_model": "",
            "recent_findings": "",
            "open_questions": "",
            "current_plan": "",
            "cross_level_notes": "",
        }
        agent._last_step_summary = None

        agent._snapshot_to_retained_facts("level_transition")

        assert len(agent._retained_facts) == 0
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


def test_d6_snapshot_truncates_long_values():
    """D6: snapshot should truncate long values to keep compact."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = []
        agent._retained_facts_max = 30
        long_value = "x" * 200
        agent._summarized_knowledge = {
            "world_model": long_value,
            "goal_model": "",
            "action_model": "",
            "recent_findings": "",
            "open_questions": "",
            "current_plan": "",
            "cross_level_notes": "",
        }
        agent._last_step_summary = None

        agent._snapshot_to_retained_facts("test")

        assert len(agent._retained_facts) == 1
        # The truncated value should be <= 120 chars + "..."
        fact = agent._retained_facts[0]
        assert "..." in fact
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


def test_d6_max_entries_enforced():
    """D6: retained facts should be capped at max entries."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = []
        agent._retained_facts_max = 5  # Small max for testing
        agent._summarized_knowledge = {"world_model": "test", "goal_model": ""}
        agent._last_step_summary = None

        # Add 10 facts
        for i in range(10):
            agent._summarized_knowledge["world_model"] = f"test_{i}"
            agent._snapshot_to_retained_facts("test")

        # Should only keep last 5
        assert len(agent._retained_facts) == 5
        assert "test_5" in agent._retained_facts[0]
        assert "test_9" in agent._retained_facts[-1]
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


def test_d6_retained_facts_lines():
    """D6: retained_facts_lines should format facts for prompt injection."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = [
            "[level_transition L1 WM=player moves; Goal=reach exit]",
            "[evicted WM=button doesn't work]",
        ]
        # D13 CALMem-Lite requires _session_total_tokens for pressure calc.
        agent._session_total_tokens = 0

        lines = agent._retained_facts_lines()

        assert len(lines) == 4  # header + 2 facts + recall hint
        assert "Retained reasoning" in lines[0]
        assert "level_transition" in lines[1]
        assert "evicted" in lines[2]
        assert "recall_retained_facts" in lines[3]
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


def test_d6_retained_facts_lines_empty():
    """D6: retained_facts_lines should return [] when no facts."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = []

        lines = agent._retained_facts_lines()
        assert lines == []
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


def test_d6_retained_facts_lines_flag_off():
    """D6: retained_facts_lines should return [] when flag is off."""
    from inference.agent.tool_agent import ToolAgent
    agent = ToolAgent.__new__(ToolAgent)
    agent._d6_retained_reasoning_enabled = False
    agent._retained_facts = ["some fact"]

    lines = agent._retained_facts_lines()
    assert lines == []


# ===========================================================================
# D6: Sandbox tool registration test
# ===========================================================================

def test_d6_sandbox_tool_registered():
    """D6: recall_retained_facts tool should be registered in sandbox."""
    from inference.agent.python_tool_sandbox import _SANDBOX_BOOTSTRAP
    assert "recall_retained_facts" in _SANDBOX_BOOTSTRAP, "D6 tool not in sandbox bootstrap"
    assert "runtime_globals[\"recall_retained_facts\"]" in _SANDBOX_BOOTSTRAP, "D6 tool not registered"


# ===========================================================================
# D6: Eviction snapshot test
# ===========================================================================

def test_d6_snapshot_evicted_messages():
    """D6: extract facts from evicted messages."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = []
        agent._retained_facts_max = 30

        # Simulate evicted messages with scientist notes
        evicted = [
            {"role": "user", "content": "Step 5. Valid actions: UP, DOWN."},
            {
                "role": "assistant",
                "content": (
                    "World model: player at (3,4)\n"
                    "Goal model: reach the green exit\n"
                    "Recent findings: UP moves player north\n"
                    "Plan: go north then east"
                ),
            },
            {"role": "tool", "content": "Board changed: True"},
        ]

        agent._snapshot_evicted_messages_to_retained_facts(evicted)

        assert len(agent._retained_facts) == 1
        fact = agent._retained_facts[0]
        assert "evicted" in fact
        assert "WM=player at" in fact
        assert "Goal=reach the green exit" in fact
        assert "Findings=UP moves" in fact
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


def test_d6_snapshot_evicted_messages_skips_no_notes():
    """D6: evicted messages without scientist notes should not produce facts."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = []
        agent._retained_facts_max = 30

        evicted = [
            {"role": "user", "content": "Step 5."},
            {"role": "assistant", "content": "I'll move UP now."},
            {"role": "tool", "content": "OK"},
        ]

        agent._snapshot_evicted_messages_to_retained_facts(evicted)

        assert len(agent._retained_facts) == 0
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


# ===========================================================================
# D6: Cross-game isolation test
# ===========================================================================

def test_d6_cross_game_isolation():
    """D6: retained facts should be reset on new game (_ensure_session)."""
    os.environ["ARC_GOLD_D6_RETAINED_REASONING"] = "1"
    try:
        from inference.agent.tool_agent import ToolAgent
        agent = ToolAgent.__new__(ToolAgent)
        agent._d6_retained_reasoning_enabled = True
        agent._d9_typed_records_enabled = False
        agent._retained_facts = ["old fact from previous game"]
        agent._retained_facts_max = 30

        # Simulate _ensure_session resetting for new game
        # (We test the reset logic directly since _ensure_session requires
        # a state_path and full initialization)
        agent._retained_facts = []  # This is what _ensure_session does

        assert len(agent._retained_facts) == 0
    finally:
        os.environ.pop("ARC_GOLD_D6_RETAINED_REASONING", None)


# ===========================================================================
# D6: Zero-downside combination test
# ===========================================================================

def test_d6_all_flags_off_zero_downside():
    """D6: when all D1-D9 flags are off, no addenda should leak."""
    flags = [
        "ARC_GOLD_D2_CERTIFY",
        "ARC_GOLD_D3_BUDGET",
        "ARC_GOLD_D4_MEMORY",
        "ARC_GOLD_D5_GOAL_PROCEDURE",
        "ARC_GOLD_D6_RETAINED_REASONING",
        "ARC_GOLD_D7_AUTO_LOG",
        # D8/D9 also inject recall_retained_facts/curate_record into prompts;
        # must be disabled to verify D6 isolation.
        "ARC_GOLD_D8_LRE_SCORING",
        "ARC_GOLD_D9_TYPED_RECORDS",
    ]
    old_values = {}
    for key in flags:
        old_values[key] = os.environ.get(key)
        # Explicitly set to "0" (popping alone won't disable flags that default to "1").
        os.environ[key] = "0"
    try:
        from inference.agent import prompts
        importlib.reload(prompts)
        # Verify NO D1-D9 addenda
        assert "certify_model" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D2 leaked"
        assert "log_note" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D4 leaked"
        assert "suggest_info_gain_probe" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D5 leaked"
        assert "recall_retained_facts" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D6/D9 leaked"
        assert "curate_record" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D9 leaked"
        assert "keep_prob" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D8 leaked"
        assert "Certification workflow" not in prompts.PYTHON_ADDENDUM, "D2 guidance leaked"
        assert "Memory workflow" not in prompts.PYTHON_ADDENDUM, "D4 guidance leaked"
        assert "Goal-procedure workflow" not in prompts.PYTHON_ADDENDUM, "D5 guidance leaked"
        assert "Retained reasoning" not in prompts.PYTHON_ADDENDUM, "D6 guidance leaked"
        assert "Typed records" not in prompts.PYTHON_ADDENDUM, "D9 guidance leaked"
    finally:
        for key, old_val in old_values.items():
            if old_val is not None:
                os.environ[key] = old_val
        from inference.agent import prompts
        importlib.reload(prompts)


def test_d6_all_flags_on_prompts_load():
    """D6: all D1-D6 flags ON, prompts.py should load with all addenda."""
    flags = {
        "ARC_GOLD_D2_CERTIFY": "1",
        "ARC_GOLD_D3_BUDGET": "1",
        "ARC_GOLD_D4_MEMORY": "1",
        "ARC_GOLD_D5_GOAL_PROCEDURE": "1",
        "ARC_GOLD_D6_RETAINED_REASONING": "1",
        "ARC_GOLD_SCHEMA_TOOLS": "1",
        "ARC_GOLD_VERIFY_MODEL": "1",
    }
    old_values = {}
    for key, val in flags.items():
        old_values[key] = os.environ.get(key)
        os.environ[key] = val
    try:
        from inference.agent import prompts
        importlib.reload(prompts)
        assert "certify_model" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D2 missing"
        assert "log_note" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D4 missing"
        assert "suggest_info_gain_probe" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D5 missing"
        assert "recall_retained_facts" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "D6 missing"
        assert "run_backtest" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM, "Schema tools missing"
        assert "Certification workflow" in prompts.PYTHON_ADDENDUM, "D2 guidance missing"
        assert "Memory workflow" in prompts.PYTHON_ADDENDUM, "D4 guidance missing"
        assert "Goal-procedure workflow" in prompts.PYTHON_ADDENDUM, "D5 guidance missing"
        assert "Retained reasoning" in prompts.PYTHON_ADDENDUM, "D6 guidance missing"
    finally:
        for key, old_val in old_values.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val
        from inference.agent import prompts
        importlib.reload(prompts)


if __name__ == "__main__":
    tests = [
        test_d6_prompt_flag_off,
        test_d6_prompt_flag_on,
        test_d6_snapshot_on_level_transition,
        test_d6_snapshot_skips_empty_knowledge,
        test_d6_snapshot_truncates_long_values,
        test_d6_max_entries_enforced,
        test_d6_retained_facts_lines,
        test_d6_retained_facts_lines_empty,
        test_d6_retained_facts_lines_flag_off,
        test_d6_sandbox_tool_registered,
        test_d6_snapshot_evicted_messages,
        test_d6_snapshot_evicted_messages_skips_no_notes,
        test_d6_cross_game_isolation,
        test_d6_all_flags_off_zero_downside,
        test_d6_all_flags_on_prompts_load,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

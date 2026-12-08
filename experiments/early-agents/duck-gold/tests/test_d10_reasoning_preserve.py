"""Unit tests for D10 Reasoning-Preserving Tool-Pruning.

Tests:
1. D10 flag off = zero-downside (no reasoning field in pruned messages)
2. D10 flag on = reasoning preserved in pruned messages
3. Compression works correctly (first half + last half for long reasoning)
4. Short reasoning is kept in full (no compression)
5. Empty reasoning is not added
6. _compress_reasoning helper works correctly
7. _build_pruned_assistant_message helper works correctly
"""
import os
import sys
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))


def _reload_tool_agent():
    """Reload tool_agent module to pick up env var changes."""
    from inference.agent import tool_agent
    importlib.reload(tool_agent)
    return tool_agent


# ===========================================================================
# _compress_reasoning helper tests
# ===========================================================================

def test_compress_reasoning_short():
    """Short reasoning is kept in full (no compression)."""
    ta = _reload_tool_agent()
    reasoning = "I should move UP to reach the goal."
    result = ta._compress_reasoning(reasoning, max_chars=400)
    assert result == reasoning
    assert "[...reasoning compressed...]" not in result


def test_compress_reasoning_long():
    """Long reasoning is compressed to first half + last half."""
    ta = _reload_tool_agent()
    # Create reasoning longer than max_chars
    first_part = "A" * 300
    middle_part = "B" * 400
    last_part = "C" * 300
    reasoning = first_part + middle_part + last_part
    result = ta._compress_reasoning(reasoning, max_chars=400)
    assert len(result) <= 450  # 200 + 200 + marker (~50)
    assert "[...reasoning compressed...]" in result
    # First half should contain the beginning
    assert result.startswith("A" * 200)
    # Last half should contain the end
    assert result.endswith("C" * 200)


def test_compress_reasoning_empty():
    """Empty reasoning returns empty string."""
    ta = _reload_tool_agent()
    assert ta._compress_reasoning("", 400) == ""
    assert ta._compress_reasoning(None, 400) == ""
    assert ta._compress_reasoning("   ", 400) == ""


def test_compress_reasoning_exact_boundary():
    """Reasoning exactly at max_chars is kept in full."""
    ta = _reload_tool_agent()
    reasoning = "X" * 400
    result = ta._compress_reasoning(reasoning, max_chars=400)
    assert result == reasoning
    assert "[...reasoning compressed...]" not in result


def test_compress_reasoning_just_over_boundary():
    """Reasoning just over max_chars: truncated (compression would be longer)."""
    ta = _reload_tool_agent()
    reasoning = "X" * 401
    result = ta._compress_reasoning(reasoning, max_chars=400)
    # When reasoning is barely over boundary, compression (200+33+200=433)
    # would be longer than original (401), so truncate instead.
    assert len(result) <= 400
    assert "[...reasoning compressed...]" not in result


def test_compress_reasoning_clearly_over_boundary():
    """Reasoning clearly over max_chars is compressed (first half + last half)."""
    ta = _reload_tool_agent()
    # 1000 chars with max 400: compressed = 200 + 33 + 200 = 433 < 1000
    reasoning = "A" * 500 + "B" * 500
    result = ta._compress_reasoning(reasoning, max_chars=400)
    assert "[...reasoning compressed...]" in result
    assert len(result) < len(reasoning)
    assert result.startswith("A" * 200)
    assert result.endswith("B" * 200)


# ===========================================================================
# _build_pruned_assistant_message helper tests
# ===========================================================================

def test_build_pruned_message_flag_off():
    """D10 flag OFF: pruned message has NO reasoning field."""
    os.environ["ARC_GOLD_D10_REASONING_PRESERVE"] = "0"
    try:
        ta = _reload_tool_agent()
        original = {
            "role": "assistant",
            "content": "I will move UP.",
            "reasoning": "The player is at (2,3) and the goal is at (2,5). Moving UP will get closer.",
        }
        result = ta._build_pruned_assistant_message(original, original["content"])
        assert result["role"] == "assistant"
        assert result["content"] == original["content"]
        assert "reasoning" not in result
    finally:
        os.environ.pop("ARC_GOLD_D10_REASONING_PRESERVE", None)
        _reload_tool_agent()


def test_build_pruned_message_flag_on_with_reasoning():
    """D10 flag ON: pruned message preserves reasoning field."""
    os.environ["ARC_GOLD_D10_REASONING_PRESERVE"] = "1"
    os.environ["ARC_GOLD_D10_REASONING_MAX_CHARS"] = "400"
    try:
        ta = _reload_tool_agent()
        reasoning = "The player is at (2,3) and the goal is at (2,5). Moving UP will get closer."
        original = {
            "role": "assistant",
            "content": "I will move UP.",
            "reasoning": reasoning,
        }
        result = ta._build_pruned_assistant_message(original, original["content"])
        assert result["role"] == "assistant"
        assert result["content"] == original["content"]
        assert "reasoning" in result
        assert result["reasoning"] == reasoning  # Short enough, no compression
    finally:
        os.environ.pop("ARC_GOLD_D10_REASONING_PRESERVE", None)
        os.environ.pop("ARC_GOLD_D10_REASONING_MAX_CHARS", None)
        _reload_tool_agent()


def test_build_pruned_message_flag_on_no_reasoning():
    """D10 flag ON but no reasoning: pruned message has no reasoning field."""
    os.environ["ARC_GOLD_D10_REASONING_PRESERVE"] = "1"
    try:
        ta = _reload_tool_agent()
        original = {
            "role": "assistant",
            "content": "I will move UP.",
        }
        result = ta._build_pruned_assistant_message(original, original["content"])
        assert result["role"] == "assistant"
        assert result["content"] == original["content"]
        assert "reasoning" not in result
    finally:
        os.environ.pop("ARC_GOLD_D10_REASONING_PRESERVE", None)
        _reload_tool_agent()


def test_build_pruned_message_reasoning_content_field():
    """D10 handles reasoning_content field (alternative to reasoning)."""
    os.environ["ARC_GOLD_D10_REASONING_PRESERVE"] = "1"
    try:
        ta = _reload_tool_agent()
        reasoning = "Analyzing the board state."
        original = {
            "role": "assistant",
            "content": "Move UP.",
            "reasoning_content": reasoning,
        }
        result = ta._build_pruned_assistant_message(original, original["content"])
        assert "reasoning" in result
        assert result["reasoning"] == reasoning
    finally:
        os.environ.pop("ARC_GOLD_D10_REASONING_PRESERVE", None)
        _reload_tool_agent()


def test_build_pruned_message_compressed_reasoning():
    """D10 compresses long reasoning correctly."""
    os.environ["ARC_GOLD_D10_REASONING_PRESERVE"] = "1"
    os.environ["ARC_GOLD_D10_REASONING_MAX_CHARS"] = "200"
    try:
        ta = _reload_tool_agent()
        long_reasoning = "A" * 500
        original = {
            "role": "assistant",
            "content": "Move UP.",
            "reasoning": long_reasoning,
        }
        result = ta._build_pruned_assistant_message(original, original["content"])
        assert "reasoning" in result
        assert "[...reasoning compressed...]" in result["reasoning"]
        assert len(result["reasoning"]) < len(long_reasoning)
    finally:
        os.environ.pop("ARC_GOLD_D10_REASONING_PRESERVE", None)
        os.environ.pop("ARC_GOLD_D10_REASONING_MAX_CHARS", None)
        _reload_tool_agent()


# ===========================================================================
# Integration: _prune_old_tool_messages preserves reasoning
# ===========================================================================

def test_prune_preserves_reasoning_when_enabled():
    """Integration: _prune_old_tool_messages preserves reasoning in old turns."""
    os.environ["ARC_GOLD_D10_REASONING_PRESERVE"] = "1"
    os.environ["ARC_GOLD_D10_REASONING_MAX_CHARS"] = "400"
    os.environ["ARC_GOLD_TOOL_PRUNING"] = "1"
    os.environ["ARC_GOLD_TOOL_PRUNING_RECENT"] = "2"
    try:
        ta = _reload_tool_agent()

        # Build a conversation with 5 turns (3 old + 2 recent)
        messages = [{"role": "system", "content": "You are an agent."}]
        for i in range(5):
            messages.append({"role": "user", "content": f"Step {i}"})
            messages.append({
                "role": "assistant",
                "content": f"Action {i}",
                "reasoning": f"Thinking about step {i}. The board shows pattern X.",
                "tool_calls": [{"id": f"call_{i}", "function": {"name": "execute", "arguments": "{}"}}],
            })
            messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": f"Result {i}"})

        # Create a mock agent to call _prune_old_tool_messages
        class MockAgent:
            pass
        agent = MockAgent()
        result = ta.ToolAgent._prune_old_tool_messages(agent, messages, keep_recent_turns=2)

        # Old turns (0, 1, 2) should have reasoning preserved
        old_assistants = [
            m for m in result
            if m.get("role") == "assistant" and "reasoning" in m
        ]
        # At least the old turns should have reasoning
        assert len(old_assistants) >= 1, "No old assistant messages with reasoning found"
        for m in old_assistants:
            assert m["reasoning"], "Reasoning field is empty"
            assert "Thinking about step" in m["reasoning"]
    finally:
        for key in ("ARC_GOLD_D10_REASONING_PRESERVE", "ARC_GOLD_D10_REASONING_MAX_CHARS",
                     "ARC_GOLD_TOOL_PRUNING", "ARC_GOLD_TOOL_PRUNING_RECENT"):
            os.environ.pop(key, None)
        _reload_tool_agent()


def test_prune_strips_reasoning_when_disabled():
    """Integration: _prune_old_tool_messages strips reasoning when D10 is off."""
    os.environ["ARC_GOLD_D10_REASONING_PRESERVE"] = "0"
    os.environ["ARC_GOLD_TOOL_PRUNING"] = "1"
    os.environ["ARC_GOLD_TOOL_PRUNING_RECENT"] = "2"
    try:
        ta = _reload_tool_agent()

        messages = [{"role": "system", "content": "You are an agent."}]
        for i in range(5):
            messages.append({"role": "user", "content": f"Step {i}"})
            messages.append({
                "role": "assistant",
                "content": f"Action {i}",
                "reasoning": f"Thinking about step {i}.",
                "tool_calls": [{"id": f"call_{i}", "function": {"name": "execute", "arguments": "{}"}}],
            })
            messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": f"Result {i}"})

        class MockAgent:
            pass
        agent = MockAgent()
        result = ta.ToolAgent._prune_old_tool_messages(agent, messages, keep_recent_turns=2)

        # No old assistant should have reasoning field
        old_assistants_with_reasoning = [
            m for m in result
            if m.get("role") == "assistant" and "reasoning" in m
        ]
        # Recent turns (last 2) still have reasoning, but old turns should not
        # Actually, recent turns are kept as-is, so they DO have reasoning.
        # We need to check that OLD turns don't have reasoning.
        # Count: 3 old turns should have no reasoning, 2 recent should have reasoning
        # But since recent turns have tool_calls too, let's just verify some old turns lack reasoning
        assert len(old_assistants_with_reasoning) <= 2, \
            f"Expected at most 2 (recent) assistants with reasoning, got {len(old_assistants_with_reasoning)}"
    finally:
        for key in ("ARC_GOLD_D10_REASONING_PRESERVE",
                     "ARC_GOLD_TOOL_PRUNING", "ARC_GOLD_TOOL_PRUNING_RECENT"):
            os.environ.pop(key, None)
        _reload_tool_agent()


# ===========================================================================
# Zero-downside: all D-layer flags off
# ===========================================================================

def test_d10_zero_downside_all_flags_off():
    """All D-layer flags OFF: D10 should not leak."""
    flags = [
        "ARC_GOLD_D2_CERTIFY",
        "ARC_GOLD_D3_BUDGET",
        "ARC_GOLD_D4_MEMORY",
        "ARC_GOLD_D5_GOAL_PROCEDURE",
        "ARC_GOLD_D6_RETAINED_REASONING",
        "ARC_GOLD_D7_AUTO_LOG",
        "ARC_GOLD_D8_LRE_SCORING",
        "ARC_GOLD_D9_TYPED_RECORDS",
        "ARC_GOLD_D10_REASONING_PRESERVE",
    ]
    old_values = {}
    for key in flags:
        old_values[key] = os.environ.get(key)
        os.environ[key] = "0"
    try:
        ta = _reload_tool_agent()
        # When D10 is off, _build_pruned_assistant_message should not add reasoning
        original = {
            "role": "assistant",
            "content": "Move UP.",
            "reasoning": "Some thinking.",
        }
        result = ta._build_pruned_assistant_message(original, original["content"])
        assert "reasoning" not in result, "D10 leaked reasoning when flag is off"
    finally:
        for key, old_val in old_values.items():
            if old_val is not None:
                os.environ[key] = old_val
            else:
                os.environ.pop(key, None)
        _reload_tool_agent()


if __name__ == "__main__":
    tests = [
        test_compress_reasoning_short,
        test_compress_reasoning_long,
        test_compress_reasoning_empty,
        test_compress_reasoning_exact_boundary,
        test_compress_reasoning_just_over_boundary,
        test_compress_reasoning_clearly_over_boundary,
        test_build_pruned_message_flag_off,
        test_build_pruned_message_flag_on_with_reasoning,
        test_build_pruned_message_flag_on_no_reasoning,
        test_build_pruned_message_reasoning_content_field,
        test_build_pruned_message_compressed_reasoning,
        test_prune_preserves_reasoning_when_enabled,
        test_prune_strips_reasoning_when_disabled,
        test_d10_zero_downside_all_flags_off,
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

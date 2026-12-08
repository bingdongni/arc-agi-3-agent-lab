"""Unit tests for AWS Tool-Pruning and Behavior Fingerprint Detector.

Verifies:
1. Tool-Pruning strips intermediate tool_use/tool_result from old turns
2. Tool-Pruning keeps recent turns intact
3. Tool-Pruning zero-downside when flag off
4. Fingerprint detector computes normalized fingerprints
5. Fingerprint detector tracks stuck count on similar responses
6. Fingerprint hint fires after stuck limit
"""
import os
import sys
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))


def _reload_module():
    """Reload tool_agent module to pick up env changes."""
    from inference.agent import tool_agent
    importlib.reload(tool_agent)
    return tool_agent


def test_tool_pruning_strips_old_tool_messages():
    """Old turns should have tool_use/tool_result stripped, keeping user + final assistant."""
    os.environ["ARC_GOLD_TOOL_PRUNING"] = "1"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        messages = [
            {"role": "system", "content": "system"},
            # Turn 1 (old)
            {"role": "user", "content": "turn 1 user"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "python", "arguments": "{}"}}]},
            {"role": "tool", "content": "long tool result that should be stripped"},
            {"role": "assistant", "content": "I analyzed the grid and moved up"},
            # Turn 2 (old)
            {"role": "user", "content": "turn 2 user"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "python", "arguments": "{}"}}]},
            {"role": "tool", "content": "another long tool result"},
            {"role": "assistant", "content": "Pressed button at (3,4)"},
            # Turn 3 (recent - keep intact)
            {"role": "user", "content": "turn 3 user"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "3", "function": {"name": "python", "arguments": "{}"}}]},
            {"role": "tool", "content": "recent tool result"},
            {"role": "assistant", "content": "Recent action summary"},
        ]
        result = agent._prune_old_tool_messages(messages, keep_recent_turns=1)
        # System + turn1(user+assistant) + turn2(user+assistant) + turn3(all 4)
        assert len(result) == 9, f"Expected 9 messages, got {len(result)}: {result}"
        # Turn 1: only user + final assistant
        assert result[1] == {"role": "user", "content": "turn 1 user"}
        assert result[2] == {"role": "assistant", "content": "I analyzed the grid and moved up"}
        # Turn 2: only user + final assistant
        assert result[3] == {"role": "user", "content": "turn 2 user"}
        assert result[4] == {"role": "assistant", "content": "Pressed button at (3,4)"}
        # Turn 3 (recent): all intact
        assert result[5] == {"role": "user", "content": "turn 3 user"}
        assert "tool_calls" in result[6]
        assert result[7]["role"] == "tool"
        assert result[8] == {"role": "assistant", "content": "Recent action summary"}
    finally:
        os.environ.pop("ARC_GOLD_TOOL_PRUNING", None)
        _reload_module()


def test_tool_pruning_off_returns_unchanged():
    """When flag is off (set to '0'), messages should be returned unchanged."""
    os.environ["ARC_GOLD_TOOL_PRUNING"] = "0"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1", "tool_calls": [{"id": "1", "function": {"name": "python", "arguments": "{}"}}]},
            {"role": "tool", "content": "tr1"},
            {"role": "user", "content": "u2"},
        ]
        result = agent._prune_old_tool_messages(messages, keep_recent_turns=1)
        assert result is messages, "Should return same object when flag off"
    finally:
        os.environ.pop("ARC_GOLD_TOOL_PRUNING", None)
        _reload_module()


def test_tool_pruning_few_turns_unchanged():
    """With few turns (<= keep_recent), no pruning needed."""
    os.environ["ARC_GOLD_TOOL_PRUNING"] = "1"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
        ]
        result = agent._prune_old_tool_messages(messages, keep_recent_turns=3)
        assert result is messages, "Should return unchanged when few turns"
    finally:
        os.environ.pop("ARC_GOLD_TOOL_PRUNING", None)
        _reload_module()


def test_fingerprint_computes_normalized():
    """Fingerprint should normalize whitespace and case."""
    os.environ["ARC_GOLD_FINGERPRINT"] = "1"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        fp1 = agent._compute_fingerprint("  Hello   World  ")
        fp2 = agent._compute_fingerprint("hello world")
        assert fp1 == fp2, f"Normalization failed: {fp1!r} != {fp2!r}"
        # Truncation at 300 chars
        long_text = "x" * 500
        fp_long = agent._compute_fingerprint(long_text)
        assert len(fp_long) == 300, f"Should truncate to 300 chars, got {len(fp_long)}"
    finally:
        os.environ.pop("ARC_GOLD_FINGERPRINT", None)
        _reload_module()


def test_fingerprint_detects_stuck_pattern():
    """Fingerprint should detect similar responses and increment stuck count."""
    os.environ["ARC_GOLD_FINGERPRINT"] = "1"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        agent._fingerprint_history = []
        agent._fingerprint_stuck_count = 0
        # First response
        agent._update_fingerprint("I will move the player up and check the grid")
        assert agent._fingerprint_stuck_count == 0, "First response should not be stuck"
        # Similar response (should increment)
        agent._update_fingerprint("I will move the player up and check the grid again")
        assert agent._fingerprint_stuck_count >= 1, f"Similar response should increment stuck count, got {agent._fingerprint_stuck_count}"
        # Dissimilar response (should reset)
        agent._update_fingerprint("Press the red button at position 5,3 to open the door")
        assert agent._fingerprint_stuck_count == 0, "Dissimilar response should reset stuck count"
    finally:
        os.environ.pop("ARC_GOLD_FINGERPRINT", None)
        _reload_module()


def test_fingerprint_hint_fires_after_limit():
    """Hint should fire after stuck limit is reached."""
    os.environ["ARC_GOLD_FINGERPRINT"] = "1"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        agent._fingerprint_stuck_count = tt._FINGERPRINT_STUCK_LIMIT
        hint = agent._fingerprint_hint()
        assert hint is not None, "Hint should fire when stuck count >= limit"
        assert "similar reasoning patterns" in hint.lower() or "different approach" in hint.lower(), f"Hint text unexpected: {hint}"
        # After firing, count should reset
        assert agent._fingerprint_stuck_count == 0, "Stuck count should reset after hint fires"
    finally:
        os.environ.pop("ARC_GOLD_FINGERPRINT", None)
        _reload_module()


def test_fingerprint_off_no_hint():
    """When flag off (set to '0'), no hint should be produced."""
    os.environ["ARC_GOLD_FINGERPRINT"] = "0"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        agent._fingerprint_stuck_count = 999
        hint = agent._fingerprint_hint()
        assert hint is None, "No hint when flag off"
    finally:
        os.environ.pop("ARC_GOLD_FINGERPRINT", None)
        _reload_module()


def test_tool_pruning_preserves_multimodal_content():
    """Multimodal content (list) in assistant messages should be preserved if it has text."""
    os.environ["ARC_GOLD_TOOL_PRUNING"] = "1"
    try:
        tt = _reload_module()
        agent = tt.ToolAgent.__new__(tt.ToolAgent)
        multimodal_content = [
            {"type": "text", "text": "I see a grid with red blocks"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ]
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "turn 1 user"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "python", "arguments": "{}"}}]},
            {"role": "tool", "content": "tool result"},
            {"role": "assistant", "content": multimodal_content},
            {"role": "user", "content": "turn 2 user"},
            {"role": "assistant", "content": "recent action"},
        ]
        result = agent._prune_old_tool_messages(messages, keep_recent_turns=1)
        # Turn 1 should keep user + multimodal assistant
        assert result[1] == {"role": "user", "content": "turn 1 user"}
        assert result[2]["role"] == "assistant"
        assert result[2]["content"] == multimodal_content, "Multimodal content should be preserved"
    finally:
        os.environ.pop("ARC_GOLD_TOOL_PRUNING", None)
        _reload_module()

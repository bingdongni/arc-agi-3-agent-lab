"""Tests for D13 CALMem-Lite: Token-Budget-Adaptive Memory Injection.

Validates the MOIM (Message of Injected Memory) mechanism from
arXiv:2605.20724 (CALMem) as adapted for ARC-AGI-3.

Tests:
1. D13 flag OFF -> always injects 10 facts (original D6 behavior)
2. D13 flag ON, low pressure -> injects up to 10 facts
3. D13 flag ON, high pressure -> injects only MIN_FACTS (3)
4. D13 flag ON, mid pressure -> linear interpolation between thresholds
5. D13 flag ON, no facts -> returns empty list
6. D13 flag ON, D6 OFF -> returns empty list (D6 prerequisite)
7. D13 does not leak when disabled (zero-downside)
8. D13 default ON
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


def _make_agent(ta, facts=None, session_tokens=0, **overrides):
    """Create a ToolAgent with __new__ to skip __init__, then set minimal attrs."""
    agent = object.__new__(ta.ToolAgent)
    agent._retained_facts = list(facts) if facts else []
    agent._retained_facts_max = 30
    agent._session_total_tokens = session_tokens
    agent._d6_retained_reasoning_enabled = True
    agent._d9_typed_records_enabled = False
    agent._retained_records = []
    agent._retained_records_max = 30
    agent._fingerprint_history = []
    agent._fingerprint_stuck_count = 0
    agent._d12_last_level = 0
    agent._d12_level_start_action = 0
    agent._d12_last_hint_action = 0
    for key, val in overrides.items():
        setattr(agent, key, val)
    return agent


def _generate_facts(n):
    """Generate n dummy retained facts."""
    return [f"Fact {i}: sample retained knowledge item" for i in range(n)]


def test_d13_off_injects_10_facts():
    """When D13 is OFF, always injects 10 facts (original D6 behavior)."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "0"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        # 15 facts, high token pressure
        agent = _make_agent(ta, facts=_generate_facts(15), session_tokens=30000)
        lines = agent._retained_facts_lines()
        # Should have header + 10 facts + recall note = 12 lines
        assert len(lines) == 12
        # Verify exactly 10 facts injected
        fact_lines = [l for l in lines if l.startswith("  Fact")]
        assert len(fact_lines) == 10
    finally:
        os.environ.pop("ARC_GOLD_D13_CALMEM", None)
        os.environ.pop("LOCAL_ANALYZER_CONTEXT_WINDOW", None)


def test_d13_low_pressure_injects_all():
    """When pressure < low threshold, injects up to 10 facts."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["ARC_GOLD_D13_LOW_PRESSURE"] = "0.5"
    os.environ["ARC_GOLD_D13_HIGH_PRESSURE"] = "0.8"
    os.environ["ARC_GOLD_D13_MIN_FACTS"] = "3"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        # 15 facts, very low token pressure (1000 / 32768 ≈ 3%)
        agent = _make_agent(ta, facts=_generate_facts(15), session_tokens=1000)
        lines = agent._retained_facts_lines()
        fact_lines = [l for l in lines if l.startswith("  Fact")]
        assert len(fact_lines) == 10  # max_facts = 10
    finally:
        for key in ("ARC_GOLD_D13_CALMEM", "ARC_GOLD_D13_LOW_PRESSURE",
                     "ARC_GOLD_D13_HIGH_PRESSURE", "ARC_GOLD_D13_MIN_FACTS",
                     "LOCAL_ANALYZER_CONTEXT_WINDOW"):
            os.environ.pop(key, None)


def test_d13_high_pressure_injects_min():
    """When pressure >= high threshold, injects only MIN_FACTS."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["ARC_GOLD_D13_LOW_PRESSURE"] = "0.5"
    os.environ["ARC_GOLD_D13_HIGH_PRESSURE"] = "0.8"
    os.environ["ARC_GOLD_D13_MIN_FACTS"] = "3"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        # 15 facts, very high token pressure (30000 / 32768 ≈ 91.5%)
        agent = _make_agent(ta, facts=_generate_facts(15), session_tokens=30000)
        lines = agent._retained_facts_lines()
        fact_lines = [l for l in lines if l.startswith("  Fact")]
        assert len(fact_lines) == 3  # MIN_FACTS = 3
    finally:
        for key in ("ARC_GOLD_D13_CALMEM", "ARC_GOLD_D13_LOW_PRESSURE",
                     "ARC_GOLD_D13_HIGH_PRESSURE", "ARC_GOLD_D13_MIN_FACTS",
                     "LOCAL_ANALYZER_CONTEXT_WINDOW"):
            os.environ.pop(key, None)


def test_d13_mid_pressure_linear_interpolation():
    """When pressure is between thresholds, inject count is interpolated."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["ARC_GOLD_D13_LOW_PRESSURE"] = "0.5"
    os.environ["ARC_GOLD_D13_HIGH_PRESSURE"] = "0.8"
    os.environ["ARC_GOLD_D13_MIN_FACTS"] = "3"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        # Pressure = 0.65 (midpoint between 0.5 and 0.8)
        # Expected: 10 - 0.5 * (10 - 3) = 10 - 3.5 = 6.5 -> int = 6
        agent = _make_agent(ta, facts=_generate_facts(15), session_tokens=int(32768 * 0.65))
        lines = agent._retained_facts_lines()
        fact_lines = [l for l in lines if l.startswith("  Fact")]
        # Should be between MIN_FACTS(3) and max(10), closer to midpoint
        assert 3 <= len(fact_lines) <= 10
        # At 0.65 pressure (midpoint), expect ~6-7 facts
        assert len(fact_lines) <= 7
    finally:
        for key in ("ARC_GOLD_D13_CALMEM", "ARC_GOLD_D13_LOW_PRESSURE",
                     "ARC_GOLD_D13_HIGH_PRESSURE", "ARC_GOLD_D13_MIN_FACTS",
                     "LOCAL_ANALYZER_CONTEXT_WINDOW"):
            os.environ.pop(key, None)


def test_d13_no_facts_returns_empty():
    """When no retained facts, returns empty list."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta, facts=[], session_tokens=0)
        lines = agent._retained_facts_lines()
        assert lines == []
    finally:
        os.environ.pop("ARC_GOLD_D13_CALMEM", None)
        os.environ.pop("LOCAL_ANALYZER_CONTEXT_WINDOW", None)


def test_d13_d6_off_returns_empty():
    """When D6 is OFF, returns empty list (D6 is prerequisite)."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(
            ta,
            facts=_generate_facts(10),
            session_tokens=0,
            _d6_retained_reasoning_enabled=False,
        )
        lines = agent._retained_facts_lines()
        assert lines == []
    finally:
        os.environ.pop("ARC_GOLD_D13_CALMEM", None)
        os.environ.pop("LOCAL_ANALYZER_CONTEXT_WINDOW", None)


def test_d13_zero_pressure_injects_all():
    """When session_tokens=0 (first call), pressure=0, injects all 10."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["ARC_GOLD_D13_LOW_PRESSURE"] = "0.5"
    os.environ["ARC_GOLD_D13_HIGH_PRESSURE"] = "0.8"
    os.environ["ARC_GOLD_D13_MIN_FACTS"] = "3"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta, facts=_generate_facts(15), session_tokens=0)
        lines = agent._retained_facts_lines()
        fact_lines = [l for l in lines if l.startswith("  Fact")]
        assert len(fact_lines) == 10  # max_facts
    finally:
        for key in ("ARC_GOLD_D13_CALMEM", "ARC_GOLD_D13_LOW_PRESSURE",
                     "ARC_GOLD_D13_HIGH_PRESSURE", "ARC_GOLD_D13_MIN_FACTS",
                     "LOCAL_ANALYZER_CONTEXT_WINDOW"):
            os.environ.pop(key, None)


def test_d13_fewer_facts_than_max():
    """When fewer facts than inject_count, injects all available."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["ARC_GOLD_D13_LOW_PRESSURE"] = "0.5"
    os.environ["ARC_GOLD_D13_HIGH_PRESSURE"] = "0.8"
    os.environ["ARC_GOLD_D13_MIN_FACTS"] = "3"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        # Only 2 facts, low pressure -> would inject 10, but only 2 available
        agent = _make_agent(ta, facts=_generate_facts(2), session_tokens=0)
        lines = agent._retained_facts_lines()
        fact_lines = [l for l in lines if l.startswith("  Fact")]
        assert len(fact_lines) == 2  # all available
    finally:
        for key in ("ARC_GOLD_D13_CALMEM", "ARC_GOLD_D13_LOW_PRESSURE",
                     "ARC_GOLD_D13_HIGH_PRESSURE", "ARC_GOLD_D13_MIN_FACTS",
                     "LOCAL_ANALYZER_CONTEXT_WINDOW"):
            os.environ.pop(key, None)


def test_d13_default_on():
    """D13 should be ON by default (zero-downside, adaptive only)."""
    for key in ("ARC_GOLD_D13_CALMEM", "ARC_GOLD_D13_LOW_PRESSURE",
                "ARC_GOLD_D13_HIGH_PRESSURE", "ARC_GOLD_D13_MIN_FACTS"):
        os.environ.pop(key, None)
    try:
        ta = _reload_tool_agent()
        assert ta._D13_CALMEM_ENABLED is True
        assert ta._D13_LOW_PRESSURE_THRESHOLD == 0.5
        assert ta._D13_HIGH_PRESSURE_THRESHOLD == 0.8
        assert ta._D13_MIN_FACTS == 3
    finally:
        pass


def test_d13_recall_note_always_present():
    """The recall_retained_facts() note should always be present when facts exist."""
    os.environ["ARC_GOLD_D13_CALMEM"] = "1"
    os.environ["LOCAL_ANALYZER_CONTEXT_WINDOW"] = "32768"
    try:
        ta = _reload_tool_agent()
        agent = _make_agent(ta, facts=_generate_facts(5), session_tokens=30000)
        lines = agent._retained_facts_lines()
        assert any("recall_retained_facts" in line for line in lines)
    finally:
        os.environ.pop("ARC_GOLD_D13_CALMEM", None)
        os.environ.pop("LOCAL_ANALYZER_CONTEXT_WINDOW", None)

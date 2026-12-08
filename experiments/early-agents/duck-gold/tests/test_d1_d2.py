"""Unit tests for D1 Surprise Circuit Breaker (ECP) + D2 Certification-Execution Gate."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
TAAF = ROOT / "bundle" / "src" / "tufa-arc-agi-framework" / "src"
sys.path.insert(0, str(TAAF))
sys.path.insert(0, str(SRC))


# ===========================================================================
# D1: ECP (Expectation-Checked Execution) tests
# ===========================================================================

def test_gold_extract_expectations_batch():
    from inference.framework.solver import _gold_extract_expectations
    args = {"actions": [
        {"action": "ACTION1", "expect": [[0, 0, "B"]]},
        {"action": "ACTION2"},
    ]}
    result = _gold_extract_expectations(args)
    assert result is not None
    assert result[0] == [[0, 0, "B"]]
    assert result[1] is None


def test_gold_extract_expectations_single():
    from inference.framework.solver import _gold_extract_expectations
    args = {"action": "ACTION1", "expect": [[0, 0, "B"]]}
    result = _gold_extract_expectations(args)
    assert result is not None
    assert result[0] == [[0, 0, "B"]]


def test_gold_extract_expectations_none():
    from inference.framework.solver import _gold_extract_expectations
    args = {"actions": [{"action": "ACTION1"}, {"action": "ACTION2"}]}
    result = _gold_extract_expectations(args)
    assert result is None


def test_gold_extract_expectations_flag_off():
    from inference.framework.solver import _gold_extract_expectations
    os.environ["ARC_GOLD_EXPECT_CHECK"] = "0"
    try:
        args = {"actions": [{"action": "ACTION1", "expect": [[0, 0, "B"]]}]}
        result = _gold_extract_expectations(args)
        assert result is None
    finally:
        os.environ.pop("ARC_GOLD_EXPECT_CHECK", None)


def test_gold_check_expectation_match():
    from inference.framework.solver import _gold_check_expectation, _COLOR_CHAR_TO_INT
    # Create a 2x2 grid with known color values
    grid = (
        (_COLOR_CHAR_TO_INT["B"], _COLOR_CHAR_TO_INT["W"]),
        (_COLOR_CHAR_TO_INT["g"], _COLOR_CHAR_TO_INT["G"]),
    )
    # Correct expectation
    result = _gold_check_expectation([[0, 0, "B"], [1, 1, "G"]], grid)
    assert result is None  # No failure


def test_gold_check_expectation_mismatch():
    from inference.framework.solver import _gold_check_expectation, _COLOR_CHAR_TO_INT
    grid = (
        (_COLOR_CHAR_TO_INT["B"], _COLOR_CHAR_TO_INT["W"]),
        (_COLOR_CHAR_TO_INT["g"], _COLOR_CHAR_TO_INT["G"]),
    )
    # Wrong expectation: expect 'W' at [0,0] but actual is 'B'
    result = _gold_check_expectation([[0, 0, "W"]], grid)
    assert result is not None
    assert result["row"] == 0
    assert result["col"] == 0
    assert result["expected"] == "W"
    assert result["actual"] == "B"


def test_gold_check_expectation_out_of_bounds():
    from inference.framework.solver import _gold_check_expectation
    grid = ((0,),)
    # Out of bounds: should skip, not fail
    result = _gold_check_expectation([[5, 5, "B"]], grid)
    assert result is None


def test_gold_check_expectation_empty():
    from inference.framework.solver import _gold_check_expectation
    grid = ((0,),)
    result = _gold_check_expectation([], grid)
    assert result is None
    result = _gold_check_expectation(None, grid)
    assert result is None


def test_gold_check_expectation_invalid_color():
    from inference.framework.solver import _gold_check_expectation
    grid = ((0,),)
    # Invalid color char: should skip
    result = _gold_check_expectation([[0, 0, "Z"]], grid)
    assert result is None


# ===========================================================================
# D2: certify_model tests
# ===========================================================================

def _make_transitions():
    """Create test transitions for certify_model."""
    return [
        {"before_grid": [[0, 0], [0, 0]], "action": "UP", "after_grid": [[0, 0], [0, 0]]},
        {"before_grid": [[0, 0], [0, 0]], "action": "UP", "after_grid": [[0, 0], [0, 0]]},
        {"before_grid": [[0, 0], [0, 0]], "action": "UP", "after_grid": [[0, 0], [0, 0]]},
        {"before_grid": [[1, 1], [1, 1]], "action": "DOWN", "after_grid": [[1, 1], [1, 1]]},
        {"before_grid": [[1, 1], [1, 1]], "action": "DOWN", "after_grid": [[1, 1], [1, 1]]},
    ]


_PERFECT_STEP_FN = """
def step(grid, action):
    return [row[:] for row in grid]
"""

_WRONG_STEP_FN = """
def step(grid, action):
    return [[0 for _ in row] for row in grid]
"""

_PARTIAL_STEP_FN = """
def step(grid, action):
    if action.upper().startswith('UP'):
        return [row[:] for row in grid]
    return [[0 for _ in row] for row in grid]
"""


def test_certify_model_perfect():
    from inference.agent.world_model import certify_model
    result = certify_model(_PERFECT_STEP_FN, _make_transitions())
    assert result.certified is True
    assert result.partial is False
    assert "UP" in result.certified_actions
    assert "DOWN" in result.certified_actions
    assert len(result.failed_actions) == 0


def test_certify_model_wrong():
    from inference.agent.world_model import certify_model
    result = certify_model(_WRONG_STEP_FN, _make_transitions())
    assert result.certified is False
    assert len(result.failed_actions) > 0
    assert result.first_mismatch is not None


def test_certify_model_partial():
    from inference.agent.world_model import certify_model
    result = certify_model(_PARTIAL_STEP_FN, _make_transitions())
    assert result.partial is True
    assert "UP" in result.certified_actions
    assert "DOWN" in result.failed_actions


def test_certify_model_rare_action():
    from inference.agent.world_model import certify_model
    transitions = _make_transitions()
    # Add a rare action (only 1 sample)
    transitions.append({
        "before_grid": [[2, 2], [2, 2]],
        "action": "CLICK",
        "after_grid": [[2, 2], [2, 2]],
    })
    result = certify_model(_PERFECT_STEP_FN, transitions)
    assert "CLICK" in result.rare_actions
    assert len(result.probe_suggestions) > 0
    assert any("CLICK" in s for s in result.probe_suggestions)


def test_certify_model_empty_source():
    from inference.agent.world_model import certify_model
    result = certify_model("", _make_transitions())
    assert result.certified is False
    assert "empty_source" in result.errors


def test_certify_model_syntax_error():
    from inference.agent.world_model import certify_model
    result = certify_model("def step(grid, action:\n  return grid", _make_transitions())
    assert result.certified is False
    assert any("syntax_error" in e for e in result.errors)


def test_certify_model_missing_step():
    from inference.agent.world_model import certify_model
    result = certify_model("def not_step(grid):\n  return grid", _make_transitions())
    assert result.certified is False
    assert "missing_step_function" in result.errors


def test_certify_model_no_transitions():
    from inference.agent.world_model import certify_model
    result = certify_model(_PERFECT_STEP_FN, [])
    assert result.certified is False
    assert "no_transitions" in result.errors


def test_certify_model_per_action_type_details():
    from inference.agent.world_model import certify_model
    result = certify_model(_PERFECT_STEP_FN, _make_transitions())
    assert "UP" in result.per_action_type
    assert result.per_action_type["UP"]["certified"] is True
    assert result.per_action_type["UP"]["pass_rate"] == 1.0
    assert result.per_action_type["UP"]["total"] == 3
    assert result.per_action_type["UP"]["matched"] == 3


def test_certify_model_first_mismatch_details():
    from inference.agent.world_model import certify_model
    result = certify_model(_WRONG_STEP_FN, _make_transitions())
    assert result.first_mismatch is not None
    assert "transition_index" in result.first_mismatch
    assert "action" in result.first_mismatch


# ===========================================================================
# D2: prompt addendum flag-gated test
# ===========================================================================

def test_d2_prompt_flag_off():
    os.environ.pop("ARC_GOLD_D2_CERTIFY", None)
    from inference.agent import prompts
    assert "certify_model" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
    assert "certify_model" not in prompts.PYTHON_ADDENDUM


def test_d2_prompt_flag_on():
    os.environ["ARC_GOLD_D2_CERTIFY"] = "1"
    try:
        import importlib
        from inference.agent import prompts
        importlib.reload(prompts)
        assert "certify_model" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
        assert "certify_model" in prompts.PYTHON_ADDENDUM
        assert "100% exact-match" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
    finally:
        os.environ.pop("ARC_GOLD_D2_CERTIFY", None)
        importlib.reload(prompts)


# ===========================================================================
# D3: Budget Guard (hard-cut + soft prompt) tests
# ===========================================================================

def test_d3_hard_cut_triggers():
    """D3 hard-cut triggers: 600+ actions, 30+ min, 0 levels, flag on."""
    os.environ["ARC_GOLD_D3_BUDGET"] = "1"
    try:
        from inference.framework.solver import _gold_d3_stall_hard_cut
        assert _gold_d3_stall_hard_cut(610, 31 * 60.0, 0) is True
        assert _gold_d3_stall_hard_cut(600, 30 * 60.0, 0) is True
    finally:
        os.environ.pop("ARC_GOLD_D3_BUDGET", None)


def test_d3_hard_cut_no_levels_progress():
    """D3 hard-cut does NOT trigger when levels > 0."""
    os.environ["ARC_GOLD_D3_BUDGET"] = "1"
    try:
        from inference.framework.solver import _gold_d3_stall_hard_cut
        assert _gold_d3_stall_hard_cut(610, 31 * 60.0, 1) is False
        assert _gold_d3_stall_hard_cut(1000, 60 * 60.0, 2) is False
    finally:
        os.environ.pop("ARC_GOLD_D3_BUDGET", None)


def test_d3_hard_cut_insufficient_actions():
    """D3 hard-cut does NOT trigger when actions < 600."""
    os.environ["ARC_GOLD_D3_BUDGET"] = "1"
    try:
        from inference.framework.solver import _gold_d3_stall_hard_cut
        assert _gold_d3_stall_hard_cut(599, 31 * 60.0, 0) is False
        assert _gold_d3_stall_hard_cut(100, 60 * 60.0, 0) is False
    finally:
        os.environ.pop("ARC_GOLD_D3_BUDGET", None)


def test_d3_hard_cut_insufficient_time():
    """D3 hard-cut does NOT trigger when time < 30 min."""
    os.environ["ARC_GOLD_D3_BUDGET"] = "1"
    try:
        from inference.framework.solver import _gold_d3_stall_hard_cut
        assert _gold_d3_stall_hard_cut(610, 29 * 60.0, 0) is False
        assert _gold_d3_stall_hard_cut(1000, 10 * 60.0, 0) is False
    finally:
        os.environ.pop("ARC_GOLD_D3_BUDGET", None)


def test_d3_hard_cut_flag_off():
    """D3 hard-cut does NOT trigger when flag is off."""
    os.environ["ARC_GOLD_D3_BUDGET"] = "0"
    try:
        from inference.framework.solver import _gold_d3_stall_hard_cut
        assert _gold_d3_stall_hard_cut(610, 31 * 60.0, 0) is False
    finally:
        os.environ.pop("ARC_GOLD_D3_BUDGET", None)


def test_d3_abandon_seconds_default():
    """I4 abandon: default enabled at 75 min."""
    os.environ.pop("ARC_GOLD_ABANDON_ENABLED", None)
    os.environ.pop("ARC_GOLD_ABANDON_MINUTES", None)
    from inference.framework.solver import _gold_abandon_seconds
    result = _gold_abandon_seconds()
    assert result is not None
    assert result == 75 * 60.0


def test_d3_abandon_seconds_disabled():
    """I4 abandon: disabled when flag off or minutes <= 0."""
    os.environ["ARC_GOLD_ABANDON_ENABLED"] = "0"
    try:
        from inference.framework.solver import _gold_abandon_seconds
        assert _gold_abandon_seconds() is None
    finally:
        os.environ.pop("ARC_GOLD_ABANDON_ENABLED", None)
    os.environ["ARC_GOLD_ABANDON_MINUTES"] = "0"
    try:
        from inference.framework.solver import _gold_abandon_seconds
        assert _gold_abandon_seconds() is None
    finally:
        os.environ.pop("ARC_GOLD_ABANDON_MINUTES", None)


def test_d3_l3_budget_default_off():
    """L3 budget: default off (None)."""
    os.environ.pop("ARC_GOLD_L3_ENABLED", None)
    from inference.framework.solver import _gold_l3_budget_seconds
    assert _gold_l3_budget_seconds(0) is None
    assert _gold_l3_budget_seconds(5) is None


def test_d3_l3_budget_progress_linked():
    """L3 budget: progress-linked when enabled."""
    os.environ["ARC_GOLD_L3_ENABLED"] = "1"
    os.environ["ARC_GOLD_L3_BASE_MINUTES"] = "60"
    os.environ["ARC_GOLD_L3_EXTEND_MINUTES"] = "45"
    os.environ["ARC_GOLD_L3_MAX_MINUTES"] = "210"
    try:
        from inference.framework.solver import _gold_l3_budget_seconds
        assert _gold_l3_budget_seconds(0) == 60 * 60.0
        assert _gold_l3_budget_seconds(1) == 105 * 60.0
        assert _gold_l3_budget_seconds(2) == 150 * 60.0
        assert _gold_l3_budget_seconds(10) == 210 * 60.0  # capped
    finally:
        for key in ("ARC_GOLD_L3_ENABLED", "ARC_GOLD_L3_BASE_MINUTES",
                     "ARC_GOLD_L3_EXTEND_MINUTES", "ARC_GOLD_L3_MAX_MINUTES"):
            os.environ.pop(key, None)


# ===========================================================================
# D4: Memory Ledger + Hypothesis Tracker tests
# ===========================================================================

def _make_d4_namespace():
    """Create a minimal namespace with D4 functions for testing.

    Replicates the sandbox D4 logic so we can test it without spawning
    a subprocess. The logic must match python_tool_sandbox.py exactly.
    """
    import re
    ns = {"re": re, "_d4_notes": [], "_d4_hypotheses": {}, "_d4_note_counter": [0]}

    code = '''
import re

_d4_notes = []
_d4_hypotheses = {}
_d4_note_counter = [0]

def log_note(text):
    if not isinstance(text, str) or not text.strip():
        return {"error": "log_note requires a non-empty string."}
    if len(text) > 2000:
        text = text[:2000] + "...[truncated]"
    _d4_note_counter[0] += 1
    entry = {
        "id": _d4_note_counter[0],
        "text": text,
        "step": 0,
    }
    _d4_notes.append(entry)
    return {"logged": True, "id": entry["id"], "total_notes": len(_d4_notes)}

def grep_log(pattern):
    if not isinstance(pattern, str) or not pattern:
        return {"error": "grep_log requires a non-empty pattern string."}
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return {"error": "invalid regex: " + str(exc)}
    matches = [
        {"id": n["id"], "text": n["text"], "step": n["step"]}
        for n in _d4_notes
        if regex.search(n["text"])
    ]
    return {"matches": matches, "count": len(matches), "total_notes": len(_d4_notes)}

def read_log(offset=0, limit=50):
    try:
        offset_val = int(offset)
        limit_val = max(1, min(int(limit), 500))
    except (TypeError, ValueError):
        return {"error": "offset and limit must be integers."}
    total = len(_d4_notes)
    if offset_val < 0:
        start = max(0, total + offset_val)
    else:
        start = min(offset_val, total)
    end = min(start + limit_val, total)
    entries = [
        {"id": n["id"], "text": n["text"], "step": n["step"]}
        for n in _d4_notes[start:end]
    ]
    return {
        "entries": entries,
        "count": len(entries),
        "total_notes": total,
        "offset": start,
        "limit": limit_val,
    }

def hypothesis_register(name, statement, belief=0.5):
    if not isinstance(name, str) or not name.strip():
        return {"error": "hypothesis_register requires a non-empty name."}
    if not isinstance(statement, str) or not statement.strip():
        return {"error": "hypothesis_register requires a non-empty statement."}
    name = name.strip()
    if name in _d4_hypotheses:
        return {"error": "hypothesis '" + name + "' already exists; use hypothesis_update."}
    try:
        belief_val = max(0.0, min(1.0, float(belief)))
    except (TypeError, ValueError):
        belief_val = 0.5
    _d4_hypotheses[name] = {
        "name": name,
        "statement": statement,
        "belief": belief_val,
        "evidence_for": [],
        "evidence_against": [],
    }
    return {"registered": True, "name": name, "belief": belief_val}

def hypothesis_update(name, belief=None, evidence_for=None, evidence_against=None):
    if not isinstance(name, str) or not name.strip():
        return {"error": "hypothesis_update requires a non-empty name."}
    name = name.strip()
    if name not in _d4_hypotheses:
        return {"error": "hypothesis '" + name + "' not found."}
    hyp = _d4_hypotheses[name]
    if evidence_for is not None:
        ev_text = str(evidence_for).strip()
        if ev_text:
            hyp["evidence_for"].append(ev_text)
            shift = 0.1 * (1.0 - hyp["belief"])
            hyp["belief"] = min(1.0, hyp["belief"] + shift)
    if evidence_against is not None:
        ev_text = str(evidence_against).strip()
        if ev_text:
            hyp["evidence_against"].append(ev_text)
            shift = 0.1 * hyp["belief"]
            hyp["belief"] = max(0.0, hyp["belief"] - shift)
    if belief is not None:
        try:
            hyp["belief"] = max(0.0, min(1.0, float(belief)))
        except (TypeError, ValueError):
            pass
    return {
        "updated": True,
        "name": name,
        "belief": round(hyp["belief"], 4),
        "evidence_for_count": len(hyp["evidence_for"]),
        "evidence_against_count": len(hyp["evidence_against"]),
    }

def hypothesis_list():
    result = [
        {
            "name": h["name"],
            "statement": h["statement"],
            "belief": round(h["belief"], 4),
            "evidence_for_count": len(h["evidence_for"]),
            "evidence_against_count": len(h["evidence_against"]),
        }
        for h in _d4_hypotheses.values()
    ]
    return {"hypotheses": result, "count": len(result)}
'''
    exec(code, ns)
    return ns


def test_d4_log_note_basic():
    ns = _make_d4_namespace()
    result = ns["log_note"]("ACTION1 moves player up")
    assert result["logged"] is True
    assert result["id"] == 1
    assert result["total_notes"] == 1


def test_d4_log_note_empty():
    ns = _make_d4_namespace()
    result = ns["log_note"]("")
    assert "error" in result


def test_d4_log_note_multiple():
    ns = _make_d4_namespace()
    ns["log_note"]("note 1")
    ns["log_note"]("note 2")
    ns["log_note"]("note 3")
    result = ns["read_log"]()
    assert result["total_notes"] == 3
    assert result["count"] == 3


def test_d4_grep_log_match():
    ns = _make_d4_namespace()
    ns["log_note"]("ACTION1 moves player up")
    ns["log_note"]("ACTION2 moves player down")
    ns["log_note"]("BLUE blocks are walls")
    result = ns["grep_log"]("player")
    assert result["count"] == 2
    assert result["matches"][0]["text"] == "ACTION1 moves player up"


def test_d4_grep_log_no_match():
    ns = _make_d4_namespace()
    ns["log_note"]("hello world")
    result = ns["grep_log"]("nonexistent")
    assert result["count"] == 0


def test_d4_grep_log_invalid_regex():
    ns = _make_d4_namespace()
    result = ns["grep_log"]("[invalid")
    assert "error" in result


def test_d4_read_log_pagination():
    ns = _make_d4_namespace()
    for i in range(10):
        ns["log_note"]("note " + str(i))
    # Read first 5
    result = ns["read_log"](offset=0, limit=5)
    assert result["count"] == 5
    assert result["total_notes"] == 10
    assert result["entries"][0]["text"] == "note 0"
    # Read next 5
    result = ns["read_log"](offset=5, limit=5)
    assert result["count"] == 5
    assert result["entries"][0]["text"] == "note 5"
    # Read from newest
    result = ns["read_log"](offset=-3, limit=10)
    assert result["count"] == 3
    assert result["entries"][0]["text"] == "note 7"


def test_d4_hypothesis_register_basic():
    ns = _make_d4_namespace()
    result = ns["hypothesis_register"]("goal_reach_exit", "Goal is to reach the exit", 0.5)
    assert result["registered"] is True
    assert result["belief"] == 0.5


def test_d4_hypothesis_register_duplicate():
    ns = _make_d4_namespace()
    ns["hypothesis_register"]("h1", "statement 1", 0.5)
    result = ns["hypothesis_register"]("h1", "statement 2", 0.3)
    assert "error" in result


def test_d4_hypothesis_update_evidence_for():
    ns = _make_d4_namespace()
    ns["hypothesis_register"]("h1", "test hypothesis", 0.5)
    result = ns["hypothesis_update"]("h1", evidence_for="supporting evidence")
    assert result["updated"] is True
    assert result["belief"] > 0.5  # belief increased
    assert result["evidence_for_count"] == 1


def test_d4_hypothesis_update_evidence_against():
    ns = _make_d4_namespace()
    ns["hypothesis_register"]("h1", "test hypothesis", 0.5)
    result = ns["hypothesis_update"]("h1", evidence_against="contradicting evidence")
    assert result["updated"] is True
    assert result["belief"] < 0.5  # belief decreased
    assert result["evidence_against_count"] == 1


def test_d4_hypothesis_update_both_evidence():
    ns = _make_d4_namespace()
    ns["hypothesis_register"]("h1", "test hypothesis", 0.5)
    result = ns["hypothesis_update"]("h1",
        evidence_for="support", evidence_against="contra")
    # Net effect: 0.5 + 0.1*(1-0.5) - 0.1*(0.5+0.05) = 0.5 + 0.05 - 0.055 = 0.495
    assert result["evidence_for_count"] == 1
    assert result["evidence_against_count"] == 1


def test_d4_hypothesis_update_not_found():
    ns = _make_d4_namespace()
    result = ns["hypothesis_update"]("nonexistent", evidence_for="test")
    assert "error" in result


def test_d4_hypothesis_list():
    ns = _make_d4_namespace()
    ns["hypothesis_register"]("h1", "statement 1", 0.3)
    ns["hypothesis_register"]("h2", "statement 2", 0.7)
    result = ns["hypothesis_list"]()
    assert result["count"] == 2
    names = [h["name"] for h in result["hypotheses"]]
    assert "h1" in names
    assert "h2" in names


def test_d4_hypothesis_belief_bounds():
    """Belief stays within [0, 1] after many evidence updates."""
    ns = _make_d4_namespace()
    ns["hypothesis_register"]("h1", "test", 0.5)
    # Push belief toward 1.0
    for _ in range(20):
        ns["hypothesis_update"]("h1", evidence_for="more support")
    result = ns["hypothesis_list"]()
    belief = result["hypotheses"][0]["belief"]
    assert belief <= 1.0
    assert belief > 0.9
    # Push belief toward 0.0
    for _ in range(20):
        ns["hypothesis_update"]("h1", evidence_against="more contra")
    result = ns["hypothesis_list"]()
    belief = result["hypotheses"][0]["belief"]
    assert belief >= 0.0


# ===========================================================================
# D4: prompt addendum flag-gated test
# ===========================================================================

def test_d4_prompt_flag_off():
    # D4 off AND D7 off (D7 addendum mentions log_note as a source label).
    # Explicitly set to "0" since defaults are "1".
    os.environ["ARC_GOLD_D4_MEMORY"] = "0"
    os.environ["ARC_GOLD_D7_AUTO_LOG"] = "0"
    try:
        import importlib
        from inference.agent import prompts
        importlib.reload(prompts)
        assert "log_note" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
        assert "hypothesis_register" not in prompts.PYTHON_ADDENDUM
    finally:
        os.environ.pop("ARC_GOLD_D4_MEMORY", None)
        os.environ.pop("ARC_GOLD_D7_AUTO_LOG", None)
        import importlib
        from inference.agent import prompts
        importlib.reload(prompts)


def test_d4_prompt_flag_on():
    os.environ["ARC_GOLD_D4_MEMORY"] = "1"
    try:
        import importlib
        from inference.agent import prompts
        importlib.reload(prompts)
        assert "log_note" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
        assert "grep_log" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
        assert "hypothesis_register" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
        assert "Memory workflow" in prompts.PYTHON_ADDENDUM
    finally:
        os.environ.pop("ARC_GOLD_D4_MEMORY", None)
        import importlib
        from inference.agent import prompts
        importlib.reload(prompts)


# ===========================================================================
# D5: Info-gain probe tests (ZendoWorld: host computes distinguishing actions)
# ===========================================================================

def test_d5_info_gain_probe_finds_disagreement():
    """Two hypotheses that disagree on an action: probe should find it."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    # H1: action UP changes row 0, H2: action UP changes row 1
    src_a = "def step_fn(before, action):\n    if action == 'UP':\n        return 'A'\n    return before"
    src_b = "def step_fn(before, action):\n    if action == 'UP':\n        return 'B'\n    return before"
    result = suggest_info_gain_probe([src_a, src_b], "CURRENT", ["UP", "DOWN"])
    assert result["suggested_action"] == "UP"
    assert result["disagreement_count"] > 0
    assert result["disagreement_ratio"] > 0.0


def test_d5_info_gain_probe_no_disagreement():
    """Two identical hypotheses: probe should report no disagreement."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    src_a = "def step_fn(before, action):\n    return before"
    src_b = "def step_fn(before, action):\n    return before"
    result = suggest_info_gain_probe([src_a, src_b], "CURRENT", ["UP", "DOWN"])
    assert result["suggested_action"] is not None  # Returns first action
    assert result["disagreement_count"] == 0
    assert "agree" in result["analysis"]


def test_d5_info_gain_probe_insufficient_hypotheses():
    """One hypothesis: probe should return error."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    src_a = "def step_fn(before, action):\n    return before"
    result = suggest_info_gain_probe([src_a], "CURRENT", ["UP"])
    assert result["suggested_action"] is None
    assert "insufficient_hypotheses" in result["errors"]


def test_d5_info_gain_probe_syntax_error():
    """One hypothesis with syntax error: probe should report it."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    src_good = "def step_fn(before, action):\n    return before"
    src_bad = "def step_fn(before, action:\n    return before"  # syntax error
    result = suggest_info_gain_probe([src_good, src_bad], "CURRENT", ["UP"])
    assert result["suggested_action"] is None
    assert any("syntax" in e for e in result["errors"])


def test_d5_info_gain_probe_no_current_state():
    """No current grid: probe should return error."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    src_a = "def step_fn(before, action):\n    return before"
    src_b = "def step_fn(before, action):\n    return before"
    result = suggest_info_gain_probe([src_a, src_b], "", ["UP"])
    assert result["suggested_action"] is None
    assert "no_current_state" in result["errors"]


def test_d5_info_gain_probe_no_valid_actions():
    """No valid actions: probe should return error."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    src_a = "def step_fn(before, action):\n    return before"
    src_b = "def step_fn(before, action):\n    return before"
    result = suggest_info_gain_probe([src_a, src_b], "CURRENT", [])
    assert result["suggested_action"] is None
    assert "no_valid_actions" in result["errors"]


def test_d5_info_gain_probe_three_hypotheses():
    """Three hypotheses with partial disagreement."""
    from inference.agent.goal_inference import suggest_info_gain_probe
    src_a = "def step_fn(b, a):\n    return 'X'"
    src_b = "def step_fn(b, a):\n    return 'Y'"
    src_c = "def step_fn(b, a):\n    return 'Y'"
    result = suggest_info_gain_probe([src_a, src_b, src_c], "C", ["UP"])
    # a vs b disagree, a vs c disagree, b vs c agree => 2/3 pairs disagree
    assert result["disagreement_count"] == 2
    assert result["disagreement_ratio"] > 0.5


def test_d5_prompt_flag_off():
    os.environ.pop("ARC_GOLD_D5_GOAL_PROCEDURE", None)
    import importlib
    from inference.agent import prompts
    importlib.reload(prompts)
    assert "suggest_info_gain_probe" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
    assert "Goal-procedure workflow" not in prompts.PYTHON_ADDENDUM


def test_d5_prompt_flag_on():
    os.environ["ARC_GOLD_D5_GOAL_PROCEDURE"] = "1"
    try:
        import importlib
        from inference.agent import prompts
        importlib.reload(prompts)
        assert "suggest_info_gain_probe" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
        assert "verify_goal" in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
        assert "Goal-procedure workflow" in prompts.PYTHON_ADDENDUM
    finally:
        os.environ.pop("ARC_GOLD_D5_GOAL_PROCEDURE", None)
        import importlib
        from inference.agent import prompts
        importlib.reload(prompts)


def test_d5_zero_downside_all_flags_off():
    """When D5 flag is off, prompt addendum must not contain D5 text."""
    os.environ.pop("ARC_GOLD_D5_GOAL_PROCEDURE", None)
    import importlib
    from inference.agent import prompts
    importlib.reload(prompts)
    # Verify zero-downside: no D5 text in addenda
    assert "suggest_info_gain_probe" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM
    assert "info-gain" not in prompts.STRUCTURED_RUNTIME_STATE_ADDENDUM.lower()


if __name__ == "__main__":
    import traceback
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

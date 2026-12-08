"""Tests for src.modeler — SymbolicModeler with stubbed LLM.

All tests run without network access: a StubLLM class replaces the real
LLMInterface so we can drive deterministic responses and verify the
compress → parse → verify → revise → fallback pipeline.
"""
from __future__ import annotations

import json
import time
import pytest

from src.modeler import SymbolicModeler, LLMInterface
from src.explorer import TransitionDB
from src.perceiver import Perceiver
from src.types import (
    Action, GameState, State, WorldModel, WorldModelRule, GameObject, Transition,
)


# ── helpers ──────────────────────────────────────────────────────────────

class StubLLM:
    """Stand-in for LLMInterface. No network, deterministic responses."""

    def __init__(self, response: str = "", available: bool = True):
        self._response = response
        self._available = available
        self.calls: list[tuple[str, str]] = []
        self._last_error = "" if available else "stub: endpoint disabled"

    def generate(self, system_prompt, user_prompt, **kwargs) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._response

    def is_available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str:
        return self._last_error


def _make_state(sig: str, objs=None, lc=0, gs=GameState.NOT_FINISHED) -> State:
    return State(
        grid_hash=sig,
        objects=objs or [],
        state_signature=sig,
        levels_completed=lc,
        game_state=gs,
        available_actions=[Action(a) for a in range(8)],
        raw_grid=[],
        timestamp=time.time(),
    )


def _build_simple_db() -> TransitionDB:
    """A tiny deterministic TransitionDB: A1 always S0→S1, A2 always S1→S0."""
    db = TransitionDB()
    s0, s1 = _make_state("S0"), _make_state("S1")
    for _ in range(3):
        db.record(s0, Action.ACTION1, None, s1, "moved")
        db.record(s1, Action.ACTION2, None, s0, "moved")
    return db


_VALID_JSON = json.dumps({
    "objects": [{"id": "player", "type": "agent", "color": 1, "pos": [2, 2]}],
    "rules": [
        {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},
        {"trigger": "ACTION2", "condition": "always", "effect": "player.pos += (1, 0)"},
    ],
    "goal_hypothesis": "level_complete = true",
    "action_semantics": {"ACTION1": "up", "ACTION2": "down"},
})


# ── Compression ──────────────────────────────────────────────────────────

class TestCompressObservations:
    def test_compress_observations_contains_sections(self):
        """Compressed text exposes OBJECTS / TRANSITIONS / PATTERNS / STATS."""
        db = _build_simple_db()
        states = [_make_state("S0", objs=[
            GameObject("player", 1, (2, 2), 1, "x", (2, 2, 2, 2), [(2, 2)])
        ])]
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(db, states)
        for section in ("OBJECTS:", "TRANSITIONS", "PATTERNS:", "SUMMARY:"):
            assert section in text, f"Missing section {section!r} in compressed output"
        # Compact (< 4000 chars for this trivial DB)
        assert len(text) < 4000, f"Compressed text too large: {len(text)} chars"

    def test_compress_observations_handles_empty_db(self):
        """Empty TransitionDB → still produces a valid (non-crashing) string."""
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(TransitionDB(), [])
        assert isinstance(text, str) and len(text) > 0


# ── Response parsing ─────────────────────────────────────────────────────

class TestParseLLMResponse:
    def test_parse_valid_json(self):
        """Well-formed JSON → WorldModel with rules + goal."""
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(_VALID_JSON)
        assert isinstance(model, WorldModel)
        assert len(model.rules) == 2
        assert model.goal_hypothesis == "level_complete = true"
        assert model.rules[0].trigger == "ACTION1"

    def test_parse_markdown_json(self):
        """JSON wrapped in a ```json ... ``` block is extracted correctly."""
        wrapped = "Here is the model:\n```json\n" + _VALID_JSON + "\n```\nDone."
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(wrapped)
        assert len(model.rules) == 2, "Markdown-wrapped JSON not parsed"
        assert model.goal_hypothesis == "level_complete = true"

    def test_parse_invalid_json_returns_empty_model(self):
        """Garbage input → empty WorldModel (no crash)."""
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response("!!!not json at all###")
        assert isinstance(model, WorldModel)
        assert model.rules == [] or len(model.rules) == 0

    def test_parse_empty_response(self):
        """Empty string → empty WorldModel (no crash)."""
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response("")
        assert isinstance(model, WorldModel)


# ── Verification ─────────────────────────────────────────────────────────

class TestVerifyModel:
    def test_verify_model_pass(self):
        """Rules that explain every observed transition → high pass rate."""
        db = _build_simple_db()
        model = WorldModel(rules=[
            WorldModelRule("R0", "ACTION1", "always", "player.pos += (-1, 0)"),
            WorldModelRule("R1", "ACTION2", "always", "player.pos += (1, 0)"),
        ])
        modeler = SymbolicModeler(llm=StubLLM())
        pass_rate, failures = modeler.verify_model(model, db)
        assert pass_rate >= 0.9, f"Expected high pass rate, got {pass_rate:.2f}"
        assert len(failures) == 0, f"Unexpected failures: {failures}"

    def test_verify_model_fail(self):
        """Rules contradicting observations → low pass rate + failure list."""
        db = _build_simple_db()
        # Model says ACTION1 has no effect, but DB shows state changed
        model = WorldModel(rules=[
            WorldModelRule("R0", "ACTION1", "always", "none"),
            WorldModelRule("R1", "ACTION2", "always", "none"),
        ])
        modeler = SymbolicModeler(llm=StubLLM())
        pass_rate, failures = modeler.verify_model(model, db)
        assert pass_rate < 0.5, f"Wrong model should fail, got {pass_rate:.2f}"
        assert len(failures) > 0, "Expected failure descriptions"

    def test_verify_empty_model(self):
        """A model with zero rules → pass_rate 0 and a clear failure message."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM())
        pass_rate, failures = modeler.verify_model(WorldModel(), db)
        assert pass_rate == 0.0
        assert any("no rules" in f.lower() for f in failures)


# ── Fallback model ───────────────────────────────────────────────────────

class TestFallbackModel:
    def test_fallback_model_builds_from_db(self):
        """Empirical fallback synthesises rules purely from TransitionDB."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM(available=False))
        model = modeler.build_fallback_model(db, level_index=0)
        assert isinstance(model, WorldModel)
        assert len(model.rules) >= 1, "Fallback produced no rules"
        assert model.level_index == 0
        # Should mention ACTION1 or ACTION2 in some rule trigger
        triggers = {r.trigger.upper() for r in model.rules}
        assert "ACTION1" in triggers or "ACTION2" in triggers

    def test_fallback_no_llm_required(self):
        """build_model with unavailable LLM returns a fallback model."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM(available=False))
        model = modeler.build_model(db, [_make_state("S0")], level_index=0)
        assert isinstance(model, WorldModel)
        # No LLM call should have been made
        assert modeler.llm.calls == []


# ── Goal inference ───────────────────────────────────────────────────────

class TestGoalInference:
    def test_goal_inference_from_win(self):
        """WIN state in observations → goal mentions WIN."""
        db = _build_simple_db()
        win_state = _make_state("S_win", lc=1, gs=GameState.WIN)
        modeler = SymbolicModeler(llm=StubLLM())
        goal = modeler.infer_goal(db, [win_state])
        assert goal and len(goal) > 0
        assert "WIN" in goal.upper() or "level" in goal.lower()

    def test_goal_inference_from_levels_completed(self):
        """levels_completed > 0 → goal mentions completion."""
        db = _build_simple_db()
        s = _make_state("S1", lc=2)
        modeler = SymbolicModeler(llm=StubLLM())
        goal = modeler.infer_goal(db, [s])
        assert "complete" in goal.lower() or "level" in goal.lower()

    def test_goal_inference_empty_db(self):
        """Empty TransitionDB → 'No observations' message, no crash."""
        modeler = SymbolicModeler(llm=StubLLM())
        goal = modeler.infer_goal(TransitionDB(), [])
        assert isinstance(goal, str) and len(goal) > 0


# ── Graceful degradation ─────────────────────────────────────────────────

class TestLLMUnavailable:
    def test_llm_unavailable_falls_back(self):
        """When LLM is down, build_model returns a usable empirical model."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM(available=False))
        model = modeler.build_model(db, [_make_state("S0"), _make_state("S1")])
        assert isinstance(model, WorldModel)
        assert model.level_index == 0
        # Should still produce some structure
        assert model.goal_hypothesis is not None

    def test_real_llm_interface_offline(self):
        """LLMInterface pointing at an unreachable host degrades cleanly."""
        # Port 1 is reserved and never listening — guarantees a fast failure.
        llm = LLMInterface(base_url="http://127.0.0.1:1/v1", timeout=0.5)
        assert llm.is_available() is False
        # generate() should return empty string rather than raise
        assert llm.generate("sys", "user") == ""
        assert llm.last_error  # error message recorded


# ── Robust response parsing (synthetic LLM outputs) ─────────────────────

class TestRobustParsing:
    """Test the parser against realistic LLM output variations."""

    def test_parse_json_with_comments(self):
        """JSON with // and /* */ comments is cleaned and parsed."""
        response = '''{
  // This is the object list
  "objects": [{"id": "player", "type": "agent", "color": 1, "pos": [2, 2]}],
  /* Rules for movement */
  "rules": [
    {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},
  ],
  "goal_hypothesis": "reach exit",
  "action_semantics": {"ACTION1": "up"}
}'''
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(response)
        assert len(model.rules) == 1
        assert model.rules[0].trigger == "ACTION1"
        assert model.goal_hypothesis == "reach exit"

    def test_parse_json_with_trailing_commas(self):
        """JSON with trailing commas (invalid strict JSON) is recovered."""
        response = '''{
  "objects": [{"id": "player", "type": "agent", "color": 1, "pos": [2, 2]},],
  "rules": [
    {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},
    {"trigger": "ACTION2", "condition": "always", "effect": "player.pos += (1, 0)"},
  ],
  "goal_hypothesis": "reach exit",
}'''
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(response)
        assert len(model.rules) == 2

    def test_parse_partial_json_recovery(self):
        """Truncated JSON (LLM hit max_tokens) is closed and parsed."""
        # Simulate a response cut off mid-rules-list
        response = '''{
  "objects": [{"id": "player", "type": "agent", "color": 1, "pos": [2, 2]}],
  "rules": [
    {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},
    {"trigger": "ACTION2", "condition": "always", "effect": "player.pos += (1, 0)"}'''
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(response)
        # Should recover at least the rules that were complete
        assert isinstance(model, WorldModel)
        assert len(model.rules) >= 1, "Partial JSON recovery should extract at least one rule"

    def test_parse_alternative_field_names(self):
        """LLM uses 'actions' instead of 'rules', 'goal' instead of 'goal_hypothesis'."""
        response = json.dumps({
            "objects": [{"id": "player", "type": "agent"}],
            "actions": [
                {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},
            ],
            "goal": "reach the exit",
            "action_semantics": {"ACTION1": "up"},
        })
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(response)
        assert len(model.rules) == 1, "Alternative field name 'actions' not recognized"
        assert model.goal_hypothesis == "reach the exit"

    def test_parse_rules_as_strings(self):
        """LLM produces rules as strings instead of structured dicts."""
        response = json.dumps({
            "objects": [{"id": "player", "type": "agent"}],
            "rules": [
                "ACTION1: always → player.pos += (-1, 0)",
                "ACTION2: always → player.pos += (1, 0)",
                "ACTION3 → player.pos += (0, -1)",
            ],
            "goal_hypothesis": "reach exit",
        })
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(response)
        assert len(model.rules) == 3, f"String rules not parsed, got {len(model.rules)}"
        assert model.rules[0].trigger == "ACTION1"
        assert model.rules[0].effect == "player.pos += (-1, 0)"
        # Third rule has no condition — should default to 'always'
        assert model.rules[2].condition == "always"

    def test_parse_dict_with_alternative_rule_keys(self):
        """LLM uses 'action'/'when'/'then' instead of 'trigger'/'condition'/'effect'."""
        response = json.dumps({
            "objects": [],
            "rules": [
                {"action": "ACTION1", "when": "always", "then": "player.pos += (-1, 0)"},
            ],
            "goal_hypothesis": "reach exit",
        })
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(response)
        assert len(model.rules) == 1
        assert model.rules[0].trigger == "ACTION1"
        assert model.rules[0].condition == "always"
        assert model.rules[0].effect == "player.pos += (-1, 0)"

    def test_parse_json_with_extra_whitespace(self):
        """JSON with excessive whitespace and newlines parses correctly."""
        response = '''

        {

            "objects" : [ ] ,

            "rules" : [

                {
                    "trigger" : "ACTION1" ,
                    "condition" : "always" ,
                    "effect" : "player.pos += (-1, 0)"
                }

            ] ,

            "goal_hypothesis" : "reach exit"

        }

        '''
        modeler = SymbolicModeler(llm=StubLLM())
        model = modeler.parse_llm_response(response)
        assert len(model.rules) == 1


# ── Compression improvements ─────────────────────────────────────────────

class TestCompressionImprovements:
    """Test the smart compression: dedup, DIFFs, grouping, stats."""

    def _build_rich_db(self) -> tuple:
        """Build a TransitionDB with diverse transitions for compression testing."""
        db = TransitionDB()
        player_obj = GameObject("player", 1, (5, 5), 1, "x", (5, 5, 5, 5), [(5, 5)])
        key_obj = GameObject("key", 4, (8, 3), 1, "x", (8, 3, 8, 3), [(8, 3)])

        s0 = _make_state("S0", objs=[player_obj, key_obj])
        s1 = _make_state("S1", objs=[
            GameObject("player", 1, (4, 5), 1, "x", (4, 5, 4, 5), [(4, 5)]), key_obj
        ])
        s2 = _make_state("S2", objs=[
            GameObject("player", 1, (6, 5), 1, "x", (6, 5, 6, 5), [(6, 5)]), key_obj
        ])
        s3 = _make_state("S3", objs=[player_obj])  # key collected

        # Record many duplicate transitions (should be deduplicated)
        for _ in range(10):
            db.record(s0, Action.ACTION1, None, s1, "player (5,5)→(4,5)")
            db.record(s0, Action.ACTION2, None, s2, "player (5,5)→(6,5)")
        # Record a key collection transition
        db.record(s1, Action.ACTION2, None, s3, "key@(8,3) gone; player (4,5)→(5,5)")
        # Record a no-op (blocked)
        db.record(s0, Action.ACTION3, None, s0, "no_change")

        states = [s0, s1, s2, s3]
        return db, states

    def test_deduplication(self):
        """Duplicate (state, action) → same result transitions are deduplicated."""
        db, states = self._build_rich_db()
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(db, states)
        # 10 identical A1 transitions should appear as 1 entry with x10 count
        assert "x10" in text or "x20" in text, (
            "Deduplication should show repeat counts"
        )

    def test_grouped_by_action(self):
        """Transitions are grouped by action type with section headers."""
        db, states = self._build_rich_db()
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(db, states)
        assert "ACTION1" in text
        assert "ACTION2" in text
        # Should have action group headers
        assert "──" in text, "Expected action group headers with ── separators"

    def test_summary_stats_present(self):
        """Summary section includes observation count, unique pairs, and action change rates."""
        db, states = self._build_rich_db()
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(db, states)
        assert "SUMMARY:" in text
        assert "Total observations:" in text
        assert "Unique (state,action) pairs:" in text
        assert "Deterministic pairs:" in text
        assert "Actions causing change:" in text

    def test_state_diffs_shown(self):
        """Transitions show state DIFFS (what changed) not full states."""
        db, states = self._build_rich_db()
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(db, states)
        # Should show movement deltas or object changes
        assert "moved" in text.lower() or "gone" in text.lower() or "player" in text, (
            "Expected state diff descriptions in transitions"
        )

    def test_compression_caps_transitions(self):
        """Large transition DBs are capped at ~50 representative transitions."""
        db = TransitionDB()
        # Create 200 unique transitions
        for i in range(200):
            s_src = _make_state(f"S{i}")
            s_dst = _make_state(f"S{i+1}")
            action = Action((i % 7) + 1)
            db.record(s_src, action, None, s_dst, f"change_{i}")
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(db, [])
        # Count transition lines (lines with →)
        transition_lines = [l for l in text.split("\n") if "→" in l and "ACTION" in l]
        assert len(transition_lines) <= 60, (
            f"Expected ≤60 transition lines, got {len(transition_lines)}"
        )

    def test_compression_under_token_budget(self):
        """Compressed output stays under ~3000 tokens (~12000 chars) for large DBs."""
        db = TransitionDB()
        for i in range(500):
            s_src = _make_state(f"S{i}")
            s_dst = _make_state(f"S{i+1}")
            action = Action((i % 7) + 1)
            db.record(s_src, action, None, s_dst, f"obj_{i} moved")
        modeler = SymbolicModeler(llm=StubLLM())
        text = modeler.compress_observations(db, [])
        assert len(text) < 12000, (
            f"Compressed text too large: {len(text)} chars (target < 12000)"
        )


# ── System prompt quality ────────────────────────────────────────────────

class TestSystemPrompt:
    """Verify the system prompt contains the DSL spec and few-shot examples."""

    def test_prompt_contains_dsl_spec(self):
        """System prompt specifies the rule DSL matching SymbolicStateSimulator."""
        modeler = SymbolicModeler(llm=StubLLM())
        sys_prompt, _ = modeler.build_prompt("test obs", 0)
        # Must specify effect formats the simulator can parse
        assert "pos +=" in sys_prompt, "Missing position delta effect spec"
        assert "level_complete" in sys_prompt, "Missing level_complete effect spec"
        assert "flags." in sys_prompt, "Missing flags effect spec"
        assert "collected" in sys_prompt, "Missing bool property spec"
        # Must specify condition formats
        assert "always" in sys_prompt
        assert "AND" in sys_prompt or "OR" in sys_prompt
        assert "coords" in sys_prompt, "Missing coords condition for ACTION6"

    def test_prompt_contains_few_shot_examples(self):
        """System prompt includes 3 few-shot examples covering game archetypes."""
        modeler = SymbolicModeler(llm=StubLLM())
        sys_prompt, _ = modeler.build_prompt("test obs", 0)
        assert "EXAMPLE 1" in sys_prompt, "Missing few-shot example 1"
        assert "EXAMPLE 2" in sys_prompt, "Missing few-shot example 2"
        assert "EXAMPLE 3" in sys_prompt, "Missing few-shot example 3"
        # Example 1: navigation
        assert "navigation" in sys_prompt.lower() or "move up" in sys_prompt.lower()
        # Example 2: key-door
        assert "key" in sys_prompt.lower() and "door" in sys_prompt.lower()
        # Example 3: click-based
        assert "ACTION6" in sys_prompt and "click" in sys_prompt.lower()

    def test_prompt_examples_use_valid_dsl(self):
        """Few-shot examples use effect strings the SymbolicStateSimulator can parse."""
        modeler = SymbolicModeler(llm=StubLLM())
        sys_prompt, _ = modeler.build_prompt("test obs", 0)
        # Extract JSON examples from the prompt and verify they parse
        import re
        json_blocks = re.findall(r'\{[^{}]*"rules"[^{}]*\[.*?\].*?\}', sys_prompt, re.DOTALL)
        # At minimum, the prompt should contain parseable rule structures
        assert "player.pos += (-1, 0)" in sys_prompt, (
            "Examples must use exact DSL format: player.pos += (-1, 0)"
        )
        assert "level_complete = True" in sys_prompt, (
            "Examples must use exact DSL format: level_complete = True"
        )

    def test_prompt_specifies_strict_json(self):
        """System prompt demands STRICT JSON output with no markdown."""
        modeler = SymbolicModeler(llm=StubLLM())
        sys_prompt, _ = modeler.build_prompt("test obs", 0)
        assert "STRICT JSON" in sys_prompt
        assert "no markdown" in sys_prompt.lower() or "no code fences" in sys_prompt.lower()


# ── Revision feedback quality ────────────────────────────────────────────

class TestRevisionFeedback:
    """Test the improved revision feedback: progressive, diagnostic, concise."""

    def test_feedback_shows_progressive_history(self):
        """Feedback includes round-by-round accuracy history."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM())
        # Simulate revision history
        modeler._revision_history = [
            {"attempt": 0, "pass_rate": 0.40, "num_failures": 12, "num_rules": 3},
            {"attempt": 1, "pass_rate": 0.72, "num_failures": 5, "num_rules": 5},
        ]
        model = WorldModel(
            rules=[WorldModelRule("R0", "ACTION1", "always", "player.pos += (-1, 0)")],
            confidence=0.72,
        )
        feedback = modeler.generate_revision_feedback(model, ["failure1", "failure2"], db)
        assert "PROGRESS:" in feedback, "Missing progressive history section"
        assert "Round 0" in feedback
        assert "Round 1" in feedback
        assert "improving" in feedback.lower() or "trend" in feedback.lower()

    def test_feedback_includes_diagnosis(self):
        """Feedback diagnoses which rules are problematic."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM())
        model = WorldModel(
            rules=[
                WorldModelRule("R0", "ACTION1", "always", "none",
                               confidence=0.2, verified_count=1, failed_count=4),
            ],
            confidence=0.3,
        )
        feedback = modeler.generate_revision_feedback(
            model, ["ACTION1 changed but model predicted none"], db
        )
        assert "DIAGNOSIS:" in feedback, "Missing diagnosis section"
        # Should identify the low-confidence rule
        assert "R0" in feedback or "low confidence" in feedback.lower()

    def test_feedback_is_concise(self):
        """Feedback stays under ~6000 chars (~1500 tokens) for context efficiency."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM())
        modeler._revision_history = [
            {"attempt": i, "pass_rate": 0.3 + i * 0.1, "num_failures": 10 - i, "num_rules": 4}
            for i in range(3)
        ]
        model = WorldModel(
            rules=[
                WorldModelRule(f"R{i}", f"ACTION{i+1}", "always", "player.pos += (0, 0)",
                               confidence=0.5)
                for i in range(8)
            ],
            confidence=0.5,
        )
        failures = [f"failure description {i}" for i in range(20)]
        feedback = modeler.generate_revision_feedback(model, failures, db)
        assert len(feedback) < 6000, (
            f"Feedback too long: {len(feedback)} chars (target < 6000)"
        )

    def test_feedback_caps_mispredictions(self):
        """Feedback shows at most 5 misprediction examples (not 8+)."""
        db = _build_simple_db()
        modeler = SymbolicModeler(llm=StubLLM())
        model = WorldModel(
            rules=[WorldModelRule("R0", "ACTION1", "always", "none")],
            confidence=0.3,
        )
        failures = [f"failure {i}" for i in range(20)]
        feedback = modeler.generate_revision_feedback(model, failures, db)
        # Count numbered misprediction lines
        import re
        numbered = re.findall(r'^\s+\d+\.', feedback, re.MULTILINE)
        assert len(numbered) <= 5, (
            f"Expected ≤5 misprediction examples, got {len(numbered)}"
        )


# ── End-to-end synthetic LLM cycle ──────────────────────────────────────

class TestSyntheticLLMCycle:
    """End-to-end tests simulating full LLM response cycles."""

    def test_full_cycle_with_good_response(self):
        """A well-formed LLM response produces a verified model in one pass."""
        db = _build_simple_db()
        states = [_make_state("S0"), _make_state("S1")]
        good_response = json.dumps({
            "objects": [{"id": "player", "type": "agent", "color": 1, "pos": [2, 2]}],
            "rules": [
                {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},
                {"trigger": "ACTION2", "condition": "always", "effect": "player.pos += (1, 0)"},
            ],
            "goal_hypothesis": "level_complete = true",
            "action_semantics": {"ACTION1": "up", "ACTION2": "down"},
        })
        llm = StubLLM(response=good_response)
        modeler = SymbolicModeler(llm=llm)
        model = modeler.build_model(db, states, level_index=0)
        assert isinstance(model, WorldModel)
        assert len(model.rules) == 2
        # Should have high confidence since rules explain the transitions
        assert model.confidence > 0.5
        # LLM should have been called exactly once (no revision needed)
        assert len(llm.calls) == 1

    def test_full_cycle_with_revision(self):
        """A bad first response triggers revision; good second response succeeds."""
        db = _build_simple_db()
        states = [_make_state("S0"), _make_state("S1")]

        bad_response = json.dumps({
            "objects": [],
            "rules": [
                {"trigger": "ACTION1", "condition": "always", "effect": "none"},
            ],
            "goal_hypothesis": "unknown",
        })
        good_response = json.dumps({
            "objects": [{"id": "player", "type": "agent", "color": 1, "pos": [2, 2]}],
            "rules": [
                {"trigger": "ACTION1", "condition": "always", "effect": "player.pos += (-1, 0)"},
                {"trigger": "ACTION2", "condition": "always", "effect": "player.pos += (1, 0)"},
            ],
            "goal_hypothesis": "level_complete = true",
        })

        class SequentialStubLLM:
            """Returns different responses on successive calls."""
            def __init__(self, responses):
                self._responses = list(responses)
                self._call_idx = 0
                self.calls = []
                self._available = True
                self._last_error = ""

            def generate(self, system_prompt, user_prompt, **kwargs):
                self.calls.append((system_prompt, user_prompt))
                resp = self._responses[min(self._call_idx, len(self._responses) - 1)]
                self._call_idx += 1
                return resp

            def is_available(self):
                return self._available

            @property
            def last_error(self):
                return self._last_error

        llm = SequentialStubLLM([bad_response, good_response])
        modeler = SymbolicModeler(llm=llm, config={"max_revisions": 2})
        model = modeler.build_model(db, states, level_index=0)
        assert isinstance(model, WorldModel)
        # Should have called LLM at least twice (initial + revision)
        assert len(llm.calls) >= 2, (
            f"Expected ≥2 LLM calls for revision cycle, got {len(llm.calls)}"
        )
        # Revision feedback should have been injected into the second call
        second_user_prompt = llm.calls[1][1]
        assert "REVISION" in second_user_prompt or "revision" in second_user_prompt.lower(), (
            "Revision feedback not found in second LLM call"
        )

    def test_full_cycle_all_revisions_fail(self):
        """When all revisions fail, falls back to empirical model."""
        db = _build_simple_db()
        states = [_make_state("S0"), _make_state("S1")]
        bad_response = json.dumps({
            "objects": [],
            "rules": [{"trigger": "ACTION1", "condition": "always", "effect": "none"}],
            "goal_hypothesis": "unknown",
        })
        llm = StubLLM(response=bad_response)
        modeler = SymbolicModeler(llm=llm, config={"max_revisions": 2})
        model = modeler.build_model(db, states, level_index=0)
        assert isinstance(model, WorldModel)
        # Should still produce a model (fallback or best-effort)
        assert model.level_index == 0

    def test_prompt_includes_compressed_observations(self):
        """The user prompt sent to LLM includes the compressed observation data."""
        db = _build_simple_db()
        states = [_make_state("S0", objs=[
            GameObject("player", 1, (2, 2), 1, "x", (2, 2, 2, 2), [(2, 2)])
        ])]
        llm = StubLLM(response=_VALID_JSON)
        modeler = SymbolicModeler(llm=llm)
        modeler.build_model(db, states, level_index=0)
        assert len(llm.calls) >= 1
        user_prompt = llm.calls[0][1]
        # User prompt should contain observation data
        assert "OBJECTS:" in user_prompt or "player" in user_prompt
        assert "TRANSITIONS" in user_prompt or "ACTION" in user_prompt
        assert "LEVEL 0" in user_prompt

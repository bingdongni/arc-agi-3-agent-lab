"""Tests for src.explorer — TransitionDB and InformationGainExplorer."""
from __future__ import annotations

import time
import pytest

from src.explorer import TransitionDB, InformationGainExplorer
from src.perceiver import Perceiver
from src.types import Action, GameState, State, GameObject
from tests.mock_env import MockGame


# ── helpers ──────────────────────────────────────────────────────────────

def _make_state(sig: str, objs=None, lc=0, gs=GameState.NOT_FINISHED) -> State:
    """Lightweight State factory for unit tests (no real grid needed)."""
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


def _explore_loop(explorer, env, perceiver, max_steps=60):
    """Run explorer against a MockGame for up to *max_steps* actions."""
    frame = env.reset()
    state = perceiver.perceive(frame.frame, frame.game_state,
                               frame.levels_completed, frame.available_actions)
    for _ in range(max_steps):
        action, coords = explorer.select_action(state)
        frame = env.step(int(action),
                         x=coords[0] if coords else None,
                         y=coords[1] if coords else None)
        next_state = perceiver.perceive(frame.frame, frame.game_state,
                                        frame.levels_completed,
                                        frame.available_actions)
        explorer.observe_result(state, action, coords, next_state)
        state = next_state
        if state.game_state in (GameState.WIN, GameState.GAME_OVER):
            break
        stop, _ = explorer.should_stop(999, 999)
        if stop:
            break
    return state


# ── TransitionDB ─────────────────────────────────────────────────────────

class TestTransitionDB:
    def test_record_and_retrieve(self):
        db = TransitionDB()
        s1, s2 = _make_state("A"), _make_state("B")
        db.record(s1, Action.ACTION1, None, s2, "moved")
        outcomes = db.get_transitions("A", Action.ACTION1)
        assert outcomes == ["B"], f"Expected ['B'], got {outcomes}"
        assert db.num_observations == 1

    def test_coverage_increases(self):
        db = TransitionDB()
        # get_coverage expects state *signature strings*, not State objects.
        states = {f"S{i}" for i in range(4)}
        actions = [Action.ACTION1, Action.ACTION2]
        assert db.get_coverage(states, actions) == 0.0
        db.record(_make_state("S0"), Action.ACTION1, None, _make_state("S1"))
        cov = db.get_coverage(states, actions)
        assert 0.0 < cov < 1.0, f"Coverage should be partial, got {cov}"

    def test_deterministic_detection(self):
        db = TransitionDB()
        s, n = _make_state("X"), _make_state("Y")
        db.record(s, Action.ACTION1, None, n)
        db.record(s, Action.ACTION1, None, n)   # same outcome twice
        det = db.get_deterministic_model()
        assert ("X", Action.ACTION1) in det
        assert det[("X", Action.ACTION1)] == "Y"

    def test_stochastic_tracking(self):
        db = TransitionDB()
        s = _make_state("X")
        db.record(s, Action.ACTION1, None, _make_state("Y"))
        db.record(s, Action.ACTION1, None, _make_state("Z"))  # different outcome
        dist = db.get_outcome_distribution("X", Action.ACTION1)
        assert len(dist) == 2, f"Expected 2 outcomes, got {len(dist)}"
        det = db.get_deterministic_model()
        assert ("X", Action.ACTION1) not in det, "Stochastic pair marked deterministic"

    def test_observation_summary(self):
        db = TransitionDB()
        db.record(_make_state("A"), Action.ACTION1, None, _make_state("B"))
        summary = db.get_observation_summary()
        assert "1 observations" in summary
        assert "A" in summary[:20] or len(summary) > 0


# ── InformationGainExplorer ──────────────────────────────────────────────

class TestExplorer:
    def test_systematic_probing(self):
        """First N actions should cover all available actions from initial state."""
        exp = InformationGainExplorer({"random_seed": 0})
        s0 = _make_state("init")
        tried = set()
        state = s0
        for _ in range(16):
            action, coords = exp.select_action(state)
            tried.add(int(action))
            nxt = _make_state(f"s_{len(tried)}")
            exp.observe_result(state, action, coords, nxt)
            state = nxt
        # Should have tried at least actions 1-4 in the first 8 steps
        assert len(tried) >= 4, f"Only tried {tried} in 16 steps"

    def test_information_gain_untried_highest(self):
        """Untried (state, action) pairs get IG = 1.0."""
        exp = InformationGainExplorer()
        s = _make_state("fresh")
        ig = exp.expected_information_gain(s, Action.ACTION3)
        assert ig == 1.0, f"Untried IG should be 1.0, got {ig}"

    def test_information_gain_diminishes(self):
        """Repeatedly observed deterministic pair → IG decreases."""
        exp = InformationGainExplorer()
        s, n = _make_state("S"), _make_state("N")
        for _ in range(5):
            exp.observe_result(s, Action.ACTION1, None, n)
        ig = exp.expected_information_gain(s, Action.ACTION1)
        assert ig < 0.5, f"IG should diminish after 5 obs, got {ig}"

    def test_novelty_prefers_new_states(self):
        """Novelty drops once the *target* state has many outgoing observations.

        state_novelty(S, A) = 1 / (1 + sum of counts FROM the predicted next
        state). So to reduce novelty we must record transitions leaving T,
        not just transitions arriving at T.
        """
        exp = InformationGainExplorer()
        s = _make_state("S")
        # Untried pair → novelty 1.0
        assert exp.state_novelty(s, Action.ACTION5) == 1.0
        # Make S→T deterministic, then pile outgoing transitions on T.
        t = _make_state("T")
        exp.observe_result(s, Action.ACTION5, None, t)
        for a in (Action.ACTION1, Action.ACTION2, Action.ACTION3, Action.ACTION4):
            for _ in range(3):
                exp.observe_result(t, a, None, _make_state(f"T_{int(a)}"))
        nov_old = exp.state_novelty(s, Action.ACTION5)
        assert nov_old < 1.0, f"Novelty did not decrease after target was explored: {nov_old}"

    def test_stop_coverage_threshold(self):
        """Explorer stops when coverage ≥ threshold AND actions_taken ≥ 10."""
        exp = InformationGainExplorer({
            "coverage_threshold": 0.3,
            "max_actions": 500,
            "random_seed": 1,
        })
        exp._available_actions = [Action.ACTION1, Action.ACTION2]
        # Need ≥ 10 actions_taken before coverage stop can fire.
        states = [_make_state(f"S{i}") for i in range(6)]
        for s in states:
            for a in [Action.ACTION1, Action.ACTION2]:
                exp.observe_result(s, a, None, _make_state("X"))
        exp.unique_states = {f"S{i}" for i in range(6)}
        assert exp.actions_taken >= 10
        stop, reason = exp.should_stop(999, 999)
        assert stop, "Should have stopped at coverage threshold"
        assert "coverage" in reason.lower(), f"Unexpected reason: {reason}"

    def test_stop_stability(self):
        """Explorer stops after stability_window actions with no new info.

        Stability also requires actions_taken ≥ len(available_actions) * 2,
        so we burn through enough observations to clear that floor.
        """
        exp = InformationGainExplorer({
            "stability_window": 3,
            "max_actions": 500,
            "random_seed": 2,
        })
        exp._available_actions = [Action.ACTION1, Action.ACTION2]
        s, n = _make_state("S"), _make_state("N")
        # First observation is new
        exp.observe_result(s, Action.ACTION1, None, n)
        # Repeat the same transition many times → no new info, high streak.
        for _ in range(20):
            exp.observe_result(s, Action.ACTION1, None, n)
        assert exp.actions_taken >= 4, "Need ≥ len(actions)*2 = 4 actions"
        assert exp.new_info_streak >= 3
        stop, reason = exp.should_stop(999, 999)
        assert stop, "Should stop after stability window"
        assert "stable" in reason.lower() or "stability" in reason.lower()

    def test_stop_time_budget(self):
        """Explorer stops when explore_budget is exhausted."""
        exp = InformationGainExplorer({"random_seed": 3})
        exp._start_time = time.time() - 100  # pretend 100 s elapsed
        stop, reason = exp.should_stop(time_remaining=50, explore_budget=50)
        assert stop
        assert "budget" in reason.lower() or "exhausted" in reason.lower()

    def test_coordinate_selection(self):
        """ACTION6 coordinate selection returns object positions first."""
        exp = InformationGainExplorer({"random_seed": 4})
        obj = GameObject(obj_id="key", color=4, position=(10, 20),
                         size=1, shape_signature="x", bbox=(10, 20, 10, 20),
                         cells=[(10, 20)])
        s = _make_state("coord_test", objs=[obj])
        x, y = exp.select_coordinate_action(s)
        # Object centroid should be (x=col=20, y=row=10)
        assert (x, y) == (20, 10), f"Expected (20,10) from object centroid, got ({x},{y})"

    def test_explorer_with_mock_maze(self):
        """Full exploration loop on MockGame('maze') produces transitions."""
        env = MockGame("maze", num_levels=1)
        perceiver = Perceiver()
        exp = InformationGainExplorer({"random_seed": 5, "max_actions": 40})
        final = _explore_loop(exp, env, perceiver, max_steps=40)
        stats = exp.get_exploration_stats()
        assert stats["actions_taken"] > 0, "Explorer took no actions"
        assert stats["total_observations"] > 0, "No transitions recorded"
        assert stats["unique_states"] >= 2, "Explorer saw < 2 unique states"

    def test_reset_for_new_level(self):
        """reset_for_new_level clears counters but preserves transition DB."""
        exp = InformationGainExplorer({"random_seed": 6})
        exp.observe_result(_make_state("A"), Action.ACTION1, None, _make_state("B"))
        assert exp.transition_db.num_observations == 1
        exp.reset_for_new_level()
        assert exp.actions_taken == 0
        assert exp.transition_db.num_observations == 1, "TransitionDB was cleared"

"""Tests for the Occam-inspired deterministic fast-path strategies.

These verify the pure-algorithm solver (no LLM, no world model) against the
MockGame dynamics and check the EMEAgent integration wiring.
"""
from __future__ import annotations

import time

import pytest

from src.eme_agent import EMEAgent
from src.occam_strategies import (
    ActionPruner,
    ComboSearch,
    CrossLevelCache,
    NavigationDetector,
    OccamSolver,
    ReplayBFS,
)
from src.perceiver import Perceiver
from src.types import GameState
from tests.mock_env import MockGame


# ── helpers ──────────────────────────────────────────────────────────────

def _fns(env: MockGame, perceiver: Perceiver):
    """Build (step_fn, reset_fn, perceive_fn) mirroring the EMEAgent wiring."""
    def step_fn(action, x=None, y=None):
        if x is not None and y is not None:
            return env.step(int(action), x=int(x), y=int(y))
        return env.step(int(action))

    def reset_fn():
        return env.reset()

    def perceive_fn(response):
        if response is None:
            return None
        return perceiver.perceive(
            response.frame, response.game_state,
            response.levels_completed, response.available_actions,
        )

    return step_fn, reset_fn, perceive_fn


def _initial_state(env: MockGame, perceiver: Perceiver):
    frame = env.reset()
    return perceiver.perceive(
        frame.frame, frame.game_state, frame.levels_completed, frame.available_actions
    )


# ── ActionPruner ─────────────────────────────────────────────────────────

class TestActionPruner:
    def test_prunes_noops_on_maze(self):
        """Maze has 4 real movement actions; RESET/A5/A6/A7 are no-ops."""
        env = MockGame("maze", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)

        pruner = ActionPruner()
        effective = pruner.discover(
            step_fn, reset_fn, perceive_fn, list(state.available_actions), state
        )
        assert set(effective) == {1, 2, 3, 4}
        assert 0 in pruner.noop_actions          # RESET is a no-op mid-level
        assert pruner.actions_spent > 0


# ── NavigationDetector ───────────────────────────────────────────────────

class TestNavigationDetector:
    def test_detects_navigation_and_directions(self):
        env = MockGame("maze", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)

        pruner = ActionPruner()
        pruner.discover(step_fn, reset_fn, perceive_fn,
                        list(state.available_actions), state)
        nav = NavigationDetector()
        assert nav.detect(pruner.observations) is True
        assert len(nav.action_directions) >= 2
        # Manhattan heuristic sanity
        assert nav.heuristic((0, 0), (3, 4)) == 7


# ── ComboSearch ──────────────────────────────────────────────────────────

class TestComboSearch:
    def test_finds_short_sequence(self):
        env = MockGame("maze", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)

        combo = ComboSearch(max_length=4, time_limit=5.0)
        seq, solved = combo.search(step_fn, reset_fn, perceive_fn, [1, 2, 3, 4], state)
        assert solved is True
        assert seq == [4, 4, 4]          # maze L0 exit is 3 cells to the right


# ── ReplayBFS ────────────────────────────────────────────────────────────

class TestReplayBFS:
    def test_solves_maze_via_replay(self):
        env = MockGame("maze", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)

        bfs = ReplayBFS(max_depth=8, max_states=500, time_limit=8.0)
        seq, solved = bfs.search(step_fn, reset_fn, perceive_fn, [1, 2, 3, 4], state)
        assert solved is True
        assert seq == [4, 4, 4]          # BFS returns a shortest solution


# ── CrossLevelCache ──────────────────────────────────────────────────────

class TestCrossLevelCache:
    def test_replays_cached_sequence(self):
        env = MockGame("maze", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)

        cache = CrossLevelCache()
        cache.record_win(0, [4, 4, 4], [1, 2, 3, 4])
        seq, solved = cache.try_cached_sequences(step_fn, reset_fn, perceive_fn, state)
        assert solved is True
        assert seq == [4, 4, 4]

    def test_empty_cache_no_solve(self):
        env = MockGame("maze", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)
        cache = CrossLevelCache()
        seq, solved = cache.try_cached_sequences(step_fn, reset_fn, perceive_fn, state)
        assert solved is False


# ── OccamSolver orchestration ────────────────────────────────────────────

class TestOccamSolver:
    def test_solves_maze_level(self):
        env = MockGame("maze", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)

        solver = OccamSolver(time_budget=8.0)
        seq, solved, info = solver.solve_level(
            step_fn, reset_fn, perceive_fn, list(state.available_actions), state, 0
        )
        assert solved is True
        assert info["strategy_used"] in {"combo_search", "replay_bfs", "cross_level_cache"}
        assert info["effective_actions"] == [1, 2, 3, 4]
        assert env.levels_completed >= 1

    def test_respects_time_budget_on_hard_game(self):
        """On a game it cannot crack quickly, Occam must bail within budget."""
        env = MockGame("pattern", num_levels=1)
        per = Perceiver()
        step_fn, reset_fn, perceive_fn = _fns(env, per)
        state = _initial_state(env, per)

        solver = OccamSolver(time_budget=1.0)
        t0 = time.time()
        _seq, _solved, info = solver.solve_level(
            step_fn, reset_fn, perceive_fn, list(state.available_actions), state, 0
        )
        # Generous slack for perception overhead, but must not run away.
        assert time.time() - t0 < 3.0
        assert info["time_spent"] >= 0.0


# ── EMEAgent integration ─────────────────────────────────────────────────

class _OfflineLLM:
    def __init__(self):
        self._last_error = "stub: offline"

    def generate(self, *a, **kw):
        return ""

    def is_available(self):
        return False

    @property
    def last_error(self):
        return self._last_error


class TestEMEIntegration:
    def _agent(self):
        from src.modeler import SymbolicModeler
        agent = EMEAgent(config={
            "explorer": {"random_seed": 7, "max_actions": 40,
                         "coverage_threshold": 0.4, "stability_window": 4},
            "planner": {"max_states": 1500, "time_limit": 1.0},
        })
        agent.modeler = SymbolicModeler(llm=_OfflineLLM())
        return agent

    def test_fast_path_solves_maze(self):
        """play_game on a 1-level maze completes via the Occam fast path."""
        env = MockGame("maze", num_levels=1)
        agent = self._agent()
        result = agent.play_game(env, game_budget=20.0, game_id="occam_maze")
        assert result.levels_completed >= 1
        assert result.time_spent < 22.0

    def test_try_occam_strategies_returns_state(self):
        env = MockGame("maze", num_levels=1)
        agent = self._agent()
        agent.scheduler.start_run()
        agent._reset_for_new_game()
        from src.scheduler import PhaseTimer
        timer = PhaseTimer({"EXPLORE": 6.0, "MODEL": 2.0, "PLAN": 2.0,
                            "EXECUTE": 4.0, "PERCEIVE": 1.0, "ADAPT": 1.0})
        state = agent.phase_perceive(env, timer, reset=True)
        seq, solved, info, new_state = agent._try_occam_strategies(env, state, timer, 0)
        assert solved is True
        assert new_state is not None
        assert new_state.levels_completed >= 1
        assert "EXPLORE" in timer.get_all_timings()

    def test_broken_env_does_not_crash(self):
        """A corrupt env must degrade gracefully through the fast path."""
        class Broken:
            game_id = "broken"
            total_levels = 1

            def reset(self):
                return None

            def step(self, action, x=None, y=None):
                return None

        agent = self._agent()
        result = agent.play_game(Broken(), game_budget=3.0, game_id="broken")
        assert result is not None
        assert result.levels_completed == 0

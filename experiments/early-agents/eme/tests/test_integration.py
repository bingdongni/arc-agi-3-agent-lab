"""End-to-end integration tests for the EME pipeline.

These tests wire multiple modules together (Perceiver + Explorer + Modeler +
Planner + Executor + Agent) and run them against MockGame instances. They
verify the pipeline as a whole — not the internals of any single module.

All tests are CPU-only, network-free, and target a total runtime under 30 s.
The LLM is replaced with an offline stub so the modeler always falls back to
empirical rule synthesis.
"""
from __future__ import annotations

import time
import pytest

from src.eme_agent import EMEAgent
from src.executor import PlanExecutor
from src.explorer import InformationGainExplorer, TransitionDB
from src.modeler import SymbolicModeler
from src.perceiver import Perceiver
from src.planner import SymbolicPlanner, SymbolicStateSimulator
from src.scheduler import BudgetAllocator, PhaseTimer
from src.types import (
    Action, GameState, PlanStep, State, WorldModel, WorldModelRule,
)
from tests.mock_env import MockGame


# ── stubs / helpers ──────────────────────────────────────────────────────

class _OfflineLLM:
    """LLM stub that always reports unavailable → forces empirical fallback."""
    def __init__(self):
        self.calls = []
        self._last_error = "stub: offline"

    def generate(self, *a, **kw):
        self.calls.append((a, kw))
        return ""

    def is_available(self):
        return False

    @property
    def last_error(self):
        return self._last_error


def _make_agent(budget_overrides=None) -> EMEAgent:
    """EMEAgent with offline LLM and small budgets for fast tests."""
    cfg = {
        "explorer": {"random_seed": 7, "max_actions": 40,
                     "coverage_threshold": 0.4, "stability_window": 4},
        "executor": {"max_actions_per_level": 80, "max_noops": 6},
        "planner": {"max_states": 1500, "time_limit": 1.0},
        "fallback_max_actions": 150,
        **(budget_overrides or {}),
    }
    agent = EMEAgent(config=cfg)
    agent.modeler = SymbolicModeler(llm=_OfflineLLM())
    return agent


def _step_fn_for(env: MockGame):
    """Build a step_fn(action_int, coords) compatible with PlanExecutor."""
    def step_fn(action: int, coords):
        if coords is not None and action == int(Action.ACTION6):
            x, y = coords
            return env.step(int(action), x=int(x), y=int(y))
        return env.step(int(action))
    return step_fn


# ── 1. Full pipeline on maze ─────────────────────────────────────────────

class TestFullPipeline:
    def test_full_pipeline_maze(self):
        """EMEAgent plays MockGame('maze', num_levels=1) → completes ≥ 1 level."""
        env = MockGame("maze", num_levels=1)
        agent = _make_agent()
        result = agent.play_game(env, game_budget=20.0, game_id="maze_test")
        assert result is not None
        assert result.levels_completed >= 1, \
            f"Agent failed to solve a 1-level maze; result={result}"
        assert result.time_spent < 22.0, "Agent overran its budget"

    def test_full_pipeline_key_door(self):
        """EMEAgent on key_door: exploration discovers ACTION6, model is built."""
        env = MockGame("key_door", num_levels=1)
        agent = _make_agent()
        result = agent.play_game(env, game_budget=12.0, game_id="kd_test")
        assert result is not None
        # Even if the level isn't solved, the agent must have produced a result
        # with sensible phase timings.
        assert "EXPLORE" in result.phase_timings
        assert result.time_spent < 14.0

    def test_full_pipeline_does_not_crash_on_pattern(self):
        """Pattern game exercises colour-sequence rules — must not crash."""
        env = MockGame("pattern", num_levels=1)
        agent = _make_agent()
        result = agent.play_game(env, game_budget=8.0, game_id="pat_test")
        assert result is not None
        assert result.game_id == "pat_test"


# ── 2. Executor with a hand-built plan ───────────────────────────────────

class TestExecutorIntegration:
    def test_executor_with_known_good_plan(self):
        """PlanExecutor walks a 3-step ACTION4 plan to the maze exit."""
        env = MockGame("maze", num_levels=1)
        frame = env.reset()
        perceiver = Perceiver()
        state = perceiver.perceive(frame.frame, frame.game_state,
                                   frame.levels_completed, frame.available_actions)
        # Maze L0: player at (2,2), exit at (2,5) → 3× ACTION4 (right).
        plan = [PlanStep(action=Action.ACTION4) for _ in range(3)]
        executor = PlanExecutor(perceiver, config={"max_actions_per_level": 20})
        success, final_state, used, info = executor.execute_plan(
            plan, _step_fn_for(env), state
        )
        assert success, f"Executor failed on a known-good plan: info={info}"
        assert used == 3, f"Expected 3 actions, used {used}"
        assert final_state.levels_completed >= 1
        assert info == "level_complete"

    def test_executor_detects_stuck(self):
        """Repeated ACTION1 into a wall → executor reports stuck/noop."""
        env = MockGame("maze", num_levels=1)
        frame = env.reset()
        perceiver = Perceiver()
        state = perceiver.perceive(frame.frame, frame.game_state,
                                   frame.levels_completed, frame.available_actions)
        # ACTION1 = up; player at (2,2) → row 1 is open, but row 0 hits the
        # boundary and becomes a no-op. Spam enough ups to trigger noop_streak.
        plan = [PlanStep(action=Action.ACTION1) for _ in range(10)]
        executor = PlanExecutor(perceiver, config={"max_noops": 3,
                                                    "max_actions_per_level": 20})
        success, _, _, info = executor.execute_plan(plan, _step_fn_for(env), state)
        assert not success
        assert "stuck" in info or "noop" in info or "plan_exhausted" in info


# ── 3. Explorer → Modeler chain ──────────────────────────────────────────

class TestExploreThenModel:
    def test_explorer_then_modeler(self):
        """Exploring MockGame produces a TransitionDB the modeler can consume."""
        env = MockGame("maze", num_levels=1)
        perceiver = Perceiver()
        explorer = InformationGainExplorer({"random_seed": 11, "max_actions": 25})
        frame = env.reset()
        state = perceiver.perceive(frame.frame, frame.game_state,
                                   frame.levels_completed, frame.available_actions)
        states_seen = [state]
        for _ in range(25):
            action, coords = explorer.select_action(state)
            frame = env.step(int(action),
                             x=coords[0] if coords else None,
                             y=coords[1] if coords else None)
            nxt = perceiver.perceive(frame.frame, frame.game_state,
                                     frame.levels_completed, frame.available_actions)
            explorer.observe_result(state, action, coords, nxt)
            states_seen.append(nxt)
            state = nxt
            if state.game_state in (GameState.WIN, GameState.GAME_OVER):
                break

        tdb = explorer.get_transition_db()
        assert tdb.num_observations > 0, "Explorer recorded nothing"

        modeler = SymbolicModeler(llm=_OfflineLLM())
        model = modeler.build_model(tdb, states_seen, level_index=0)
        assert isinstance(model, WorldModel)
        assert len(model.rules) >= 1, "Fallback model produced no rules"
        assert model.goal_hypothesis, "Fallback model has no goal hypothesis"


# ── 4. Planner on a hand-built model ─────────────────────────────────────

class TestPlannerIntegration:
    def test_planner_on_model(self):
        """A synthetic model with a level_complete rule yields a non-empty plan."""
        env = MockGame("maze", num_levels=1)
        frame = env.reset()
        perceiver = Perceiver()
        state = perceiver.perceive(frame.frame, frame.game_state,
                                   frame.levels_completed, frame.available_actions)
        model = WorldModel(
            objects=[{"id": "player", "type": "agent", "kind": "player"}],
            rules=[
                WorldModelRule("R0", "ACTION4", "always", "player.pos += (0, 1)"),
                WorldModelRule("R1", "ACTION4", "player.pos == (2, 5)",
                               "level_complete = True"),
            ],
            goal_hypothesis="level_complete = true",
            confidence=1.0,
        )
        planner = SymbolicPlanner({"max_states": 1000, "time_limit": 2.0})
        plan = planner.plan(model, state)
        assert isinstance(plan, list)
        # Either BFS found a plan, or the planner returned [] gracefully.
        # On this trivial model we expect ≥ 1 step.
        assert len(plan) >= 1, "Planner returned empty plan on a solvable model"
        assert all(isinstance(s, PlanStep) for s in plan)


# ── 5. Budget enforcement ────────────────────────────────────────────────

class TestBudgetEnforcement:
    def test_phase_budget_enforced(self):
        """A tiny EXPLORE budget caps the time spent in that phase."""
        env = MockGame("maze", num_levels=1)
        agent = _make_agent()
        # Build a phase timer with a very small EXPLORE budget.
        timer = PhaseTimer({"PERCEIVE": 1.0, "EXPLORE": 0.3,
                            "MODEL": 1.0, "PLAN": 1.0,
                            "EXECUTE": 1.0, "ADAPT": 0.5})
        agent.scheduler.start_run()
        agent._reset_for_new_game()
        state = agent.phase_perceive(env, timer, reset=True)
        assert state is not None
        t0 = time.time()
        _, _, stats = agent.phase_explore(env, state, timer)
        elapsed = time.time() - t0
        # Allow generous slack (1 s) for the perception overhead per action.
        assert elapsed < 1.5, f"EXPLORE phase overran its budget: {elapsed:.2f}s"
        assert stats.get("actions_taken", 0) >= 0

    def test_game_budget_enforced(self):
        """play_game respects its game_budget and returns within ~budget+ε."""
        env = MockGame("maze", num_levels=3)   # 3 levels — won't finish in 3 s
        agent = _make_agent()
        t0 = time.time()
        result = agent.play_game(env, game_budget=3.0, game_id="budget_test")
        elapsed = time.time() - t0
        assert elapsed < 6.0, f"play_game ignored budget: ran {elapsed:.2f}s"
        assert result is not None


# ── 6. Graceful degradation ──────────────────────────────────────────────

class _BrokenEnv:
    """Env that returns garbage frames after the first reset."""
    game_id = "broken"
    total_levels = 1

    def __init__(self):
        self._calls = 0

    def reset(self):
        self._calls += 1
        # Return None — the agent's parse_frame_response must handle it.
        return None

    def step(self, action, x=None, y=None):
        self._calls += 1
        return None


class TestGracefulDegradation:
    def test_graceful_degradation_broken_env(self):
        """A corrupt env → agent returns a partial GameResult, never raises."""
        agent = _make_agent()
        env = _BrokenEnv()
        result = agent.play_game(env, game_budget=3.0, game_id="broken")
        assert result is not None
        assert result.game_id == "broken"
        assert result.levels_completed == 0
        assert result.time_spent < 5.0


# ── 7. Cross-level reuse ─────────────────────────────────────────────────

class TestCrossLevelReuse:
    def test_model_reused_across_levels(self):
        """A confident world model is preserved by phase_adapt for the next level."""
        agent = _make_agent()
        timer = PhaseTimer({"ADAPT": 5.0, "EXPLORE": 5.0})
        from src.types import GameResult
        partial = GameResult(game_id="reuse", levels_completed=1)
        wm = WorldModel(
            rules=[WorldModelRule("R0", "ACTION4", "always", "player.pos += (0, 1)")],
            goal_hypothesis="reach exit",
            confidence=0.9,
            is_verified=True,
        )
        info = agent.phase_adapt(partial, wm, timer)
        assert info["reuse_model"] is True, "Confident model should be reused"
        assert info["model_confidence"] == 0.9
        assert info["goal_hypothesis"] == "reach exit"
        # EXPLORE budget should have been halved for the next level
        assert timer.budgets["EXPLORE"] < 5.0

    def test_low_confidence_model_not_reused(self):
        """A weak model is flagged as not-reusable so the agent re-explores."""
        agent = _make_agent()
        timer = PhaseTimer({"ADAPT": 5.0, "EXPLORE": 5.0})
        from src.types import GameResult
        partial = GameResult(game_id="weak", levels_completed=0)
        wm = WorldModel(rules=[], confidence=0.1, is_verified=False)
        info = agent.phase_adapt(partial, wm, timer)
        assert info["reuse_model"] is False
        assert timer.budgets["EXPLORE"] == 5.0  # unchanged

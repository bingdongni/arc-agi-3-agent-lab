"""Tests for src.scheduler — BudgetAllocator, PhaseTimer, scoring helpers."""
from __future__ import annotations

import time
import pytest

from src.scheduler import (
    BudgetAllocator, PhaseTimer, level_score, game_score,
)
from src.types import GameResult, GameState, Phase
from src.config import (
    SOFT_TIMEOUT, NUM_GAMES, SCHEDULER_MIN_GAME_BUDGET,
    SCHEDULER_MAX_GAME_BUDGET, SCHEDULER_ABANDON_STALL_ACTIONS,
)


# ── BudgetAllocator ──────────────────────────────────────────────────────

class TestBudgetAllocator:
    def test_initial_budget_allocation(self):
        """First game gets roughly SOFT_TIMEOUT / NUM_GAMES ≈ 4.6 min."""
        sched = BudgetAllocator()
        sched.start_run()
        budget = sched.get_game_budget()
        expected = SOFT_TIMEOUT / NUM_GAMES          # ≈ 278 s
        assert abs(budget - expected) < 30, \
            f"Initial budget {budget:.0f}s far from expected {expected:.0f}s"
        assert SCHEDULER_MIN_GAME_BUDGET <= budget <= SCHEDULER_MAX_GAME_BUDGET

    def test_adaptive_budget_fast_games(self):
        """Games that finish quickly boost the budget for later games."""
        sched = BudgetAllocator()
        sched.start_run()
        base = sched.get_game_budget()
        # Record several fast finishes (< 60 % of reference allocation)
        ref = sched.TOTAL_BUDGET / sched.NUM_GAMES
        for _ in range(5):
            sched.record_game_result(
                GameResult(game_id="fast", time_spent=ref * 0.3,
                           levels_completed=1, total_levels=1)
            )
        boosted = sched.get_game_budget()
        assert boosted >= base, \
            f"Budget should not shrink after fast games: {boosted} < {base}"

    def test_abandonment_stall(self):
        """50 actions without progress → abandon."""
        sched = BudgetAllocator()
        sched.start_run()
        sched.begin_game(0)
        for _ in range(SCHEDULER_ABANDON_STALL_ACTIONS):
            sched.report_action(made_progress=False)
        abandon, reason = sched.should_abandon_game()
        assert abandon, "Should abandon after stall threshold"
        assert "stall" in reason.lower(), f"Unexpected reason: {reason}"

    def test_abandonment_time(self):
        """80 % of budget consumed with no level → abandon."""
        sched = BudgetAllocator()
        sched.start_run()
        budget = sched.begin_game(0)
        abandon, reason = sched.should_abandon_game(
            time_in_game=budget * 0.85, game_budget=budget
        )
        assert abandon, "Should abandon at 85 % budget with no progress"
        assert "time" in reason.lower() or "exhausted" in reason.lower()

    def test_soft_timeout_stops_run(self):
        """Elapsed > SOFT_TIMEOUT → should_stop_run returns True."""
        sched = BudgetAllocator()
        sched.start_run()
        sched.start_time = time.time() - (SOFT_TIMEOUT + 10)   # fake elapsed
        stop, reason = sched.should_stop_run()
        assert stop, "Run should stop after soft timeout"
        assert "timeout" in reason.lower()

    def test_all_games_completed_stops_run(self):
        """Recording NUM_GAMES results triggers run stop."""
        sched = BudgetAllocator()
        sched.start_run()
        for i in range(NUM_GAMES):
            sched.record_game_result(GameResult(game_id=f"g{i}"))
        stop, reason = sched.should_stop_run()
        assert stop
        assert "all_games" in reason.lower()


# ── PhaseTimer ───────────────────────────────────────────────────────────

class TestPhaseTimer:
    def test_phase_timer_expiry(self):
        """Phase with a tiny budget expires immediately."""
        timer = PhaseTimer({"EXPLORE": 0.01})
        timer.start_phase("EXPLORE")
        time.sleep(0.02)
        assert timer.is_phase_expired("EXPLORE"), "Phase should have expired"
        timer.end_phase()

    def test_phase_timer_not_expired(self):
        """Phase with a generous budget does not expire."""
        timer = PhaseTimer({"EXPLORE": 100.0})
        timer.start_phase("EXPLORE")
        assert not timer.is_phase_expired("EXPLORE")
        timer.end_phase()

    def test_phase_timings_recorded(self):
        """get_all_timings returns elapsed seconds per phase."""
        timer = PhaseTimer({"PERCEIVE": 10, "EXPLORE": 10})
        timer.start_phase("PERCEIVE")
        time.sleep(0.01)
        timer.end_phase()
        timings = timer.get_all_timings()
        assert "PERCEIVE" in timings
        assert timings["PERCEIVE"] >= 0.01


# ── scoring helpers ──────────────────────────────────────────────────────

class TestScoring:
    def test_level_score_capped(self):
        """level_score(10, 5) = min(115, (10/5)² × 100) = 115."""
        assert level_score(10, 5) == 115.0

    def test_level_score_normal(self):
        """level_score(10, 10) = (10/10)² × 100 = 100."""
        assert level_score(10, 10) == 100.0

    def test_level_score_penalty(self):
        """level_score(10, 20) = (10/20)² × 100 = 25."""
        assert level_score(10, 20) == 25.0

    def test_level_score_zero_agent(self):
        """agent_actions = 0 → treated as 1, no division by zero."""
        s = level_score(10, 0)
        assert s == 115.0, f"Expected cap 115, got {s}"

    def test_game_score_formula(self):
        """game_score averages level scores and caps at 100."""
        levels = [(10, 10), (10, 10)]          # each 100 → mean 100
        assert game_score(levels) == 100.0
        levels2 = [(10, 5), (10, 20)]          # 115 + 25 → mean 70
        assert abs(game_score(levels2) - 70.0) < 0.01

    def test_game_score_empty(self):
        assert game_score([]) == 0.0

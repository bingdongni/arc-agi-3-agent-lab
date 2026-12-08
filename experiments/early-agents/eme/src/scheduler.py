"""EME Budget Scheduler.

Manages the global 9-hour wall-clock budget across 110 unseen ARC-AGI-3
games, plus per-phase budgets within a single game.

Design principles
-----------------
* **Base allocation** - equal slice of remaining time across remaining
  games (``~4.9 min`` per game at start).
* **Adaptive** - games that finish early donate time to the rest; games
  that stall are abandoned quickly.
* **Safety** - hard cut-off at ``SOFT_TIMEOUT`` (8h30m) so the final
  30 minutes are reserved for clean submission.
* **Phase enforcement** - a :class:`PhaseTimer` is given per-phase
  budgets and signals expiry, so the EME orchestrator can move on even
  if a phase has not "naturally" finished.
* **Score awareness** - track the running mean of completed-game score
  estimates so we can answer "is it worth spending another minute here?"

Pure standard-library Python.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from .config import (
    NUM_GAMES,
    PHASE_BUDGET,
    SAFETY_MARGIN,
    SCHEDULER_ABANDON_STALL_ACTIONS,
    SCHEDULER_MAX_GAME_BUDGET,
    SCHEDULER_MIN_GAME_BUDGET,
    SOFT_TIMEOUT,
    TOTAL_WALL_CLOCK,
)
from .types import GameResult, GameState, Phase

# ──────────────────────────────────────────────────────────────────────────
# Constants used internally
# ──────────────────────────────────────────────────────────────────────────

# A game is considered "fast" if it finished in < this fraction of its
# allocation; that surplus is then redistributed.
_FAST_FINISH_FRACTION = 0.6

# When a game is stuck (model failed 3+ times) we cut its budget by this
# factor so the time can flow to healthier games.
_STUCK_BUDGET_FACTOR = 0.5

# Below this remaining time we switch to "panic mode": give every game
# only the bare minimum so we can finish all of them.
_PANIC_REMAINING = 30 * 60  # 30 minutes

# Abandonment thresholds.
_ABANDON_TIME_FRACTION = 0.8       # Used 80% of budget w/o a level win.
_ABANDON_MODEL_FAILURES = 3        # Verification failed N times.

# Default phase ratios when adaptive adjustments kick in.
_DEFAULT_RATIOS: dict[str, float] = dict(PHASE_BUDGET)


# ──────────────────────────────────────────────────────────────────────────
# Game-level bookkeeping
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class _GameProgress:
    """Per-game progress signals used for adaptive scheduling."""
    game_idx: int
    started_at: float
    budget: float
    levels_completed: int = 0
    actions_since_progress: int = 0
    model_verification_failures: int = 0
    execution_deviations: int = 0
    planning_failures: int = 0
    exploration_failures: int = 0
    game_state: GameState = GameState.NOT_FINISHED
    abandoned: bool = False
    abandon_reason: str = ""


# ──────────────────────────────────────────────────────────────────────────
# BudgetAllocator
# ──────────────────────────────────────────────────────────────────────────

class BudgetAllocator:
    """Manages the global 9-hour budget across 110 games.

    Typical usage::

        sched = BudgetAllocator()
        sched.start_run()
        while True:
            stop, reason = sched.should_stop_run()
            if stop:
                break
            budget = sched.get_game_budget()
            phase_budgets = sched.get_phase_budgets(budget)
            timer = PhaseTimer(phase_budgets)
            # ... run the EME pipeline ...
            sched.record_game_result(result)
    """

    TOTAL_BUDGET: float = float(TOTAL_WALL_CLOCK)        # 9 h
    SAFETY_MARGIN: float = float(SAFETY_MARGIN)          # 30 min
    SOFT_TIMEOUT: float = float(SOFT_TIMEOUT)            # 8 h 30 min
    NUM_GAMES: int = int(NUM_GAMES)                      # 110
    MIN_GAME_BUDGET: float = float(SCHEDULER_MIN_GAME_BUDGET)   # 60 s
    MAX_GAME_BUDGET: float = float(SCHEDULER_MAX_GAME_BUDGET)   # 600 s
    PANIC_REMAINING: float = float(_PANIC_REMAINING)     # 30 min

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.game_results: list[GameResult] = []
        self.current_game_idx: int = 0
        self._progress: list[_GameProgress] = []
        self._current: Optional[_GameProgress] = None
        # Adaptive phase ratio state - starts at config defaults.
        self._phase_ratios: dict[str, float] = dict(_DEFAULT_RATIOS)

    # ── lifecycle ─────────────────────────────────────────────────────

    def start_run(self) -> None:
        """Mark the start of the competition run."""
        self.start_time = time.time()

    def begin_game(self, game_idx: Optional[int] = None) -> float:
        """Open a new game slot. Returns the assigned budget in seconds."""
        if self.start_time == 0.0:
            self.start_run()
        idx = self.current_game_idx if game_idx is None else game_idx
        self.current_game_idx = idx
        budget = self.get_game_budget()
        self._current = _GameProgress(
            game_idx=idx,
            started_at=time.time(),
            budget=budget,
        )
        self._progress.append(self._current)
        return budget

    # ── time accounting ───────────────────────────────────────────────

    def get_elapsed(self) -> float:
        """Seconds since :meth:`start_run` (0 if not started)."""
        if self.start_time == 0.0:
            return 0.0
        return max(0.0, time.time() - self.start_time)

    def get_remaining(self) -> float:
        """Seconds left until the soft timeout (8h30m)."""
        return max(0.0, self.SOFT_TIMEOUT - self.get_elapsed())

    def get_time_in_current_game(self) -> float:
        """Seconds spent in the active game slot."""
        if self._current is None:
            return 0.0
        return max(0.0, time.time() - self._current.started_at)

    # ── budget computation ────────────────────────────────────────────

    def get_game_budget(self) -> float:
        """Compute the time budget for the *next* game in seconds.

        Formula::

            base = remaining_time / remaining_games
            base *= (1 + surplus_factor)        # if previous games were fast
            base = clamp(base, MIN, MAX)
        """
        remaining = self.get_remaining()
        if remaining <= 0:
            return self.MIN_GAME_BUDGET

        remaining_games = max(1, self.NUM_GAMES - len(self.game_results))
        base = remaining / remaining_games

        # Reward fast finishes with a small surplus boost.
        surplus = self._surplus_factor()
        base *= (1.0 + surplus)

        # Panic mode: when very little time is left, give every remaining
        # game only the minimum so we can at least attempt them all.
        if remaining < self.PANIC_REMAINING:
            base = min(base, self.MIN_GAME_BUDGET * 1.5)

        return float(max(self.MIN_GAME_BUDGET, min(self.MAX_GAME_BUDGET, base)))

    def _surplus_factor(self) -> float:
        """+0.0..+0.5 boost based on how much time previous games saved."""
        if not self.game_results:
            return 0.0
        savings = 0.0
        for r in self.game_results[-10:]:
            if r.time_spent <= 0:
                continue
            # Assume each finished game had ~ base allocation.
            reference = self.TOTAL_BUDGET / self.NUM_GAMES
            if r.time_spent < reference * _FAST_FINISH_FRACTION:
                savings += (reference - r.time_spent) / reference
        avg = savings / max(1, min(10, len(self.game_results)))
        return max(0.0, min(0.5, avg))

    def get_phase_budget(self, phase: str, game_budget: float) -> float:
        """Seconds allocated to one phase of a single game.

        ``phase`` is matched case-insensitively against the names in
        :data:`PHASE_BUDGET` (``PERCEIVE``, ``EXPLORE``, ``MODEL``,
        ``PLAN``, ``EXECUTE``, ``ADAPT``).  Returns ``0.0`` for unknown
        phase names so a typo cannot silently consume the whole budget.
        """
        key = self._normalise_phase(phase)
        ratio = self._phase_ratios.get(key, 0.0)
        return float(max(0.0, ratio * game_budget))

    def get_phase_budgets(self, game_budget: float) -> dict[str, float]:
        """Return ``{phase: seconds}`` for every phase at once."""
        return {p: self.get_phase_budget(p, game_budget) for p in self._phase_ratios}

    @staticmethod
    def _normalise_phase(phase: str) -> str:
        if isinstance(phase, Phase):
            return phase.name
        return str(phase).strip().upper()

    # ── in-game signals (called by the EME orchestrator) ─────────────

    def report_progress(self) -> None:
        """Reset the stall counter - the agent made meaningful progress."""
        if self._current is not None:
            self._current.actions_since_progress = 0

    def report_action(self, made_progress: bool = False) -> None:
        """Increment the action counter; reset on progress."""
        if self._current is None:
            return
        if made_progress:
            self._current.actions_since_progress = 0
        else:
            self._current.actions_since_progress += 1

    def report_level_complete(self) -> None:
        if self._current is not None:
            self._current.levels_completed += 1
            self._current.actions_since_progress = 0

    def report_model_failure(self) -> None:
        if self._current is not None:
            self._current.model_verification_failures += 1

    def report_planning_failure(self) -> None:
        if self._current is not None:
            self._current.planning_failures += 1

    def report_exploration_failure(self) -> None:
        if self._current is not None:
            self._current.exploration_failures += 1

    def report_deviation(self) -> None:
        if self._current is not None:
            self._current.execution_deviations += 1

    def report_game_state(self, gs: GameState) -> None:
        if self._current is not None:
            self._current.game_state = gs

    # ── abandonment / stopping ───────────────────────────────────────

    def should_abandon_game(
        self,
        actions_since_progress: Optional[int] = None,
        time_in_game: Optional[float] = None,
        game_budget: Optional[float] = None,
    ) -> tuple[bool, str]:
        """Decide whether to give up on the current game.

        All three arguments are optional - when omitted they are read
        from the active :class:`_GameProgress` record.

        Abandonment triggers (any one is sufficient):

        1. ``actions_since_progress >= SCHEDULER_ABANDON_STALL_ACTIONS``
           (default 50) - the agent is spinning its wheels.
        2. ``time_in_game > 80%`` of budget *and* no level completed.
        3. Model verification failed >= 3 times *and* no level completed.
        4. The engine reports ``GAME_OVER`` (lost the game).
        """
        cur = self._current
        if cur is None:
            return False, ""

        asp = (
            actions_since_progress
            if actions_since_progress is not None
            else cur.actions_since_progress
        )
        tig = time_in_game if time_in_game is not None else self.get_time_in_current_game()
        budget = game_budget if game_budget is not None else cur.budget

        if cur.game_state == GameState.GAME_OVER:
            return self._mark_abandoned(cur, "game_over")

        if asp >= SCHEDULER_ABANDON_STALL_ACTIONS:
            return self._mark_abandoned(cur, f"stall_{asp}_actions")

        if cur.levels_completed == 0 and budget > 0 and tig > _ABANDON_TIME_FRACTION * budget:
            return self._mark_abandoned(cur, "time_exhausted_no_progress")

        if (
            cur.levels_completed == 0
            and cur.model_verification_failures >= _ABANDON_MODEL_FAILURES
        ):
            return self._mark_abandoned(cur, "model_verification_failed")

        return False, ""

    @staticmethod
    def _mark_abandoned(cur: _GameProgress, reason: str) -> tuple[bool, str]:
        cur.abandoned = True
        cur.abandon_reason = reason
        return True, reason

    def should_stop_run(self) -> tuple[bool, str]:
        """Whether the whole competition run should terminate.

        Stops when:

        1. Elapsed >= ``SOFT_TIMEOUT`` (8h30m) - safety cut-off.
        2. All 110 games have been recorded.
        """
        elapsed = self.get_elapsed()
        if elapsed >= self.SOFT_TIMEOUT:
            return True, f"soft_timeout_{elapsed:.0f}s"
        if len(self.game_results) >= self.NUM_GAMES:
            return True, "all_games_completed"
        return False, ""

    # ── results ───────────────────────────────────────────────────────

    def record_game_result(self, result: GameResult) -> None:
        """Persist a finished game's result and roll the index forward."""
        self.game_results.append(result)
        self.current_game_idx = len(self.game_results)
        if self._current is not None:
            self._current.game_state = (
                GameState.WIN if result.levels_completed >= max(1, result.total_levels)
                else self._current.game_state
            )
        self._update_phase_ratios()
        self._current = None

    # ── adaptive phase ratios ────────────────────────────────────────

    def get_optimal_phase_ratios(self, game_progress: Optional[dict] = None) -> dict[str, float]:
        """Return current per-phase budget ratios (always sums to ~1.0).

        ``game_progress`` may be a dict like::

            {"model_failures": int, "planning_failures": int,
             "deviations": int, "levels_completed": int}

        in which case the ratios are nudged before being returned.
        """
        if game_progress:
            self._nudge_ratios(
                model_failures=int(game_progress.get("model_failures", 0)),
                planning_failures=int(game_progress.get("planning_failures", 0)),
                deviations=int(game_progress.get("deviations", 0)),
                levels_completed=int(game_progress.get("levels_completed", 0)),
            )
        return dict(self._phase_ratios)

    def _update_phase_ratios(self) -> None:
        """Recompute ratios from the recent game history."""
        recent = self._progress[-10:]
        if not recent:
            return
        model_fail = sum(p.model_verification_failures for p in recent)
        plan_fail = sum(p.planning_failures for p in recent)
        deviations = sum(p.execution_deviations for p in recent)
        levels = sum(p.levels_completed for p in recent)
        self._nudge_ratios(model_fail, plan_fail, deviations, levels)

    def _nudge_ratios(
        self,
        model_failures: int,
        planning_failures: int,
        deviations: int,
        levels_completed: int,
    ) -> None:
        """Apply small, bounded adjustments to ``self._phase_ratios``.

        Heuristics (each capped at +-0.05 so the ratios stay stable):
        * Modeling keeps failing -> the model needs more data: boost EXPLORE.
        * Planning keeps failing -> the model is too coarse: boost MODEL.
        * Execution deviates a lot -> the model is wrong: boost EXPLORE.
        * Everything works and levels are completing -> boost EXECUTE so we
          can go deeper into multi-level games.
        """
        r = self._phase_ratios
        step = 0.02

        if model_failures >= 3:
            r["EXPLORE"] += step
            r["MODEL"] -= step / 2
            r["EXECUTE"] -= step / 2
        if planning_failures >= 3:
            r["MODEL"] += step
            r["PLAN"] += step / 2
            r["EXECUTE"] -= step * 1.5
        if deviations >= 3:
            r["EXPLORE"] += step
            r["EXECUTE"] -= step
        if levels_completed >= 5 and model_failures == 0 and planning_failures == 0:
            r["EXECUTE"] += step
            r["EXPLORE"] -= step / 2
            r["MODEL"] -= step / 2

        # Clamp + renormalise.
        for k in r:
            r[k] = max(0.02, min(0.60, r[k]))
        total = sum(r.values()) or 1.0
        for k in r:
            r[k] /= total

    # ── summary / score estimation ───────────────────────────────────

    def get_progress_summary(self) -> dict:
        """High-level snapshot used by the orchestrator's logging."""
        elapsed = self.get_elapsed()
        completed = len(self.game_results)
        avg_time = (
            sum(r.time_spent for r in self.game_results) / completed if completed else 0.0
        )
        avg_score = (
            sum(r.score_estimate for r in self.game_results) / completed if completed else 0.0
        )
        total_levels = sum(r.levels_completed for r in self.game_results)
        abandoned = sum(1 for p in self._progress if p.abandoned)
        return {
            "elapsed_s": round(elapsed, 1),
            "remaining_s": round(self.get_remaining(), 1),
            "games_completed": completed,
            "games_remaining": max(0, self.NUM_GAMES - completed),
            "games_abandoned": abandoned,
            "avg_time_per_game_s": round(avg_time, 1),
            "avg_score_estimate": round(avg_score, 4),
            "total_levels_completed": total_levels,
            "estimated_final_score": round(self.estimate_final_score(), 4),
            "phase_ratios": {k: round(v, 3) for k, v in self._phase_ratios.items()},
        }

    def estimate_final_score(self) -> float:
        """Project the final 110-game mean from games completed so far.

        Pessimistic estimate: unplayed games contribute ``0``.  This is
        the lower bound on the final score; if it already exceeds the
        medal threshold the run can stop early safely.
        """
        if not self.game_results:
            return 0.0
        total = sum(min(100.0, max(0.0, r.score_estimate)) for r in self.game_results)
        return total / float(self.NUM_GAMES)

    def estimate_final_score_optimistic(self) -> float:
        """Optimistic projection assuming remaining games match the mean."""
        if not self.game_results:
            return 0.0
        avg = sum(r.score_estimate for r in self.game_results) / len(self.game_results)
        completed = len(self.game_results)
        remaining = max(0, self.NUM_GAMES - completed)
        return (avg * (completed + remaining)) / float(self.NUM_GAMES)

    # ── convenience for callers ──────────────────────────────────────

    def get_current_progress(self) -> Optional[dict]:
        """Expose the live :class:`_GameProgress` as a plain dict."""
        cur = self._current
        if cur is None:
            return None
        return {
            "game_idx": cur.game_idx,
            "budget": cur.budget,
            "time_in_game": self.get_time_in_current_game(),
            "levels_completed": cur.levels_completed,
            "actions_since_progress": cur.actions_since_progress,
            "model_failures": cur.model_verification_failures,
            "planning_failures": cur.planning_failures,
            "deviations": cur.execution_deviations,
            "game_state": int(cur.game_state),
            "abandoned": cur.abandoned,
            "abandon_reason": cur.abandon_reason,
        }


# ──────────────────────────────────────────────────────────────────────────
# PhaseTimer
# ──────────────────────────────────────────────────────────────────────────

class PhaseTimer:
    """Tracks per-phase wall-clock budgets within a single game.

    Construction::

        timer = PhaseTimer({"PERCEIVE": 15, "EXPLORE": 120, ...})
        timer.start_phase("EXPLORE")
        while not timer.is_phase_expired():
            ...
        timer.end_phase()
        timer.get_all_timings()

    The timer is forgiving: phases may be started out of order, and
    :meth:`end_phase` may be called even if the phase already expired.
    """

    def __init__(self, phase_budgets: dict[str, float]):
        self.budgets: dict[str, float] = {
            self._normalise(k): max(0.0, float(v)) for k, v in (phase_budgets or {}).items()
        }
        self._phase_started: dict[str, float] = {}
        self._phase_used: dict[str, float] = {}
        self._active: Optional[str] = None
        self._active_started: float = 0.0

    # ── helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _normalise(phase: object) -> str:
        if isinstance(phase, Phase):
            return phase.name
        return str(phase).strip().upper()

    # ── phase lifecycle ──────────────────────────────────────────────

    def start_phase(self, phase: object) -> None:
        """Begin (or resume) timing the given phase."""
        key = self._normalise(phase)
        # Auto-close any open phase so timings stay non-overlapping.
        if self._active is not None and self._active != key:
            self.end_phase()
        self._active = key
        self._active_started = time.time()
        self._phase_started.setdefault(key, self._active_started)

    def end_phase(self) -> float:
        """Stop the active phase; return seconds used (cumulative)."""
        if self._active is None:
            return 0.0
        elapsed = max(0.0, time.time() - self._active_started)
        self._phase_used[self._active] = self._phase_used.get(self._active, 0.0) + elapsed
        finished = self._active
        self._active = None
        self._active_started = 0.0
        return self._phase_used.get(finished, elapsed)

    # ── queries ──────────────────────────────────────────────────────

    def get_phase_elapsed(self, phase: Optional[object] = None) -> float:
        """Seconds spent in the active (or named) phase, including current tick."""
        key = self._normalise(phase) if phase is not None else self._active
        if key is None:
            return 0.0
        used = self._phase_used.get(key, 0.0)
        if self._active == key and self._active_started > 0:
            used += max(0.0, time.time() - self._active_started)
        return used

    def get_phase_budget(self, phase: Optional[object] = None) -> float:
        """Configured budget for the active (or named) phase."""
        key = self._normalise(phase) if phase is not None else self._active
        if key is None:
            return 0.0
        return float(self.budgets.get(key, 0.0))

    def get_phase_remaining(self, phase: Optional[object] = None) -> float:
        """Seconds left in the active (or named) phase budget.

        Returns ``0.0`` for unknown / unset phases so callers always
        observe an expired budget rather than an unbounded one.
        """
        budget = self.get_phase_budget(phase)
        if budget <= 0:
            return 0.0
        return max(0.0, budget - self.get_phase_elapsed(phase))

    def is_phase_expired(self, phase: Optional[object] = None) -> bool:
        """True if the active (or named) phase has consumed its budget."""
        budget = self.get_phase_budget(phase)
        if budget <= 0:
            return True
        return self.get_phase_elapsed(phase) >= budget

    def get_phase_progress(self, phase: Optional[object] = None) -> float:
        """Fraction of the phase budget consumed, in ``[0.0, 1.0+]``."""
        budget = self.get_phase_budget(phase)
        if budget <= 0:
            return 1.0
        return self.get_phase_elapsed(phase) / budget

    # ── reporting ────────────────────────────────────────────────────

    def get_all_timings(self) -> dict[str, float]:
        """Return ``{phase: seconds_used}`` for every phase touched so far."""
        out = dict(self._phase_used)
        if self._active is not None:
            out[self._active] = out.get(self._active, 0.0) + max(
                0.0, time.time() - self._active_started
            )
        return {k: round(v, 3) for k, v in out.items()}

    def get_remaining_budget(self) -> float:
        """Total seconds remaining across every phase that has not run yet."""
        total = 0.0
        for k, b in self.budgets.items():
            total += max(0.0, b - self._phase_used.get(k, 0.0))
        return total

    def to_dict(self) -> dict:
        """Serializable snapshot for logging / GameResult.phase_timings."""
        return {
            "budgets": dict(self.budgets),
            "used": self.get_all_timings(),
            "active": self._active,
        }


# ──────────────────────────────────────────────────────────────────────────
# Score helpers (kept here so the scheduler and orchestrator share them)
# ──────────────────────────────────────────────────────────────────────────

def level_score(human_actions: int, agent_actions: int) -> float:
    """ARC-AGI-3 per-level score: ``min(115, (h/a)^2 * 100)``.

    Edge cases:
        * ``agent_actions <= 0`` -> treated as 1 to avoid div-by-zero.
        * ``human_actions <= 0`` -> returns 0 (no baseline to compare to).
    """
    if human_actions <= 0:
        return 0.0
    a = max(1, int(agent_actions))
    raw = (float(human_actions) / float(a)) ** 2 * 100.0
    return float(min(115.0, raw))


def game_score(
    levels: list[tuple[int, int]],
    cap: float = 100.0,
) -> float:
    """Aggregate per-level scores into a single game score.

    ``levels`` is a list of ``(human_actions, agent_actions)`` pairs,
    indexed by level (later levels carry more weight in the official
    metric, but the public formula uses a simple mean and the cap of
    100).
    """
    if not levels:
        return 0.0
    scores = [level_score(h, a) for h, a in levels]
    return float(min(cap, sum(scores) / len(scores)))

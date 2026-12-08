"""EME Executor Module — Plan Execution with Deviation Detection.

The EXECUTE phase of the EME architecture. The planner hands over an
ordered list of :class:`~eme.src.types.PlanStep`; the executor walks that
list one action at a time, drives the real game environment through a
``step_fn`` callback, re-perceives the resulting frame, and verifies that
reality matches the model's prediction.

Why deviation detection matters
-------------------------------
The symbolic world model is only an approximation. When the real game
disagrees with the model, blindly continuing wastes actions — and actions
are exactly what the score punishes (``s_k = min(115, (h_k/a_k)^2 * 100)``).
The executor therefore classifies each mismatch as:

* **none**  — prediction confirmed (or unverifiable), keep going.
* **minor** — small drift (a position off by a cell); keep going but count it.
* **major** — the model is wrong here; bail out so the agent can re-explore,
  re-model and re-plan.

Reliable, model-independent signals (level completion, game over, and
"stuck" detection when an action produces no state change) are handled
first so the executor stays useful even when the plan carries no predicted
state signatures.

Pure standard-library Python; no external dependencies.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

from .config import (
    ALL_ACTIONS,
    EXECUTOR_MAX_DEVIATIONS,
    EXECUTOR_REEXPLORE_ACTIONS,
)
from .perceiver import Perceiver
from .types import Action, GameState, PlanStep, State

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# Frame-response parsing (shared with the agent layer)
# ──────────────────────────────────────────────────────────────────────────


def _normalize_grid(grid: object) -> Optional[list[list[int]]]:
    """Coerce an engine frame into a ``list[list[int]]``.

    Handles every shape the engine emits: a bare 2-D grid (nested sequences or
    a single ``ndarray``), a layered ``FrameData`` stack
    (``list[list[list[int]]]``) and a ``FrameDataRaw`` list of arrays
    (``List[ndarray]``). For layered forms the *last* layer — the settled board
    — is used. Returns ``None`` when the payload cannot be interpreted as a 2-D
    integer grid.
    """
    if grid is None:
        return None
    # Unwrap a top-level ndarray (bare 2-D grid or 3-D layered stack).
    tolist = getattr(grid, "tolist", None)
    if callable(tolist):
        try:
            grid = tolist()
        except Exception:  # pragma: no cover - defensive
            return None
    if isinstance(grid, (list, tuple)) and len(grid) > 0:
        last = grid[-1]
        # ``List[ndarray]`` (FrameDataRaw): unwrap the final layer.
        last_tolist = getattr(last, "tolist", None)
        if callable(last_tolist):
            try:
                grid = last_tolist()
            except Exception:  # pragma: no cover - defensive
                return None
        elif isinstance(last, (list, tuple)) and len(last) > 0:
            first_of_last = last[0]
            # ``last`` holds sequences -> layered stack; descend to the grid.
            if isinstance(first_of_last, (list, tuple)) or hasattr(first_of_last, "tolist"):
                grid = last
    try:
        return [[int(cell) for cell in row] for row in grid]  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None


def parse_frame_response(
    response: object,
) -> tuple[Optional[list[list[int]]], int, int, list[int]]:
    """Extract ``(grid, game_state, levels_completed, available_actions)``.

    Accepts both the object-style ``FrameData``/``FrameDataRaw`` responses
    (attribute access) and plain ``dict`` responses. The grid may be exposed
    as ``frame`` or ``grid``. Missing fields fall back to safe defaults so a
    partial response never crashes the pipeline.

    Parameters
    ----------
    response:
        Whatever ``env.step(...)`` / ``env.reset()`` returned.

    Returns
    -------
    tuple
        ``(grid_or_None, game_state_int, levels_completed_int, action_list)``.
    """
    if response is None:
        return None, int(GameState.NOT_FINISHED), 0, list(ALL_ACTIONS)

    if isinstance(response, dict):
        raw_grid = response.get("frame", response.get("grid"))
        gs = response.get("game_state", GameState.NOT_FINISHED)
        lc = response.get("levels_completed", 0)
        aa = response.get("available_actions", None)
    else:
        raw_grid = getattr(response, "frame", None)
        if raw_grid is None:
            raw_grid = getattr(response, "grid", None)
        gs = getattr(response, "game_state", GameState.NOT_FINISHED)
        lc = getattr(response, "levels_completed", 0)
        aa = getattr(response, "available_actions", None)

    grid = _normalize_grid(raw_grid)

    try:
        gs_int = int(gs)
    except (TypeError, ValueError):
        gs_int = int(GameState.NOT_FINISHED)
    try:
        lc_int = int(lc)
    except (TypeError, ValueError):
        lc_int = 0

    actions: list[int] = []
    if aa is not None:
        for a in aa:
            try:
                actions.append(int(a))
            except (TypeError, ValueError):
                continue
    if not actions:
        actions = list(ALL_ACTIONS)

    return grid, gs_int, lc_int, actions


# ──────────────────────────────────────────────────────────────────────────
# PlanExecutor
# ──────────────────────────────────────────────────────────────────────────


class PlanExecutor:
    """Execute planned action sequences against the real environment.

    The executor is deliberately thin: it does **not** know about budgets or
    the phase state machine (that is the agent's job). It only knows how to

    1. fire one action through ``step_fn`` and perceive the result,
    2. detect level completion / game over / stuck states,
    3. compare reality against the plan's predicted state signatures,
    4. count every action so the agent can score the level.

    Parameters
    ----------
    perceiver:
        A :class:`~eme.src.perceiver.Perceiver` used to turn each raw frame
        into an abstract :class:`~eme.src.types.State`.
    config:
        Optional overrides. Recognised keys: ``max_deviations``,
        ``reexplore_actions``, ``max_actions_per_level``, ``max_noops``.
    """

    def __init__(self, perceiver: Perceiver, config: Optional[dict] = None) -> None:
        cfg = config or {}
        self.perceiver = perceiver

        # ── tunables ──
        self.max_deviations: int = int(cfg.get("max_deviations", EXECUTOR_MAX_DEVIATIONS))
        self.reexplore_actions: int = int(
            cfg.get("reexplore_actions", EXECUTOR_REEXPLORE_ACTIONS)
        )
        self.max_actions_per_level: int = int(cfg.get("max_actions_per_level", 300))
        self.max_noops: int = int(cfg.get("max_noops", 8))

        # ── per-level counters ──
        self.actions_taken: int = 0
        self.deviations: int = 0
        self.minor_deviations: int = 0
        self.noop_streak: int = 0

        # ── runtime scratch ──
        self._prev_state: Optional[State] = None
        self._last_deviation_info: str = ""
        self._plan_steps_executed: int = 0

    # ──────────────────────────────────────────────────────────────────────
    # Main entry point
    # ──────────────────────────────────────────────────────────────────────

    def execute_plan(
        self,
        plan: list[PlanStep],
        step_fn: Callable[[int, Optional[tuple[int, int]]], object],
        current_state: State,
    ) -> tuple[bool, State, int, str]:
        """Execute *plan* step by step against the environment.

        Parameters
        ----------
        plan:
            Ordered :class:`~eme.src.types.PlanStep` list from the planner.
        step_fn:
            ``callable(action_int, coords) -> response``; drives the engine.
            ``coords`` is ``(x, y)`` for ACTION6 and ``None`` otherwise.
        current_state:
            The perceived state the plan starts from.

        Returns
        -------
        tuple[bool, State, int, str]
            ``(success, final_state, actions_used, deviation_info)`` where
            ``success`` is True only when a level completion (or WIN) was
            observed, ``actions_used`` counts actions consumed by *this*
            call, and ``deviation_info`` is a short machine-readable tag
            (``level_complete``, ``major_deviation@i``, ``stuck_noop:n``,
            ``game_over``, ``plan_exhausted``, ``abort:reason``, ...).
        """
        if not plan:
            self._last_deviation_info = "empty_plan"
            return (False, current_state, 0, self._last_deviation_info)

        start_actions = self.actions_taken
        start_levels = current_state.levels_completed
        state = current_state
        self._prev_state = current_state

        for idx, step in enumerate(plan):
            # Budget-free internal safety valve.
            abort, reason = self.should_abort_execution()
            if abort:
                self._last_deviation_info = f"abort:{reason}"
                return (False, state, self.actions_taken - start_actions,
                        self._last_deviation_info)

            # ``_prev_state`` is the state *before* this action, used by
            # detect_deviation to gauge how far reality drifted.
            self._prev_state = state
            action = step.action
            coords = step.coords if int(action) == int(Action.ACTION6) else None

            new_state = self.execute_single_action(action, coords, step_fn)
            self._plan_steps_executed += 1
            if new_state is None:
                self._last_deviation_info = "step_failed"
                return (False, state, self.actions_taken - start_actions,
                        self._last_deviation_info)

            # 1) Level completion / WIN — the good outcome.
            if (new_state.levels_completed > start_levels
                    or new_state.game_state == GameState.WIN):
                self.noop_streak = 0
                self._prev_state = new_state
                self._last_deviation_info = "level_complete"
                return (True, new_state, self.actions_taken - start_actions,
                        self._last_deviation_info)

            # 2) Game over — terminal failure.
            if new_state.game_state == GameState.GAME_OVER:
                self._prev_state = new_state
                self._last_deviation_info = "game_over"
                return (False, new_state, self.actions_taken - start_actions,
                        self._last_deviation_info)

            # 3) Stuck detection (model-independent): a non-RESET action that
            #    leaves the state signature unchanged means we are blocked.
            if (new_state.state_signature == state.state_signature
                    and int(action) != int(Action.RESET)):
                self.noop_streak += 1
                if self.noop_streak >= self.max_noops:
                    self.deviations += 1
                    self._prev_state = new_state
                    self._last_deviation_info = f"stuck_noop:{self.noop_streak}"
                    return (False, new_state, self.actions_taken - start_actions,
                            self._last_deviation_info)
            else:
                self.noop_streak = 0

            # 4) Prediction-based deviation (only when the plan carries one).
            dev = self.detect_deviation(step.expected_next_state, new_state)
            if dev == "major":
                self.deviations += 1
                self._prev_state = new_state
                self._last_deviation_info = f"major_deviation@{idx}"
                return (False, new_state, self.actions_taken - start_actions,
                        self._last_deviation_info)
            if dev == "minor":
                self.minor_deviations += 1

            state = new_state

        # Plan ran to completion without an explicit WIN signal.
        completed = state.levels_completed > start_levels
        self._last_deviation_info = "level_complete" if completed else "plan_exhausted"
        return (completed, state, self.actions_taken - start_actions,
                self._last_deviation_info)

    # ──────────────────────────────────────────────────────────────────────
    # Single-action helper
    # ──────────────────────────────────────────────────────────────────────

    def execute_single_action(
        self,
        action: Action | int,
        coords: Optional[tuple[int, int]],
        step_fn: Callable[[int, Optional[tuple[int, int]]], object],
    ) -> Optional[State]:
        """Fire one action through *step_fn*, perceive the result.

        Always increments :attr:`actions_taken` (even on failure) so scoring
        reflects every action the agent actually sent to the engine.

        Returns the perceived :class:`State`, or ``None`` if the engine call
        failed / returned an unparseable frame. If ``step_fn`` already hands
        back a ``State`` (used by some test harnesses) it is returned as-is.
        """
        action_int = int(action)
        self.actions_taken += 1
        try:
            response = step_fn(action_int, coords)
        except Exception:  # pragma: no cover - engine/network faults
            logger.exception("step_fn raised for action=%s coords=%s", action_int, coords)
            return None

        if isinstance(response, State):
            return response

        grid, gs, lc, aa = parse_frame_response(response)
        if grid is None:
            logger.debug("execute_single_action: unparseable frame for action=%s", action_int)
            return None
        try:
            return self.perceiver.perceive(grid, gs, lc, aa)
        except Exception:  # pragma: no cover - perception fault
            logger.exception("perceiver failed after action=%s", action_int)
            return None

    # ──────────────────────────────────────────────────────────────────────
    # Deviation classification
    # ──────────────────────────────────────────────────────────────────────

    def detect_deviation(self, expected_state_sig: str, actual_state: State) -> str:
        """Compare the plan's predicted signature against reality.

        Returns ``"none"``, ``"minor"`` or ``"major"``.

        * Empty ``expected_state_sig`` (the common case — BFS plans do not
          carry predictions) is treated as **unverifiable → none**; control
          then relies on the stuck / game-over / completion checks.
        * Exact signature match → **none**.
        * Mismatch severity is gauged structurally against the pre-action
          state (``self._prev_state``): a game-state flip or a large change
          in object count is **major**, anything else is a **minor** drift.
        """
        if not expected_state_sig:
            return "none"
        if actual_state.state_signature == expected_state_sig:
            return "none"

        prev = self._prev_state
        if prev is None:
            return "minor"
        if prev.game_state != actual_state.game_state:
            return "major"
        if abs(len(actual_state.objects) - len(prev.objects)) >= 3:
            return "major"
        return "minor"

    # ──────────────────────────────────────────────────────────────────────
    # Abort / lifecycle / stats
    # ──────────────────────────────────────────────────────────────────────

    def should_abort_execution(self) -> tuple[bool, str]:
        """Whether execution should be abandoned for this level.

        Aborts when the deviation budget is exhausted or the per-level action
        cap is exceeded. Time-based control lives in the agent, not here.
        """
        if self.deviations > self.max_deviations:
            return (True, f"max_deviations:{self.deviations}")
        if self.actions_taken > self.max_actions_per_level:
            return (True, f"action_limit:{self.actions_taken}")
        return (False, "")

    def reset_for_new_level(self) -> None:
        """Clear per-level counters ahead of the next level."""
        self.actions_taken = 0
        self.deviations = 0
        self.minor_deviations = 0
        self.noop_streak = 0
        self._prev_state = None
        self._last_deviation_info = ""
        self._plan_steps_executed = 0

    def get_execution_stats(self) -> dict:
        """Snapshot of executor counters for logging / adaptation."""
        return {
            "actions_taken": self.actions_taken,
            "deviations": self.deviations,
            "minor_deviations": self.minor_deviations,
            "noop_streak": self.noop_streak,
            "plan_steps_executed": self._plan_steps_executed,
            "last_deviation_info": self._last_deviation_info,
        }

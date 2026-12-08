"""EME Agent — Top-Level Explore-Model-Execute Orchestrator.

This is the entry point for the ARC Prize 2026 submission. It wires the
six EME phases into a single controller and drives the whole competition
run: 110 unseen interactive games inside a 9-hour wall-clock budget on an
offline RTX 6000 Pro node.

Phase state machine (per level)::

    PERCEIVE -> EXPLORE -> MODEL -> PLAN -> EXECUTE -> ADAPT
        ^                                                 |
        └─────────────────── next level ─────────────────┘

Design guarantees
-----------------
* **Budget enforcement** — every phase checks its :class:`PhaseTimer`
  slice and returns its best partial result on expiry, so a slow LLM call
  or a stubborn game can never eat the whole run.
* **Graceful degradation** — every phase is wrapped in ``try/except``. If
  the model or plan is unusable, :meth:`fallback_play` performs informed
  random play so the agent still makes progress instead of scoring zero.
* **Fault isolation** — one game crashing never kills the run; the loop
  records a stub :class:`GameResult` and moves on.
* **Cross-level reuse** — a verified world model is carried into the next
  level (rules rarely change) while the explorer resets for the new layout.

Pure standard-library Python (logging, time, json, traceback). The only
optional third-party import is ``pandas`` inside :meth:`write_submission`,
which degrades to a JSON side-car when unavailable.
"""

from __future__ import annotations

import json
import logging
import time
import traceback
from typing import Optional

from .config import (
    ALL_ACTIONS,
    COORDINATE_ACTION,
    MODELER_VERIFICATION_THRESHOLD,
)
from .executor import PlanExecutor, parse_frame_response
from .explorer import InformationGainExplorer, TransitionDB
from .modeler import LLMInterface, SymbolicModeler
from .occam_strategies import OccamSolver
from .perceiver import Perceiver
from .planner import SymbolicPlanner, TransitionGraphPlanner
from .scheduler import BudgetAllocator, PhaseTimer, game_score
from .types import Action, GameResult, GameState, PlanStep, State, WorldModel

logger = logging.getLogger(__name__)

# A single GAME_OVER during exploration must not abandon a whole multi-level
# game. The arcengine maps RESET -> handle_reset -> level_reset (once actions
# have been taken), which restores NOT_FINISHED on the *current* level. We try
# a bounded number of such recoveries per game so a genuinely lost game still
# terminates instead of looping on RESET forever.
MAX_GAMEOVER_RECOVERIES = 3

# Exploration/fallback loops die far more often in lethal games (e.g. hazards
# that end the run within a few dozen actions). Since RESET only costs
# wall-clock, allow many more recoveries there — bounded adaptively by
# :meth:`EMEAgent._try_gameover_recovery` (novelty guard + time budget).
MAX_LOOP_RECOVERIES = 20


class EMEAgent:
    """Main EME agent — orchestrates the full Explore-Model-Execute pipeline.

    Parameters
    ----------
    llm_base_url:
        OpenAI-compatible endpoint for the local model server (vLLM). The
        Modeler is the *only* consumer; if the endpoint is down the agent
        transparently falls back to empirical models.
    model_name:
        Served model identifier passed to the LLM API.
    config:
        Optional nested overrides. Recognised top-level keys::

            perceiver, explorer, modeler, planner, executor   -> submodule cfgs
            model_confidence_threshold  (float)
            human_baseline_actions      (int)   score-estimate baseline
            fallback_max_actions        (int)
            submission_path             (str)
    """

    def __init__(
        self,
        llm_base_url: str = "http://localhost:8000/v1",
        model_name: str = "qwen3.8-27b-fp8",
        config: Optional[dict] = None,
    ) -> None:
        cfg = config or {}
        self.config: dict = cfg
        self.llm_base_url = llm_base_url
        self.model_name = model_name

        # ── sub-modules ──
        self.perceiver = Perceiver(cfg.get("perceiver"))
        self.explorer = InformationGainExplorer(cfg.get("explorer"))
        self.modeler = SymbolicModeler(
            llm=LLMInterface(llm_base_url, model_name), config=cfg.get("modeler")
        )
        self.planner = SymbolicPlanner(cfg.get("planner"))
        self.executor = PlanExecutor(self.perceiver, cfg.get("executor"))
        self.scheduler = BudgetAllocator()
        # Transition-graph planner for fallback_play (no LLM / no model needed).
        self._tg_planner = TransitionGraphPlanner(
            time_limit=float(cfg.get("tg_time_limit", 5.0))
        )

        # ── Occam deterministic fast path (no LLM, no world model) ──
        # Budget is set per-level inside _try_occam_strategies; this solver is
        # stateless across games except for its cross-level winning-sequence
        # cache, which is cleared in _reset_for_new_game.
        self.occam_solver = OccamSolver()
        self.occam_enabled: bool = bool(cfg.get("occam_enabled", True))
        # Occam (deterministic ComboSearch / ReplayBFS) is the *primary* solver
        # when no LLM is available: the empirical WorldModel has confidence 0.00
        # so the symbolic planner yields empty plans and fallback_play only does
        # informed-random probing. The fraction is adaptive (see
        # ``_get_occam_budget_fraction``): 0.5 when the LLM path is live so
        # EXPLORE/MODEL get real budget, 0.85 otherwise. An explicit config
        # value overrides the adaptation.
        self.occam_budget_fraction: float = float(cfg.get("occam_budget_fraction", 0.7))
        self._occam_budget_override: bool = cfg.get("occam_budget_fraction") is not None

        # ── tunables ──
        self.model_confidence_threshold: float = float(
            cfg.get("model_confidence_threshold", MODELER_VERIFICATION_THRESHOLD)
        )
        self.human_baseline_actions: int = int(cfg.get("human_baseline_actions", 32))
        self.fallback_max_actions: int = int(cfg.get("fallback_max_actions", 800))
        self.submission_path: str = cfg.get(
            "submission_path", "/kaggle/working/submission.parquet"
        )

        # ── runtime caches ──
        self._last_frame: Optional[tuple[list[list[int]], int, int, list[int]]] = None
        self._last_response: object = None
        self._states_observed: list[State] = []

    # ══════════════════════════════════════════════════════════════════════
    # Run-level control
    # ══════════════════════════════════════════════════════════════════════

    def run(self, game_environments: list) -> dict:
        """Play every game in *game_environments* within the global budget.

        Parameters
        ----------
        game_environments:
            Iterable of engine handles. Each must expose ``step(action[, x, y])``
            and ideally ``reset()``; a ``game_id``/``id`` attribute is used for
            logging when present.

        Returns
        -------
        dict
            ``{game_id: GameResult}`` for every game attempted.
        """
        self.scheduler.start_run()
        results: dict[str, GameResult] = {}
        total = len(game_environments)
        logger.info("EME run starting over %d game(s)", total)

        for i, env in enumerate(game_environments):
            stop, reason = self.scheduler.should_stop_run()
            if stop:
                logger.info("Run stop before game %d/%d: %s", i, total, reason)
                break

            game_id = str(
                getattr(env, "game_id", None) or getattr(env, "id", None) or f"game_{i}"
            )
            budget = self.scheduler.begin_game(i)
            logger.info("─── Game %d/%d  id=%s  budget=%.0fs ───", i + 1, total, game_id, budget)

            t0 = time.time()
            try:
                result = self.play_game(env, budget, game_id)
            except Exception:  # pragma: no cover - isolate catastrophic faults
                logger.exception("Game %s crashed; recording stub result", game_id)
                result = GameResult(game_id=game_id, time_spent=time.time() - t0)

            self.scheduler.record_game_result(result)
            results[game_id] = result

        try:
            self.write_submission(results, self.submission_path)
        except Exception:  # pragma: no cover
            logger.exception("write_submission failed")

        logger.info("EME run complete: %s", self.get_run_summary())
        return results

    # ══════════════════════════════════════════════════════════════════════
    # Single game
    # ══════════════════════════════════════════════════════════════════════

    def play_game(self, env, game_budget: float, game_id: str) -> GameResult:
        """Play one game across all of its levels.

        Loops the EME phase machine level-by-level until the game is won,
        lost, abandoned, or the per-game budget runs out. The verified world
        model is reused across levels; the explorer/executor reset each level.
        """
        logger.info("=== GAME %s start (budget %.0fs) ===", game_id, game_budget)
        game_start = time.time()
        self._reset_for_new_game()

        phase_budgets = self.scheduler.get_phase_budgets(game_budget)
        timer = PhaseTimer(phase_budgets)
        result = GameResult(game_id=game_id)
        world_model: Optional[WorldModel] = None

        # ── PERCEIVE (once; later levels reuse the cached winning frame) ──
        state = self.phase_perceive(env, timer, reset=True)
        if state is None:
            logger.warning("GAME %s: no initial frame — aborting game", game_id)
            result.time_spent = time.time() - game_start
            result.phase_timings = timer.get_all_timings()
            return result

        total_levels_guess = int(getattr(env, "total_levels", 0) or 0)
        gameover_recoveries = 0

        while True:
            elapsed_game = time.time() - game_start
            if elapsed_game >= game_budget:
                logger.info("GAME %s: budget exhausted at level %d", game_id,
                            state.levels_completed)
                break
            if state.game_state == GameState.WIN:
                logger.info("GAME %s: WIN", game_id)
                break
            if state.game_state == GameState.GAME_OVER:
                # Try to recover the current level with a RESET instead of
                # abandoning the whole game. The explorer is intentionally NOT
                # reset: its transition DB already records the action/coords
                # that caused GAME_OVER, so information-gain selection will
                # avoid re-picking the fatal move on the recovered level.
                state = self._recover_from_game_over(env, state, gameover_recoveries)
                if state.game_state != GameState.GAME_OVER:
                    gameover_recoveries += 1
                    logger.info("GAME %s: recovered from GAME_OVER via RESET "
                                "(attempt %d/%d)", game_id, gameover_recoveries,
                                MAX_GAMEOVER_RECOVERIES)
                    continue
                logger.info("GAME %s: GAME_OVER (unrecoverable)", game_id)
                break
            stop, reason = self.scheduler.should_stop_run()
            if stop:
                logger.info("GAME %s: global stop (%s)", game_id, reason)
                break
            abandon, reason = self.scheduler.should_abandon_game(
                time_in_game=elapsed_game, game_budget=game_budget
            )
            if abandon:
                logger.info("GAME %s: abandoned (%s)", game_id, reason)
                break

            level_index = state.levels_completed
            logger.info("GAME %s → level %d", game_id, level_index)

            # ── FAST PATH: Occam deterministic strategies (no LLM) ──
            # Tried before the expensive EXPLORE→MODEL→PLAN→EXECUTE pipeline.
            # Runs inside the EXPLORE timer so the budget split is enforced and
            # phase_timings still records EXPLORE even on an instant solve.
            occam_seq, occam_solved, occam_info, state = self._try_occam_strategies(
                env, state, timer, level_index
            )
            # Always record Occam actions so the total reflects real work done.
            occam_spent = int(occam_info.get("actions_spent", 0))
            if occam_spent > 0:
                result.actions_per_level[level_index] = (
                    result.actions_per_level.get(level_index, 0) + occam_spent
                )
            # Guard against a false-positive solve: Occam's cross_level_cache can
            # replay a previous level's winning sequence and report ``solved``
            # even though the engine did NOT advance ``levels_completed``. Trusting
            # that claim would ``continue`` with the same ``level_index`` forever,
            # burning the whole game budget in a tight re-solve loop (observed on
            # sp80: L1 "solved" 3638x). Only accept the solve when the level
            # actually advanced; otherwise fall through to the EME pipeline, which
            # terminates the game cleanly if it also fails to make progress.
            if occam_solved and state.levels_completed > level_index:
                result.levels_completed = max(result.levels_completed, state.levels_completed)
                logger.info(
                    "GAME %s L%d solved by Occam fast path (%s) in %d actions",
                    game_id, level_index, occam_info.get("strategy_used"), occam_spent,
                )
                self._record_level_win(level_index, occam_seq)
                self.scheduler.report_level_complete()
                self._advance_level(result, world_model, timer)
                continue
            if occam_solved:
                logger.warning(
                    "GAME %s L%d: Occam reported solve (%s) but levels_completed "
                    "stayed at %d — ignoring false solve, retrying Occam solvers "
                    "with cross-level cache disabled",
                    game_id, level_index, occam_info.get("strategy_used"),
                    state.levels_completed,
                )
                # The CrossLevelCache can replay a previous level's winning
                # sequence and report ``solved`` on a transient WIN reading even
                # though the engine did NOT advance ``levels_completed``. Rather
                # than abandoning the level to the (model-dependent, no-LLM
                # ⇒ empty-plan) EME pipeline, re-run Occam with the cache bypassed
                # so ComboSearch / ReplayBFS get a real attempt at this level.
                if not timer.is_phase_expired("EXPLORE"):
                    occam_seq, occam_solved, occam_info, state = self._try_occam_strategies(
                        env, state, timer, level_index, use_cache=False
                    )
                    # Record retry actions (avoid double-counting the first attempt).
                    retry_spent = int(occam_info.get("actions_spent", 0))
                    if retry_spent > 0:
                        result.actions_per_level[level_index] = (
                            result.actions_per_level.get(level_index, 0) + retry_spent
                        )
                    if occam_solved and state.levels_completed > level_index:
                        result.levels_completed = max(result.levels_completed, state.levels_completed)
                        logger.info(
                            "GAME %s L%d solved by Occam fast path (%s) in %d actions "
                            "(cache-disabled retry)",
                            game_id, level_index, occam_info.get("strategy_used"), retry_spent,
                        )
                        self._record_level_win(level_index, occam_seq)
                        self.scheduler.report_level_complete()
                        self._advance_level(result, world_model, timer)
                        continue

            # ── EXPLORE ──
            tdb, state, exp_stats = self.phase_explore(env, state, timer)
            explore_actions = exp_stats.get("actions_taken", 0)
            logger.info("GAME %s L%d explore: %d actions, %d states, cov=%.2f",
                        game_id, level_index, explore_actions,
                        exp_stats.get("unique_states", 0), exp_stats.get("coverage", 0.0))
            # Always record explore actions so the total action count reflects
            # real work done, even when the level is not completed.
            result.actions_per_level[level_index] = (
                result.actions_per_level.get(level_index, 0) + explore_actions
            )

            if state.levels_completed > level_index or state.game_state == GameState.WIN:
                result.levels_completed = state.levels_completed
                self._record_level_win(level_index, None)  # gap: not replayable
                self.scheduler.report_level_complete()
                self._advance_level(result, world_model, timer)
                continue
            if state.game_state == GameState.GAME_OVER:
                # Route to the loop-top handler, which attempts a RESET
                # recovery (or breaks once recoveries are exhausted).
                continue

            # ── MODEL ──
            world_model = self.phase_model(tdb, self._states_observed, timer, level_index)
            logger.info("GAME %s L%d model: conf=%.2f verified=%s rules=%d goal=%r",
                        game_id, level_index, world_model.confidence,
                        world_model.is_verified, len(world_model.rules),
                        (world_model.goal_hypothesis or "")[:40])

            # ── PLAN ──
            plan = self.phase_plan(
                world_model, state, timer,
                transition_db=tdb, states_observed=self._states_observed,
            )
            logger.info("GAME %s L%d plan: %d step(s)", game_id, level_index, len(plan))

            # ── EXECUTE ──
            success, state, actions_used = self.phase_execute(
                env, plan, state, timer, world_model, transition_db=tdb
            )
            result.actions_per_level[level_index] = (
                result.actions_per_level.get(level_index, 0) + actions_used
            )

            if success or state.levels_completed > level_index:
                result.levels_completed = state.levels_completed
                self._record_level_win(level_index, None)  # gap: not replayable
                self.scheduler.report_level_complete()
                self._advance_level(result, world_model, timer)
                continue

            # ── Level not solved: one informed-random fallback attempt ──
            # Give fallback_play the REMAINING game time (not just the EXECUTE
            # phase slice). In competition each game gets ~294s; if Occam and
            # the EME pipeline finished early, fallback should use the surplus
            # rather than stopping at the 30% EXECUTE phase boundary.
            remaining_game_time = game_budget - (time.time() - game_start)
            if remaining_game_time > 1.0:
                # Extend the EXECUTE phase budget to cover remaining game time
                # so fallback_play's ``is_phase_expired`` check does not kill it
                # prematurely.
                exec_used = timer.get_phase_elapsed("EXECUTE")
                timer.budgets["EXECUTE"] = exec_used + remaining_game_time
                logger.info("GAME %s L%d: EME failed, engaging fallback_play "
                            "(%.1fs remaining)", game_id, level_index, remaining_game_time)
                fb_ok, state, fb_actions = self.fallback_play(env, state, timer)
                result.actions_per_level[level_index] = (
                    result.actions_per_level.get(level_index, 0) + fb_actions
                )
                if fb_ok or state.levels_completed > level_index:
                    result.levels_completed = state.levels_completed
                    self._record_level_win(level_index, None)  # gap: not replayable
                    self.scheduler.report_level_complete()
                    self._advance_level(result, world_model, timer)
                    continue
            break

        result.levels_completed = max(result.levels_completed, state.levels_completed)
        result.total_levels = total_levels_guess or max(result.levels_completed, 1)
        result.time_spent = time.time() - game_start
        result.model_confidence = world_model.confidence if world_model else 0.0
        result.phase_timings = timer.get_all_timings()
        result.score_estimate = self._estimate_score(result)
        logger.info("=== GAME %s end: levels=%d/%d time=%.1fs score=%.3f ===",
                    game_id, result.levels_completed, result.total_levels,
                    result.time_spent, result.score_estimate)
        return result

    def _reset_for_new_game(self) -> None:
        """Fresh sub-module state at the start of each game."""
        self.explorer = InformationGainExplorer(self.config.get("explorer"))
        self.executor.reset_for_new_level()
        self.perceiver.reset_cache()
        self.occam_solver.reset_for_new_game()
        self._last_frame = None
        self._last_response = None
        self._states_observed = []
        # Winning action sequence per completed level (index == level_idx). Used
        # to replay the prefix after RESET so Occam searches the current level.
        self._level_win_sequences: list = []

    def _advance_level(
        self, result: GameResult, world_model: Optional[WorldModel], timer: PhaseTimer
    ) -> None:
        """ADAPT + reset explorer/executor for the next level."""
        self.phase_adapt(result, world_model, timer)
        self.explorer.reset_for_new_level()
        self.executor.reset_for_new_level()
        self._states_observed = []

    def _record_level_win(self, level_index: int, seq) -> None:
        """Store the winning sequence for *level_index* so later levels can
        replay it as a rewind prefix after RESET (which restarts at level 0).

        Index-aligned (padded with ``None`` for any level solved by a
        non-replayable path) so the prefix builder can detect gaps.
        """
        while len(self._level_win_sequences) <= level_index:
            self._level_win_sequences.append(None)
        self._level_win_sequences[level_index] = list(seq) if seq else None

    # ══════════════════════════════════════════════════════════════════════
    # Occam deterministic fast path
    # ══════════════════════════════════════════════════════════════════════

    def _make_occam_fns(self, env, prefix: Optional[list] = None):
        """Build the ``(step_fn, reset_fn, perceive_fn)`` triple Occam expects.

        * ``step_fn(action, x=None, y=None)`` -> raw engine response
        * ``reset_fn()``                       -> raw response at the level start
        * ``perceive_fn(response)``            -> :class:`State` (or ``None``)

        All three reuse the agent's existing fault-tolerant plumbing so frame
        decoding and caching stay consistent with the rest of the pipeline.

        ``prefix`` is the concatenation of the winning action sequences for all
        levels already completed in this game. The arcengine ``RESET`` action
        restarts the game from **level 0** (it does NOT preserve
        ``levels_completed`` — verified empirically), so to rewind to the start
        of the *current* level ``reset_fn`` issues RESET and then replays
        ``prefix``. Without this, every Occam search on level k>0 would silently
        re-search level 0 and report a bogus solve that never advances the game.
        """
        prefix_actions = list(prefix or [])

        def step_fn(action, x=None, y=None):
            coords = (int(x), int(y)) if (x is not None and y is not None) else None
            return self.step_env(env, int(action), coords)

        def reset_fn():
            # ``GameEnvironment.reset()`` is *cached* (competition rule: an env
            # is only ``make()``'d once), so a second call replays the stored
            # initial frame WITHOUT rewinding the live engine. Occam calls
            # ``reset_fn()`` constantly to replay a sequence from the level
            # start; with the cached reset the engine keeps advancing and ends
            # up deep in the level (often one action from GAME_OVER), which
            # corrupts the whole search and poisons the frame the EXPLORE phase
            # inherits. The real rewind is the RESET action (0): the engine maps
            # it to ``level_reset`` once actions have been taken, restoring the
            # CURRENT level to NOT_FINISHED while preserving levels_completed.
            resp = self.step_env(env, int(Action.RESET), None)
            grid = self.get_frame_data(resp)[0] if resp is not None else None
            if grid is None:
                # Nothing usable from RESET (e.g. called before any action);
                # fall back to the cached initial frame.
                return self.reset_env(env)
            # RESET lands on level 0; replay the winning prefix so the search
            # restarts from the *current* level rather than the whole game.
            for a in prefix_actions:
                if isinstance(a, tuple):
                    aid, ax, ay = a
                    resp = self.step_env(env, int(aid), (int(ax), int(ay)))
                else:
                    resp = self.step_env(env, int(a), None)
                if resp is None or self.get_frame_data(resp)[0] is None:
                    # Prefix replay broke (GAME_OVER / engine fault). Return the
                    # last usable frame; the caller's level guard rejects any
                    # bogus solve because levels_completed will not have advanced.
                    break
            return resp

        def perceive_fn(response):
            if response is None:
                return None
            grid, gs, lc, aa = self.get_frame_data(response)
            if grid is None:
                return None
            try:
                return self.perceiver.perceive(grid, gs, lc, aa)
            except Exception:  # pragma: no cover - defensive
                return None

        return step_fn, reset_fn, perceive_fn

    def _get_occam_budget_fraction(self) -> float:
        """Adaptive Occam share of the EXPLORE budget.

        When the LLM is reachable the symbolic pipeline (EXPLORE→MODEL→PLAN)
        is viable, so split the budget roughly evenly (0.5). Without an LLM
        the empirical model yields no usable plans and Occam is the only
        effective strategy, so it gets the lion's share (0.85). An explicit
        ``occam_budget_fraction`` config value always wins.

        ``LLMInterface.is_available()`` caches its probe result, so this is
        cheap to call per level.
        """
        if self._occam_budget_override:
            return self.occam_budget_fraction
        llm = getattr(self.modeler, "llm", None)
        try:
            if llm is not None and llm.is_available():
                return 0.5
        except Exception:  # pragma: no cover - defensive
            logger.debug("LLM availability probe failed", exc_info=True)
        return 0.85

    def _collect_effective_clicks(self) -> Optional[list]:
        """Collect effective click positions from the explorer's dense_click_scan.

        Returns a list of (x, y) tuples if available and discriminative (≤ 16
        positions), else None. This allows the Occam solver to use pre-discovered
        effective click positions as a virtual action set instead of probing the
        full 64x64 coordinate space.
        """
        try:
            clicks = getattr(self.explorer, '_dense_scan_effective', None)
            if clicks and len(clicks) <= 16:
                return list(clicks)
            # Also check the per-state effective coords
            eff_coords = getattr(self.explorer, '_effective_coords', None)
            if eff_coords:
                all_coords = []
                for coords_list in eff_coords.values():
                    all_coords.extend(coords_list)
                if all_coords:
                    # Deduplicate while preserving order
                    seen = set()
                    unique = []
                    for c in all_coords:
                        if c not in seen:
                            seen.add(c)
                            unique.append(c)
                    # Only use if discriminative (small set)
                    if len(unique) <= 16:
                        return unique
        except Exception:  # pragma: no cover - defensive
            logger.debug("failed to collect effective clicks", exc_info=True)
        return None

    def _try_occam_strategies(
        self, env, current_state: State, phase_timer: PhaseTimer, level_idx: int,
        use_cache: bool = True,
    ) -> tuple:
        """Fast path: attempt a deterministic solve before LLM modeling.

        Budget: up to ``_get_occam_budget_fraction()`` of the EXPLORE phase
        time (adaptive: 0.5 with a live LLM, 0.85 without; config
        ``occam_budget_fraction`` overrides), and never more than the EXPLORE
        budget that actually remains. Runs inside the EXPLORE phase timer so
        the split is enforced and ``phase_timings`` records EXPLORE even on an
        instant solve.

        Returns ``(sequence, solved, info, state)`` where ``state`` is always
        re-synced with the live environment (post-win on success, level start
        on failure) so the caller can continue safely either way.
        """
        info = {
            "strategy_used": None, "actions_spent": 0, "time_spent": 0.0,
            "effective_actions": [], "is_navigation_game": False,
        }
        if not self.occam_enabled or current_state is None:
            return None, False, info, current_state

        phase_timer.start_phase("EXPLORE")
        try:
            explore_budget = phase_timer.get_phase_budget("EXPLORE")
            remaining = phase_timer.get_phase_remaining("EXPLORE")
            occam_budget = max(0.5, min(
                explore_budget * self._get_occam_budget_fraction(), remaining))
            # Replay prefix: winning sequences of all levels completed so far, so
            # reset_fn rewinds to the CURRENT level start (RESET alone → level 0).
            # Stop at the first level with no recorded sequence (e.g. one solved
            # by explore/fallback): past a gap we cannot reliably rewind, and the
            # caller's ``levels_completed > level_index`` guard rejects any solve
            # found from the wrong level, so this degrades safely.
            prefix: list = []
            for seq in self._level_win_sequences[:level_idx]:
                if not seq:
                    break
                prefix.extend(seq)
            step_fn, reset_fn, perceive_fn = self._make_occam_fns(env, prefix)
            self.occam_solver.time_budget = occam_budget

            # Collect effective click positions from explorer's dense_click_scan
            effective_clicks = self._collect_effective_clicks()

            # ── Death avoidance: pass lethal transition data to Occam ──
            lethal_data = self.explorer.transition_db.get_lethal_transitions()

            available = [int(a) for a in (current_state.available_actions or ALL_ACTIONS)]
            seq, solved, info = self.occam_solver.solve_level(
                step_fn, reset_fn, perceive_fn, available, current_state, level_idx,
                use_cache=use_cache, effective_clicks=effective_clicks,
                lethal_transitions=lethal_data or None,
            )

            # Re-sync state with the live environment. On success the env sits
            # at the just-completed state; on failure Occam left it at the
            # level start. ``_last_response`` reflects whichever applies.
            new_state = perceive_fn(self._last_response) or current_state

            if solved:
                self.occam_solver.record_level_result(
                    level_idx, seq, info.get("effective_actions", []), True
                )
                self.scheduler.report_action(made_progress=True)
                # Record the post-win state as a goal so the transition-graph
                # planner can reuse it on later levels of the same game (best
                # effort — the caller still validates levels_completed).
                try:
                    sig = getattr(new_state, "state_signature", None)
                    if sig:
                        self.explorer.transition_db.add_goal_state(sig)
                except Exception:  # pragma: no cover - defensive
                    logger.debug("failed to record Occam win as goal state",
                                 exc_info=True)
                return seq, True, info, new_state

            # Feed Occam's cheap discoveries into the explorer so the LLM path
            # does not re-probe no-op actions. (Best-effort; explorer keeps its
            # own bookkeeping.)
            return None, False, info, new_state
        except Exception:  # pragma: no cover - isolate Occam faults
            logger.exception("_try_occam_strategies failed")
            return None, False, info, current_state
        finally:
            phase_timer.end_phase()

    # ══════════════════════════════════════════════════════════════════════
    # Phases
    # ══════════════════════════════════════════════════════════════════════

    def phase_perceive(self, env, phase_timer: PhaseTimer, reset: bool = False) -> Optional[State]:
        """Phase 0 — obtain and abstract the current frame.

        When *reset* is True (game start) the environment is reset to fetch a
        fresh initial frame; otherwise the last cached frame is reused, which
        keeps PERCEIVE effectively free between levels.
        """
        phase_timer.start_phase("PERCEIVE")
        try:
            if reset or self._last_frame is None:
                self.reset_env(env)
            frame = self._last_frame
            if frame is None or frame[0] is None:
                logger.warning("phase_perceive: no frame available")
                return None
            grid, gs, lc, aa = frame
            return self.perceiver.perceive(grid, gs, lc, aa)
        except Exception:  # pragma: no cover
            logger.exception("phase_perceive failed")
            return None
        finally:
            phase_timer.end_phase()

    def phase_explore(
        self, env, current_state: State, phase_timer: PhaseTimer
    ) -> tuple[TransitionDB, State, dict]:
        """Phase 1 — information-gain exploration (free actions).

        Drives :class:`InformationGainExplorer` until its own stopping rule
        fires, the EXPLORE budget expires, or a terminal game state appears.
        Returns ``(transition_db, final_state, stats)``.
        """
        phase_timer.start_phase("EXPLORE")
        explore_budget = phase_timer.get_phase_budget("EXPLORE")
        state = current_state
        self._states_observed = [state]
        explore_recoveries = 0
        explore_non_novel = 0
        explore_info_mark = -1
        try:
            while not phase_timer.is_phase_expired("EXPLORE"):
                time_remaining = phase_timer.get_phase_remaining("EXPLORE")
                action, coords = self.explorer.select_action(state)
                response = self.step_env(env, int(action), coords)
                if response is None:
                    break
                grid, gs, lc, aa = self.get_frame_data(response)
                if grid is None:
                    # A None grid almost always means the engine returned a
                    # terminal frame (GAME_OVER carries no board). Recover the
                    # current level with a RESET so exploration continues
                    # instead of dying at 0 actions with a stale NOT_FINISHED
                    # state that hides the GAME_OVER from the outer loop.
                    if gs == int(GameState.GAME_OVER):
                        # Record the fatal transition first so the explorer
                        # stops re-selecting the action that ended the game.
                        self.explorer.observe_result(
                            state, action, coords,
                            self._synthetic_terminal_state(GameState.GAME_OVER, lc),
                        )
                        if explore_recoveries < MAX_LOOP_RECOVERIES:
                            (recovered, explore_recoveries,
                             explore_non_novel, explore_info_mark) = (
                                self._try_gameover_recovery(
                                    env, state, explore_recoveries,
                                    explore_non_novel, explore_info_mark,
                                )
                            )
                            if recovered is not None:
                                state = recovered
                                self._states_observed.append(state)
                                continue
                    break
                next_state = self.perceiver.perceive(grid, gs, lc, aa)
                self.explorer.observe_result(state, action, coords, next_state)
                self._states_observed.append(next_state)
                progressed = next_state.state_signature != state.state_signature
                self.scheduler.report_action(made_progress=progressed)
                state = next_state

                if state.game_state in (GameState.WIN, GameState.GAME_OVER):
                    break
                if state.levels_completed > current_state.levels_completed:
                    break
                stop, reason = self.explorer.should_stop(time_remaining, explore_budget)
                if stop:
                    logger.debug("explore stop: %s", reason)
                    break
        except Exception:  # pragma: no cover
            logger.exception("phase_explore failed")
            self.scheduler.report_exploration_failure()
        finally:
            phase_timer.end_phase()
        return self.explorer.get_transition_db(), state, self.explorer.get_exploration_stats()

    def phase_model(
        self,
        transition_db: TransitionDB,
        states_observed: list[State],
        phase_timer: PhaseTimer,
        level_index: int,
    ) -> WorldModel:
        """Phase 2 — build a verified symbolic world model.

        Delegates to :class:`SymbolicModeler`, which already degrades to an
        empirical transition-table model when the LLM is unavailable or the
        verification pass rate is too low. Never raises.
        """
        phase_timer.start_phase("MODEL")
        model: Optional[WorldModel] = None
        try:
            model = self.modeler.build_model(transition_db, states_observed, level_index)
        except Exception:  # pragma: no cover
            logger.exception("phase_model failed")
            self.scheduler.report_model_failure()
        finally:
            phase_timer.end_phase()

        if model is None:
            model = WorldModel(level_index=level_index)
        if model.confidence < self.model_confidence_threshold:
            logger.info("Model confidence %.2f < %.2f threshold (planning will "
                        "lean on empirical transitions)",
                        model.confidence, self.model_confidence_threshold)
        return model

    def phase_plan(
        self, world_model: WorldModel, current_state: State, phase_timer: PhaseTimer,
        transition_db=None, states_observed: Optional[list] = None,
    ) -> list[PlanStep]:
        """Phase 3 — search the model for an optimal action sequence.

        Returns ``[]`` when no plan is found; the caller then resorts to
        :meth:`fallback_play`. Planning is internally time-capped by the
        planner (``PLANNER_TIME_LIMIT``), so this phase stays fast.

        When *transition_db* is supplied the planner can fall back to BFS on
        observed transitions if the symbolic model is unusable.
        """
        phase_timer.start_phase("PLAN")
        plan: list[PlanStep] = []
        try:
            # Cap the planner's aggregate search at the PLAN phase budget so a
            # stubborn model cannot burn 4x time_limit across the BFS->A*->
            # hierarchical->greedy ladder and starve EXECUTE / fallback_play.
            budget = phase_timer.get_phase_remaining("PLAN")
            plan = self.planner.plan(
                world_model, current_state, time_budget=budget,
                transition_db=transition_db, states_observed=states_observed,
            ) or []
        except Exception:  # pragma: no cover
            logger.exception("phase_plan failed")
            self.scheduler.report_planning_failure()
        finally:
            phase_timer.end_phase()
        return plan

    def phase_execute(
        self,
        env,
        plan: list[PlanStep],
        current_state: State,
        phase_timer: PhaseTimer,
        world_model: Optional[WorldModel] = None,
        transition_db=None,
    ) -> tuple[bool, State, int]:
        """Phase 4 — run the plan, re-planning around deviations.

        On a major deviation or a stuck state (and while budget remains) the
        executor's result is discarded, a short re-exploration gathers fresh
        transitions, the model re-plans from the new state, and execution is
        retried — up to ``max_deviations + 1`` attempts.
        """
        phase_timer.start_phase("EXECUTE")
        state = current_state
        step_fn = lambda a, c: self.step_env(env, a, c)  # noqa: E731
        total_actions = 0
        success = False
        attempts = 0
        max_attempts = self.executor.max_deviations + 1
        try:
            while attempts < max_attempts and not phase_timer.is_phase_expired("EXECUTE"):
                attempts += 1
                ok, state, used, info = self.executor.execute_plan(plan, step_fn, state)
                total_actions += used
                logger.info("GAME execute attempt %d: ok=%s used=%d info=%s",
                            attempts, ok, used, info)
                self.scheduler.report_action(made_progress=ok)

                if ok:
                    success = True
                    break
                if info.startswith("game_over") or info.startswith("abort"):
                    break
                if info.startswith("major_deviation") or info.startswith("stuck"):
                    self.scheduler.report_deviation()
                    if phase_timer.is_phase_expired("EXECUTE"):
                        break
                    state = self._brief_reexplore(env, state, self.executor.reexplore_actions)
                    if state.game_state in (GameState.WIN, GameState.GAME_OVER):
                        success = state.levels_completed > current_state.levels_completed
                        break
                    if world_model is not None:
                        try:
                            plan = self.planner.plan(
                                world_model, state,
                                time_budget=phase_timer.get_phase_remaining("EXECUTE"),
                                transition_db=transition_db,
                            ) or []
                        except Exception:  # pragma: no cover
                            logger.exception("re-plan failed")
                    if not plan:
                        break
                else:
                    # plan_exhausted / minor drift with no completion → stop.
                    break
        except Exception:  # pragma: no cover
            logger.exception("phase_execute failed")
        finally:
            phase_timer.end_phase()
        return success, state, total_actions

    def phase_adapt(
        self, game_result_so_far: GameResult, world_model: Optional[WorldModel],
        phase_timer: PhaseTimer,
    ) -> dict:
        """Phase 5 — adapt the pipeline for the next level.

        Keeps a sufficiently confident world model (rules rarely change
        between levels of the same game), halves the next level's EXPLORE
        budget, and surfaces the running goal hypothesis for the planner.
        """
        phase_timer.start_phase("ADAPT")
        try:
            reuse = bool(world_model and world_model.confidence >= 0.5)
            info = {
                "reuse_model": reuse,
                "model_confidence": world_model.confidence if world_model else 0.0,
                "goal_hypothesis": world_model.goal_hypothesis if world_model else "",
                "levels_completed": game_result_so_far.levels_completed,
                "reduce_explore_budget": reuse,
            }
            if reuse:
                # Model already covers the mechanics → explore less next level.
                cur = phase_timer.budgets.get("EXPLORE", 0.0)
                phase_timer.budgets["EXPLORE"] = cur * 0.5
            return info
        finally:
            phase_timer.end_phase()

    # ══════════════════════════════════════════════════════════════════════
    # Fallback + helpers
    # ══════════════════════════════════════════════════════════════════════

    def fallback_play(
        self, env, current_state: State, phase_timer: PhaseTimer
    ) -> tuple[bool, State, int]:
        """Informed play when the EME pipeline cannot solve a level.

        Strategy ladder:
        1. If goal states are known from transitions: use TransitionGraphPlanner
           to navigate toward them via BFS on the observed graph.
        2. If no goal known: use plan_to_novel() to explore frontier states.
        3. Only fall back to explorer IG-based selection when graph is exhausted.

        This guarantees we never score zero purely because modeling failed.
        """
        phase_timer.start_phase("EXECUTE")
        state = current_state
        start_levels = state.levels_completed
        actions = 0
        success = False
        fb_recoveries = 0
        fb_non_novel = 0
        fb_info_mark = -1
        try:
            # Try transition-graph-guided play first.
            tg_plan = self._get_fallback_tg_plan(state)
            plan_idx = 0

            while not phase_timer.is_phase_expired("EXECUTE"):
                # If we have a transition-graph plan, follow it.
                if tg_plan and plan_idx < len(tg_plan):
                    step = tg_plan[plan_idx]
                    action = step.action
                    coords = step.coords
                    # ── Death avoidance: skip lethal planned actions ──
                    current_sig = state.state_signature
                    tdb = self.explorer.transition_db
                    if tdb.is_lethal(current_sig, int(action), coords):
                        logger.debug("fallback_play: TG plan action %d is lethal "
                                     "from state %s — replanning",
                                     int(action), current_sig[:8])
                        tg_plan = self._get_fallback_tg_plan(state)
                        plan_idx = 0
                        if tg_plan and plan_idx < len(tg_plan):
                            step = tg_plan[plan_idx]
                            action = step.action
                            coords = step.coords
                        else:
                            # No safe plan available — use explorer selection
                            action, coords = self.explorer.select_action(state)
                else:
                    # Fall back to explorer IG-based selection (already lethal-aware).
                    action, coords = self.explorer.select_action(state)

                response = self.step_env(env, int(action), coords)
                if response is None:
                    logger.info("fallback_play: env returned no response after "
                                "%d action(s) — stopping", actions)
                    break
                grid, gs, lc, aa = self.get_frame_data(response)
                if grid is None:
                    # Terminal frame (GAME_OVER carries no board): recover.
                    if gs == int(GameState.GAME_OVER):
                        self.explorer.observe_result(
                            state, action, coords,
                            self._synthetic_terminal_state(GameState.GAME_OVER, lc),
                        )
                        if fb_recoveries < MAX_LOOP_RECOVERIES:
                            (recovered, fb_recoveries, fb_non_novel,
                             fb_info_mark) = self._try_gameover_recovery(
                                env, state, fb_recoveries,
                                fb_non_novel, fb_info_mark,
                            )
                            if recovered is not None:
                                state = recovered
                                tg_plan = self._get_fallback_tg_plan(state)
                                plan_idx = 0
                                continue
                    logger.info("fallback_play: terminal frame (grid=None, "
                                "game_state=%s) after %d action(s) — stopping",
                                gs, actions)
                    break
                next_state = self.perceiver.perceive(grid, gs, lc, aa)
                self.explorer.observe_result(state, action, coords, next_state)
                actions += 1
                self.scheduler.report_action(
                    made_progress=next_state.state_signature != state.state_signature
                )
                state = next_state
                if state.levels_completed > start_levels or state.game_state == GameState.WIN:
                    success = True
                    break
                if state.game_state == GameState.GAME_OVER:
                    # Try RESET recovery instead of giving up immediately.
                    if fb_recoveries < MAX_LOOP_RECOVERIES:
                        (recovered, fb_recoveries, fb_non_novel,
                         fb_info_mark) = self._try_gameover_recovery(
                            env, state, fb_recoveries,
                            fb_non_novel, fb_info_mark,
                        )
                        if recovered is not None:
                            state = recovered
                            tg_plan = self._get_fallback_tg_plan(state)
                            plan_idx = 0
                            continue
                    logger.info("fallback_play: GAME_OVER after %d action(s), "
                                "%d recoveries — stopping", actions, fb_recoveries)
                    break
                if actions >= self.fallback_max_actions:
                    logger.info("fallback_play: max_actions cap (%d) reached",
                                self.fallback_max_actions)
                    break

                # Advance or invalidate the transition-graph plan.
                if tg_plan and plan_idx < len(tg_plan):
                    expected = tg_plan[plan_idx].expected_next_state
                    if expected and state.state_signature == expected:
                        plan_idx += 1
                    else:
                        # Deviated from expected state → replan.
                        tg_plan = self._get_fallback_tg_plan(state)
                        plan_idx = 0
        except Exception:  # pragma: no cover
            logger.exception("fallback_play failed")
        finally:
            phase_timer.end_phase()
        return success, state, actions

    def _get_fallback_tg_plan(self, state: State) -> list:
        """Generate a transition-graph plan for fallback_play.

        Returns a plan toward known goal states, or toward frontier states
        if no goals are known yet.  Returns [] when graph guidance is not
        available (empty graph, no goals, no frontiers).
        """
        tdb = self.explorer.transition_db
        state_graph = tdb.get_state_graph()
        if not state_graph:
            return []

        current_sig = state.state_signature

        # 1) Try to reach known goal states. Prefer the TransitionDB's
        #    explicitly tracked goals (auto-detected on every level-up / WIN
        #    and seeded by Occam solves) over the fragile description parsing.
        goal_states = tdb.get_goal_states()
        if not goal_states and self._states_observed:
            goal_states = self._tg_planner.find_goal_states_from_states(
                self._states_observed
            )
        if not goal_states:
            goal_states = self._tg_planner.find_goal_states(
                tdb.get_all_transitions()
            )
        if goal_states:
            plan = self._tg_planner.plan(state_graph, current_sig, goal_states)
            if plan:
                logger.debug("fallback_play: TG plan to goal (%d steps)", len(plan))
                return plan

        # 2) No goal reachable → plan to nearest frontier state.
        plan = self._tg_planner.plan_to_novel(
            state_graph, current_sig, self.explorer.unique_states
        )
        if plan:
            logger.debug("fallback_play: TG plan to frontier (%d steps)", len(plan))
        return plan

    def _try_gameover_recovery(
        self,
        env,
        state: State,
        recoveries_so_far: int,
        non_novel_streak: int = 0,
        last_new_info: int = -1,
        max_non_novel: int = 3,
    ) -> tuple:
        """GAME_OVER recovery with an adaptive productivity guard.

        Lethal games can end the run within dozens of actions, so a small
        fixed recovery cap gives up while plenty of budget remains. Since
        RESET is free apart from wall-clock, keep recovering as long as the
        attempts stay *productive*: a recovery is productive when the run
        since the previous death yielded new information (new states or
        transitions observed by the explorer). After ``max_non_novel``
        consecutive unproductive deaths the level is exhausted for our
        current strategy and we stop instead of looping on RESET forever.

        Returns ``(recovered_state_or_None, new_recoveries, new_streak,
        new_info_mark)``. ``None`` means the caller should give up.
        """
        recovered = self._recover_from_game_over(env, state, 0)
        recoveries_so_far += 1
        if recovered.game_state == GameState.GAME_OVER:
            return None, recoveries_so_far, non_novel_streak, last_new_info
        new_info_mark = self.explorer._total_new_info
        if last_new_info >= 0 and new_info_mark == last_new_info:
            non_novel_streak += 1
            if non_novel_streak >= max_non_novel:
                logger.info(
                    "GAME_OVER recovery unproductive %d time(s) in a row "
                    "(no new info since deaths) — giving up on this level",
                    non_novel_streak,
                )
                return None, recoveries_so_far, non_novel_streak, new_info_mark
        else:
            non_novel_streak = 0
        self.explorer.unique_states.add(recovered.state_signature)
        return recovered, recoveries_so_far, non_novel_streak, new_info_mark

    def _recover_from_game_over(
        self, env, state: State, recoveries_so_far: int
    ) -> State:
        """Attempt to recover the current level after a GAME_OVER via RESET.

        Issues ``RESET`` (action 0) directly through :meth:`step_env` so the
        engine performs a real ``level_reset`` (``env.reset()`` is cached by the
        adapter and would not touch the engine). Returns the freshly perceived
        State, or the original *state* unchanged when recovery is not possible
        (cap reached, engine/parse failure), which lets the caller break out.
        """
        if recoveries_so_far >= MAX_GAMEOVER_RECOVERIES:
            return state
        response = self.step_env(env, int(Action.RESET), None)
        if response is None:
            return state
        grid, gs, lc, aa = self.get_frame_data(response)
        if grid is None:
            return state
        try:
            return self.perceiver.perceive(grid, gs, lc, aa)
        except Exception:  # pragma: no cover - defensive
            logger.exception("_recover_from_game_over: perceive failed")
            return state

    @staticmethod
    def _synthetic_terminal_state(game_state: GameState,
                                  levels_completed: int = 0) -> State:
        """Build a placeholder :class:`State` for a terminal frame.

        A GAME_OVER/WIN frame carries no board (``grid is None``), so the
        perceiver cannot build a real State. We still want the explorer to
        *record* the fatal ``(state, action) -> terminal`` transition, so its
        information-gain selection stops re-picking the action that just ended
        the game. The synthetic signature is unique per terminal kind and never
        collides with a real perceived state.
        """
        sig = "__%s__" % game_state.name
        return State(
            grid_hash=sig,
            objects=[],
            state_signature=sig,
            levels_completed=levels_completed,
            game_state=game_state,
            available_actions=[],
            raw_grid=[],
            timestamp=time.time(),
        )

    def _brief_reexplore(self, env, state: State, n_actions: int) -> State:
        """Take up to *n_actions* exploratory steps to recover from a deviation."""
        for _ in range(max(0, n_actions)):
            action, coords = self.explorer.select_action(state)
            response = self.step_env(env, int(action), coords)
            if response is None:
                break
            grid, gs, lc, aa = self.get_frame_data(response)
            if grid is None:
                break
            next_state = self.perceiver.perceive(grid, gs, lc, aa)
            self.explorer.observe_result(state, action, coords, next_state)
            state = next_state
            if state.game_state in (GameState.WIN, GameState.GAME_OVER):
                break
        return state

    # ── environment plumbing ────────────────────────────────────────────

    def step_env(self, env, action: Optional[int], coords: Optional[tuple[int, int]] = None):
        """Fault-tolerant wrapper around ``env.step``.

        Converts our integer action (and optional ``(x, y)`` for ACTION6) into
        whatever call signature the gateway/engine accepts, caching the parsed
        frame for the perceiver. Returns the raw response, or ``None`` on any
        network / timeout / invalid-response error.
        """
        action_int = int(action) if action is not None else None
        response: object = None
        try:
            if coords is not None and action_int == COORDINATE_ACTION:
                x, y = coords
                try:
                    response = env.step(action_int, x=int(x), y=int(y))
                except TypeError:
                    response = env.step(action_int, (int(x), int(y)))
            else:
                try:
                    response = env.step(action_int)
                except TypeError:
                    response = env.step(action_int, None)
        except Exception:  # pragma: no cover - engine/network faults
            logger.exception("step_env failed (action=%s coords=%s)", action_int, coords)
            return None
        self._cache_frame(response)
        return response

    def reset_env(self, env):
        """Fetch the initial frame via ``env.reset()`` (or a null step)."""
        response: object = None
        try:
            if hasattr(env, "reset"):
                response = env.reset()
            else:
                response = env.step(None)
        except TypeError:
            try:
                response = env.step(0)
            except Exception:  # pragma: no cover
                logger.exception("reset_env fallback failed")
                return None
        except Exception:  # pragma: no cover
            logger.exception("reset_env failed")
            return None
        self._cache_frame(response)
        return response

    def _cache_frame(self, response: object):
        """Parse and remember the latest frame for cheap re-perception."""
        grid, gs, lc, aa = parse_frame_response(response)
        if grid is not None:
            self._last_frame = (grid, gs, lc, aa)
        self._last_response = response
        return grid, gs, lc, aa

    def get_frame_data(self, response: object) -> tuple[Optional[list[list[int]]], int, int, list[int]]:
        """Extract ``(grid, game_state, levels_completed, available_actions)``.

        Thin pass-through to :func:`executor.parse_frame_response` so the whole
        agent shares one frame-decoding implementation (handles both
        ``FrameData`` and ``FrameDataRaw`` shapes, objects and dicts).
        """
        return parse_frame_response(response)

    # ── scoring / output ────────────────────────────────────────────────

    def _estimate_score(self, result: GameResult) -> float:
        """Proxy RHAE score using a nominal human baseline per level.

        Only scores COMPLETED levels (levels_completed > 0). Actions taken on
        incomplete levels do not contribute to the score — this matches the
        competition metric where only level completions count.
        """
        if result.levels_completed <= 0:
            return 0.0
        # Only include actions for levels that were actually completed.
        # actions_per_level keys are level indices; we score levels 0..N-1
        # where N = levels_completed.
        pairs = [
            (self.human_baseline_actions, a)
            for lvl, a in result.actions_per_level.items()
            if a > 0 and int(lvl) < result.levels_completed
        ]
        if not pairs:
            return 0.0
        return game_score(pairs)

    def write_submission(
        self, results: dict, output_path: str = "/kaggle/working/submission.parquet"
    ) -> Optional[str]:
        """Serialize per-game results to ``parquet`` (or a JSON side-car).

        The scorecard is written as one row per game. ``pandas``/``pyarrow``
        are used when importable (standard on Kaggle); otherwise a JSON file
        with the same records is written so the data is never lost.

        Returns the path actually written, or ``None`` on total failure.
        """
        rows = []
        for gid, r in results.items():
            rows.append({
                "game_id": gid,
                "levels_completed": int(r.levels_completed),
                "total_levels": int(r.total_levels),
                "time_spent": round(float(r.time_spent), 3),
                "model_confidence": round(float(r.model_confidence), 4),
                "score_estimate": round(float(r.score_estimate), 4),
                "actions_per_level": json.dumps(r.actions_per_level),
                "phase_timings": json.dumps(r.phase_timings),
            })

        try:
            import pandas as pd  # optional, Kaggle-provided
            pd.DataFrame(rows).to_parquet(output_path, index=False)
            logger.info("Wrote submission parquet: %s (%d rows)", output_path, len(rows))
            return output_path
        except Exception:
            logger.warning("Parquet write unavailable (%s); falling back to JSON",
                           traceback.format_exc().splitlines()[-1])

        json_path = output_path.rsplit(".", 1)[0] + ".json"
        try:
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(rows, fh, indent=2)
            logger.info("Wrote submission JSON: %s (%d rows)", json_path, len(rows))
            return json_path
        except Exception:  # pragma: no cover
            logger.exception("JSON submission write failed")
            return None

    def get_run_summary(self) -> dict:
        """Comprehensive run snapshot for logging / telemetry."""
        summary = self.scheduler.get_progress_summary()
        summary["agent"] = {
            "model_name": self.model_name,
            "llm_base_url": self.llm_base_url,
            "model_confidence_threshold": self.model_confidence_threshold,
        }
        summary["executor"] = self.executor.get_execution_stats()
        return summary

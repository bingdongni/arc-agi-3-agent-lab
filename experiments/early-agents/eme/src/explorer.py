"""EME Explorer Module — Information-Theoretic Exploration Engine.

The core innovation of the EME architecture. Actions on incomplete ARC-AGI-3
levels are FREE (no score penalty, only wall-clock cost), so we explore
aggressively to build a complete transition database that the Modeler and
Planner can later exploit.

Strategy:
    1. Systematic probing: try every available action from initial states.
    2. Information-gain maximization: score actions by expected novelty,
       transition uncertainty, and coverage gaps.
    3. Stochastic detection: repeat observations to distinguish deterministic
       from probabilistic environments.
    4. Early stopping: halt when coverage threshold met, model stabilizes,
       or time budget exhausted.

Performance target: < 1 ms per select_action() call.
Pure standard-library Python; no external dependencies.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import Counter, defaultdict
from typing import Optional

from .config import (
    COORDINATE_ACTION,
    EXPLORER_ALPHA,
    EXPLORER_BETA,
    EXPLORER_COVERAGE_THRESHOLD,
    EXPLORER_GAMMA,
    EXPLORER_MAX_ACTIONS,
    EXPLORER_STABILITY_WINDOW,
    GRID_SIZE,
    LETHAL_CONFIRM_THRESHOLD,
    LETHAL_DEAD_END_PENALTY,
    LETHAL_EXPLORATION_BUDGET,
    LETHAL_GOALSEEK_PENALTY,
    LETHAL_PENALTY_FACTOR,
    LETHAL_PROVISIONAL_FACTOR,
    LETHAL_PROVISIONAL_GOALSEEK,
)
from .types import Action, GameObject, GameState, State, Transition

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# TransitionDB
# ──────────────────────────────────────────────────────────────────────────


class TransitionDB:
    """Stores all observed state transitions for a game/level.

    Key structure: ``(state_signature, action)`` → list of observations.
    Each observation records the next_state_signature, optional coordinates,
    and a change description. Handles stochastic environments by storing
    ALL outcomes and tracking their frequencies.

    Memory footprint: ~200 transitions with 50 unique states ≈ 50 KB.
    """

    def __init__(self) -> None:
        # Primary storage: (state_sig, action) → list of Transition objects
        self._transitions: dict[tuple[str, Action], list[Transition]] = defaultdict(list)
        # Outcome frequency: (state_sig, action) → Counter of next_state_sig
        self._outcomes: dict[tuple[str, Action], Counter] = defaultdict(Counter)
        # All transitions in chronological order
        self._all: list[Transition] = []
        # States that caused significant changes (for IG bonus)
        self._high_impact_pairs: set[tuple[str, Action]] = set()
        # State signatures where a level was completed or the game was won.
        # Populated by :meth:`record` (auto-detected from levels_completed /
        # game_state on the source and next State) and by :meth:`add_goal_state`
        # (manual marking, e.g. after an Occam solve). The TransitionGraphPlanner
        # consumes this via :meth:`get_goal_states` to target BFS at a known win.
        self._goal_states: set[str] = set()
        # ── Lethal transition tracking (death avoidance) ──
        # (state_sig, action, coords) tuples that led to GAME_OVER *at least*
        # ``LETHAL_CONFIRM_THRESHOLD`` times. A single death is NOT enough to
        # confirm lethality: many games use death as part of a trial-and-error
        # loop or are non-deterministic, so banning after one GAME_OVER blocks
        # the only path forward (this is what regressed ls20).
        self._lethal_transitions: set[tuple[str, int, Optional[tuple]]] = set()
        # Per-triple death counter — drives the confirmation threshold above.
        self._lethal_counts: dict[tuple[str, int, Optional[tuple]], int] = defaultdict(int)
        # States from which at least one *confirmed* lethal action was observed
        self._lethal_states: set[str] = set()
        # Number of deaths required before a triple is treated as lethal.
        self._lethal_confirm_threshold: int = max(1, LETHAL_CONFIRM_THRESHOLD)

    def record(
        self,
        state: State,
        action: Action,
        coords: Optional[tuple[int, int]],
        next_state: State,
        change_desc: str = "",
    ) -> Transition:
        """Record a single transition observation.

        Parameters
        ----------
        state : State
            Source state before the action.
        action : Action
            Action taken.
        coords : tuple or None
            Coordinates for ACTION6, None otherwise.
        next_state : State
            Resulting state after the action.
        change_desc : str
            Human-readable description of what changed.

        Returns
        -------
        Transition
            The recorded transition object.
        """
        state_sig = state.state_signature
        next_sig = next_state.state_signature

        # Detect which objects changed
        prev_obj_ids = {o.obj_id for o in state.objects}
        curr_obj_ids = {o.obj_id for o in next_state.objects}
        changed = list(prev_obj_ids.symmetric_difference(curr_obj_ids))
        # Also detect position changes for shared objects
        prev_pos = {o.obj_id: o.position for o in state.objects}
        curr_pos = {o.obj_id: o.position for o in next_state.objects}
        for oid in prev_obj_ids & curr_obj_ids:
            if prev_pos.get(oid) != curr_pos.get(oid):
                changed.append(oid)

        t = Transition(
            state_hash=state_sig,
            action=action,
            action_coords=coords,
            next_state_hash=next_sig,
            objects_changed=changed,
            change_description=change_desc,
            timestamp=time.time(),
        )

        key = (state_sig, action)
        self._transitions[key].append(t)
        self._outcomes[key][next_sig] += 1
        self._all.append(t)

        # Mark as high-impact if state actually changed significantly
        if state_sig != next_sig and len(changed) > 0:
            self._high_impact_pairs.add(key)

        # Goal-state detection: a level completion or a WIN transition marks the
        # *next* state as a goal so the TransitionGraphPlanner can BFS toward it
        # on later attempts (and the fallback planner has a target to aim for).
        if next_state.levels_completed > state.levels_completed:
            self._goal_states.add(next_sig)
        if next_state.game_state == GameState.WIN:
            self._goal_states.add(next_sig)

        # ── Lethal transition detection ──
        # If the action led to GAME_OVER, record it as lethal so future
        # action selection avoids repeating the fatal move.
        if next_state.game_state == GameState.GAME_OVER:
            self.record_lethal(state_sig, int(action), coords)

        return t

    # ── Lethal transition API ──────────────────────────────────────────────

    def record_lethal(self, state_sig: str, action: int, coords: Optional[tuple] = None) -> None:
        """Record that (state, action, coords) led to GAME_OVER.

        A single observation only *increments* the death counter; the triple is
        promoted to confirmed-lethal (and therefore actively avoided) once it
        has caused ``LETHAL_CONFIRM_THRESHOLD`` deaths. This keeps death
        avoidance useful for true lethal mazes (su15) while letting games that
        use death as part of normal play (ls20) keep exploring.

        Called automatically by :meth:`record` when the next state is GAME_OVER,
        and can also be called explicitly (e.g. from Occam strategies that
        discover lethal transitions during their own search).
        """
        key = (state_sig, int(action), coords)
        self._lethal_counts[key] += 1
        count = self._lethal_counts[key]
        if count >= self._lethal_confirm_threshold:
            if key not in self._lethal_transitions:
                logger.debug(
                    "Confirmed lethal transition (%d deaths): state=%s action=%d coords=%s",
                    count, state_sig[:8], action, coords,
                )
            self._lethal_transitions.add(key)
            self._lethal_states.add(state_sig)
        else:
            logger.debug(
                "Death observed (%d/%d before lethal): state=%s action=%d coords=%s",
                count, self._lethal_confirm_threshold, state_sig[:8], action, coords,
            )

    def get_lethal_count(self, state_sig: str, action: int, coords: Optional[tuple] = None) -> int:
        """Number of GAME_OVER events observed for this exact triple."""
        return self._lethal_counts.get((state_sig, int(action), coords), 0)

    def is_lethal(self, state_sig: str, action: int, coords: Optional[tuple] = None) -> bool:
        """Check if this state-action-coords triple is *confirmed* lethal.

        Only triples that reached the confirmation threshold are reported, so
        a single (possibly recoverable / non-deterministic) death never blocks
        an action on its own.
        """
        return (state_sig, int(action), coords) in self._lethal_transitions

    def get_lethal_actions(self, state_sig: str) -> set:
        """Get all (action, coords) pairs known to be lethal from this state.

        Returns a set of ``(action_int, coords_or_None)`` tuples.
        """
        return {(a, c) for (s, a, c) in self._lethal_transitions if s == state_sig}

    def get_safe_actions(self, state_sig: str, all_actions: list) -> list:
        """Filter out known-lethal actions from available actions.

        For non-coordinate actions (coords=None), any action that has been
        lethal with *any* coords is still considered lethal at the action-id
        level (conservative). For coordinate actions, only the specific coords
        are blocked.

        Parameters
        ----------
        state_sig : str
            Current state signature.
        all_actions : list
            List of action IDs (int) to filter.

        Returns
        -------
        list of action IDs that are NOT known-lethal from this state.
        """
        lethal = self.get_lethal_actions(state_sig)
        # Collect action IDs that are lethal with coords=None (non-click actions)
        lethal_action_ids = {a for (a, c) in lethal if c is None}
        return [a for a in all_actions if int(a) not in lethal_action_ids]

    def get_lethal_transitions(self) -> set:
        """Return the full set of lethal (state_sig, action, coords) triples.

        Used to pass lethal knowledge to Occam strategies.
        """
        return set(self._lethal_transitions)

    def get_lethal_states(self) -> set:
        """Return all state signatures from which death was observed."""
        return set(self._lethal_states)

    def get_goal_states(self) -> set[str]:
        """Return all state signatures where level completion was observed.

        Includes states auto-detected in :meth:`record` (level-up or WIN) and
        states manually registered via :meth:`add_goal_state` (e.g. the final
        state of an Occam-solved level).
        """
        return set(self._goal_states)

    def add_goal_state(self, state_sig: str) -> None:
        """Manually mark *state_sig* as a goal (e.g. from an Occam solve).

        The transition-graph planner will BFS toward any registered goal, so
        recording an Occam-discovered win lets the EME pipeline reuse that
        knowledge on subsequent levels of the same game.
        """
        if state_sig:
            self._goal_states.add(state_sig)

    def get_transitions(self, state_sig: str, action: Action) -> list[str]:
        """Get all observed next-state signatures for a (state, action) pair.

        Returns outcomes in observation order (may contain duplicates for
        stochastic environments).
        """
        key = (state_sig, action)
        return [t.next_state_hash for t in self._transitions.get(key, [])]

    def get_outcome_distribution(self, state_sig: str, action: Action) -> Counter:
        """Get frequency distribution of outcomes for a (state, action) pair."""
        return self._outcomes.get((state_sig, action), Counter())

    def get_count(self, state_sig: str, action: Action) -> int:
        """How many times this (state, action) pair has been tried."""
        return len(self._transitions.get((state_sig, action), []))

    def get_coverage(
        self, known_states: set[str], available_actions: list[Action]
    ) -> float:
        """Fraction of (state, action) pairs tried at least once.

        Parameters
        ----------
        known_states : set of state signatures discovered so far.
        available_actions : list of valid actions.

        Returns
        -------
        float in [0, 1]. Returns 0.0 if no pairs exist.
        """
        if not known_states or not available_actions:
            return 0.0
        total_pairs = len(known_states) * len(available_actions)
        tried = sum(
            1
            for s in known_states
            for a in available_actions
            if self.get_count(s, a) > 0
        )
        return tried / total_pairs

    def get_deterministic_model(self) -> dict[tuple[str, Action], str]:
        """Return transitions where the same input always gives the same output.

        Only includes (state, action) pairs observed at least twice with a
        single consistent outcome. This filters out stochastic transitions
        and unverified one-shot observations.

        Returns
        -------
        dict mapping (state_sig, action) → next_state_sig
        """
        model: dict[tuple[str, Action], str] = {}
        for key, counter in self._outcomes.items():
            if len(counter) == 1 and sum(counter.values()) >= 2:
                model[key] = next(iter(counter))
        return model

    def get_state_graph(self) -> dict[str, list[tuple[Action, Optional[tuple], str]]]:
        """Build adjacency list: state → [(action, coords, next_state), ...].

        For stochastic transitions, includes ALL observed outcomes (may have
        duplicate edges weighted by frequency).  Coordinates are included for
        ACTION6 edges (``None`` for all other actions).

        Returns
        -------
        dict mapping state_sig → list of (Action, coords_or_None, next_state_sig)
        """
        graph: dict[str, list[tuple[Action, Optional[tuple], str]]] = defaultdict(list)
        seen: set[tuple[str, Action, Optional[tuple], str]] = set()
        for t in self._all:
            edge = (t.state_hash, t.action, t.action_coords, t.next_state_hash)
            if edge in seen:
                continue
            seen.add(edge)
            graph[t.state_hash].append((t.action, t.action_coords, t.next_state_hash))
        return dict(graph)

    def get_all_transitions(self) -> list[Transition]:
        """Return all recorded transitions in chronological order."""
        return list(self._all)

    def is_high_impact(self, state_sig: str, action: Action) -> bool:
        """Check if this (state, action) pair previously caused significant change."""
        return (state_sig, action) in self._high_impact_pairs

    def get_observation_summary(self, max_transitions: int = 100) -> str:
        """Compact text summary of observations for LLM prompt consumption.

        Groups transitions by source state and shows action → outcome with
        frequency counts. Truncated to *max_transitions* entries.

        Returns
        -------
        str : Multi-line human/LLM-readable summary.
        """
        lines: list[str] = []
        lines.append(f"TransitionDB: {len(self._all)} observations, "
                     f"{len(self._outcomes)} unique (state,action) pairs")
        lines.append(f"Deterministic pairs: {len(self.get_deterministic_model())}")
        lines.append(f"Stochastic pairs: {sum(1 for c in self._outcomes.values() if len(c) > 1)}")
        lines.append("---")

        shown = 0
        for (state_sig, action), counter in self._outcomes.items():
            if shown >= max_transitions:
                lines.append(f"... ({len(self._outcomes) - shown} more pairs)")
                break
            short_sig = state_sig[:8]
            outcomes_str = ", ".join(
                f"{ns[:8]}(x{cnt})" for ns, cnt in counter.most_common(3)
            )
            lines.append(f"  [{short_sig}] A{int(action)} → {outcomes_str}")
            shown += 1

        return "\n".join(lines)

    @property
    def num_observations(self) -> int:
        """Total number of recorded transitions."""
        return len(self._all)

    @property
    def num_pairs(self) -> int:
        """Number of unique (state, action) pairs observed."""
        return len(self._outcomes)


# ──────────────────────────────────────────────────────────────────────────
# InformationGainExplorer
# ──────────────────────────────────────────────────────────────────────────


class InformationGainExplorer:
    """Core exploration engine using information-theoretic action selection.

    The explorer drives the EXPLORE phase of the EME architecture. It
    systematically probes the game environment to build a complete transition
    database, maximizing information gain per action.

    Algorithm overview:
        1. **Systematic probing** (first ``2 * |available_actions|`` steps):
           Try every action from the initial state, then from each new state.
        2. **IG-maximizing selection**: Score each candidate action by:
           ``score = α·IG + β·novelty + γ·coverage_bonus``
        3. **Coordinate sampling** for ACTION6: Use object centroids and
           strategic positions rather than brute-force 4096 coordinates.
        4. **Early stopping**: Coverage threshold, stability window, or budget.

    Usage::

        explorer = InformationGainExplorer()
        while not done:
            action, coords = explorer.select_action(current_state)
            next_state = env.step(action, coords)
            explorer.observe_result(current_state, action, coords, next_state)
            stop, reason = explorer.should_stop(time_remaining, budget)
            if stop:
                break

    Parameters
    ----------
    config : dict, optional
        Override default configuration. Recognized keys:
        - alpha, beta, gamma: scoring weights
        - max_actions: per-level action cap
        - stability_window: actions without new info before stopping
        - coverage_threshold: fraction of pairs to explore
        - coord_samples: number of ACTION6 coordinates to consider
        - random_seed: for reproducibility
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        cfg = config or {}

        # Scoring weights
        self.alpha: float = cfg.get("alpha", EXPLORER_ALPHA)
        self.beta: float = cfg.get("beta", EXPLORER_BETA)
        self.gamma: float = cfg.get("gamma", EXPLORER_GAMMA)

        # Stopping criteria
        self.max_actions: int = cfg.get("max_actions", EXPLORER_MAX_ACTIONS)
        self.stability_window: int = cfg.get("stability_window", EXPLORER_STABILITY_WINDOW)
        self.coverage_threshold: float = cfg.get("coverage_threshold", EXPLORER_COVERAGE_THRESHOLD)

        # ACTION6 coordinate sampling
        self.coord_samples: int = cfg.get("coord_samples", 16)

        # Random generator
        seed = cfg.get("random_seed", None)
        self._rng = random.Random(seed)

        # ── State tracking ──
        self.transition_db = TransitionDB()
        self.state_history: list[State] = []
        self.unique_states: set[str] = set()
        self.actions_taken: int = 0
        self.new_info_streak: int = 0  # Actions since last new information
        self._start_time: float = time.time()

        # ── Systematic probing state ──
        self._probe_queue: list[tuple[str, Action]] = []  # (state_sig, action) to try
        self._probed_from: set[str] = set()  # state_sigs already probed
        self._available_actions: list[Action] = list(Action)  # Updated on first observe

        # ── Coordinate tracking for ACTION6 ──
        self._tried_coords: dict[str, set[tuple[int, int]]] = defaultdict(set)
        self._effective_coords: dict[str, list[tuple[int, int]]] = defaultdict(list)

        # ── Depth-2 probing state ──
        self._depth2_probe_needed: bool = False   # Set when all single actions are no-ops
        self._depth2_discoveries: list[tuple] = []  # (action_A, action_B, result_sig)

        # ── Dense click scan state ──
        self._dense_scan_effective: list[tuple[int, int]] = []  # Effective click positions
        self._dense_scan_done: bool = False

        # ── Statistics ──
        self._total_new_info: int = 0
        self._stochastic_discoveries: int = 0

        # ── Goal-seeking mode ──
        # After ``_goal_seeking_threshold`` actions without observing a level
        # completion, the explorer shifts from pure information-gain probing to
        # a depth-first / frontier-seeking strategy that biases toward NOVEL
        # states (deeper into the game) rather than just information-rich ones.
        # This dramatically improves the chance of stumbling onto a win during
        # exploration, which in turn seeds TransitionDB._goal_states so the
        # transition-graph planner has a real target to BFS toward.
        self._goal_seeking_mode: bool = False
        self._goal_seeking_threshold: int = int(
            cfg.get("goal_seeking_threshold", 30)
        )
        self._initial_state_sig: Optional[str] = None

        # ── Death avoidance state ──
        # Tracks (state_sig, action, coords) triples where we intentionally
        # tried a known-lethal action (allowed once for information gathering).
        self._lethal_attempted: set[tuple[str, int, Optional[tuple]]] = set()
        # Per-level exploration budget: while ``actions_taken`` is below this,
        # death avoidance is fully disabled so the agent can learn the
        # environment freely (Fix 4). Configurable via ``config``.
        self._lethal_exploration_budget: int = max(
            0, int(cfg.get("lethal_exploration_budget", LETHAL_EXPLORATION_BUDGET))
        )
        # Score multiplier applied to confirmed-lethal actions instead of a
        # hard exclusion (Fix 2): they stay selectable when nothing safe exists.
        self._lethal_penalty_factor: float = float(
            cfg.get("lethal_penalty_factor", LETHAL_PENALTY_FACTOR)
        )
        # Milder multiplier applied after a SINGLE (unconfirmed) death: steers
        # away from a just-fatal move (helps deterministic traps like cd82)
        # without ever hard-blocking it (keeps ls20's recoverable deaths usable).
        self._lethal_provisional_factor: float = float(
            cfg.get("lethal_provisional_factor", LETHAL_PROVISIONAL_FACTOR)
        )
        self._lethal_provisional_goalseek: float = float(
            cfg.get("lethal_provisional_goalseek", LETHAL_PROVISIONAL_GOALSEEK)
        )
        self._lethal_dead_end_penalty: float = float(
            cfg.get("lethal_dead_end_penalty", LETHAL_DEAD_END_PENALTY)
        )
        # Flat penalty for confirmed-lethal actions in goal-seeking scoring
        # (its scores can be negative, so a multiplier is not safe there).
        self._lethal_goalseek_penalty: float = float(
            cfg.get("lethal_goalseek_penalty", LETHAL_GOALSEEK_PENALTY)
        )

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def select_action(
        self, current_state: State
    ) -> tuple[Action, Optional[tuple[int, int]]]:
        """Select the next action to maximize information gain.

        This is the main entry point called every exploration step.
        Performance target: < 1 ms.

        Parameters
        ----------
        current_state : State
            The current perceived game state.

        Returns
        -------
        tuple[Action, Optional[tuple[int, int]]]
            The chosen action and coordinates (coordinates only for ACTION6).
        """
        # Update available actions from state
        available = current_state.available_actions
        if available:
            self._available_actions = list(available)

        state_sig = current_state.state_signature
        self.unique_states.add(state_sig)

        # Remember the first state we ever saw (used as the depth-first root
        # for goal-seeking mode).
        if self._initial_state_sig is None:
            self._initial_state_sig = state_sig

        # Phase 1: Systematic probing
        probe_budget = 2 * len(self._available_actions)
        if self.actions_taken < probe_budget:
            result = self._systematic_probe(current_state)
            if result is not None:
                return result

        # Phase 1.5: Detect all-no-ops → flag for depth-2 probing
        if self.actions_taken >= probe_budget and not self._depth2_probe_needed:
            all_noop = all(
                self.transition_db.get_count(state_sig, a) > 0
                and all(
                    ns == state_sig
                    for ns in self.transition_db.get_transitions(state_sig, a)
                )
                for a in self._available_actions
            )
            if all_noop:
                self._depth2_probe_needed = True

        # Phase 1.75: Goal-seeking activation. After the systematic probing
        # budget is spent and we still have not observed a single level
        # completion, switch from pure IG probing to a depth-first /
        # frontier-seeking strategy. This is what actually drives the explorer
        # toward WIN states instead of just collecting redundant transitions.
        if (
            not self._goal_seeking_mode
            and self.actions_taken > self._goal_seeking_threshold
            and not self.transition_db.get_goal_states()
        ):
            self._goal_seeking_mode = True

        if self._goal_seeking_mode:
            result = self._select_goal_seeking_action(current_state)
            if result is not None:
                return result

        # Phase 2: Information-gain-maximizing selection
        return self._ig_select(current_state)

    def observe_result(
        self,
        state: State,
        action: Action,
        coords: Optional[tuple[int, int]],
        next_state: State,
    ) -> bool:
        """Record the result of an action. Returns True if new information gained.

        New information is defined as:
        - A state never seen before, OR
        - A transition (state, action) → next_state never observed, OR
        - Contradiction of a previously deterministic model (stochastic discovery).

        Parameters
        ----------
        state : State
            State before the action.
        action : Action
            Action that was taken.
        coords : tuple or None
            Coordinates used (for ACTION6).
        next_state : State
            State after the action.

        Returns
        -------
        bool
            True if this observation provided new information.
        """
        self.actions_taken += 1
        self.state_history.append(next_state)

        state_sig = state.state_signature
        next_sig = next_state.state_signature

        # Check for new information BEFORE adding to unique_states / recording.
        # BUG FIX: previously self.unique_states.add(next_sig) ran BEFORE this
        # check, making ``next_sig not in self.unique_states`` always False and
        # breaking novelty detection entirely.
        is_new_state = next_sig not in self.unique_states or len(
            self.transition_db.get_transitions(state_sig, action)
        ) == 0
        prev_outcomes = self.transition_db.get_outcome_distribution(state_sig, action)
        is_new_transition = next_sig not in prev_outcomes
        # Stochastic discovery: we thought it was deterministic but got different result
        is_stochastic = (
            len(prev_outcomes) == 1
            and sum(prev_outcomes.values()) >= 2
            and next_sig not in prev_outcomes
        )

        new_info = is_new_state or is_new_transition or is_stochastic

        # NOW safe to register the state as seen.
        self.unique_states.add(next_sig)

        # Detect changes for the description
        change_desc = self._describe_change(state, next_state)

        # Record in transition DB
        self.transition_db.record(state, action, coords, next_state, change_desc)

        # Track coordinates for ACTION6
        if coords is not None:
            self._tried_coords[state_sig].add(coords)
            if state_sig != next_sig:
                self._effective_coords[state_sig].append(coords)

        # Update streak
        if new_info:
            self.new_info_streak = 0
            self._total_new_info += 1
            if is_stochastic:
                self._stochastic_discoveries += 1
        else:
            self.new_info_streak += 1

        # Update probe queue: if we discovered a new state, queue it for probing
        if is_new_state and next_sig not in self._probed_from:
            for a in self._available_actions:
                self._probe_queue.append((next_sig, a))

        return new_info

    def should_stop(
        self, time_remaining: float, explore_budget: float
    ) -> tuple[bool, str]:
        """Check whether exploration should terminate.

        Stop conditions (checked in priority order):
        1. Time budget exhausted (primary stopping condition).
        2. Max actions per level reached — but ONLY if we've also consumed a
           reasonable fraction of the time budget. This prevents premature
           termination when the action cap is hit quickly (fast games) while
           plenty of wall-clock time remains for deeper exploration.
        3. Coverage threshold met.
        4. Model stability (no new info in stability_window actions).

        Parameters
        ----------
        time_remaining : float
            Seconds remaining in the overall game budget.
        explore_budget : float
            Seconds allocated to the explore phase for this level.

        Returns
        -------
        tuple[bool, str]
            (should_stop, human-readable reason)
        """
        elapsed = time.time() - self._start_time

        # 1. Time exhausted — always the hard stop.
        if time_remaining <= 0:
            return True, "time_remaining_exhausted"
        if explore_budget > 0 and elapsed >= explore_budget:
            return True, f"explore_budget_exhausted ({elapsed:.1f}s >= {explore_budget:.1f}s)"

        # 2. Max actions — soft cap: only enforce when we've used at least
        #    30% of the explore budget OR the budget is tiny (<2s). This lets
        #    fast games (where 1000 actions take <1s) keep exploring when
        #    wall-clock time remains, while still capping runaway loops.
        if self.actions_taken >= self.max_actions:
            time_fraction_used = (elapsed / explore_budget) if explore_budget > 0 else 1.0
            if time_fraction_used >= 0.3 or explore_budget < 2.0:
                return True, f"max_actions_reached ({self.actions_taken})"
            # Otherwise: still have time, raise the effective cap dynamically
            # so the explorer can keep going until the budget expires.

        # 3. Coverage threshold. Guard: coverage is measured over the states
        #    we have *seen*, so a tiny discovered space (e.g. 2 states because
        #    most actions are no-ops) can report 100% coverage while the real
        #    state space is undiscovered. Only trust coverage when we have at
        #    least as many unique states as available actions, or when a goal
        #    has already been observed (we know how to win — safe to stop).
        coverage = self.transition_db.get_coverage(
            self.unique_states, self._available_actions
        )
        if coverage >= self.coverage_threshold and self.actions_taken >= 10:
            space_seems_complete = (
                len(self.unique_states) >= max(4, len(self._available_actions))
                or bool(self.transition_db.get_goal_states())
            )
            if space_seems_complete:
                return True, f"coverage_threshold_met ({coverage:.2%} >= {self.coverage_threshold:.0%})"
            # Otherwise: coverage is over a suspiciously small state space —
            # keep exploring (goal-seeking mode will drive frontier growth).

        # 4. Stability (only after minimum exploration)
        min_actions_before_stability = len(self._available_actions) * 2
        if (
            self.new_info_streak >= self.stability_window
            and self.actions_taken >= min_actions_before_stability
        ):
            return True, f"model_stable (no new info in {self.new_info_streak} actions)"

        return False, ""

    def get_exploration_stats(self) -> dict:
        """Return exploration statistics for logging and scheduler decisions.

        Returns
        -------
        dict with keys:
            actions_taken, unique_states, coverage, new_info_count,
            stochastic_discoveries, new_info_streak, elapsed_seconds,
            deterministic_pairs, total_observations
        """
        coverage = self.transition_db.get_coverage(
            self.unique_states, self._available_actions
        )
        det_model = self.transition_db.get_deterministic_model()
        return {
            "actions_taken": self.actions_taken,
            "unique_states": len(self.unique_states),
            "coverage": round(coverage, 4),
            "new_info_count": self._total_new_info,
            "stochastic_discoveries": self._stochastic_discoveries,
            "new_info_streak": self.new_info_streak,
            "elapsed_seconds": round(time.time() - self._start_time, 2),
            "deterministic_pairs": len(det_model),
            "total_observations": self.transition_db.num_observations,
        }

    def select_coordinate_action(self, state: State) -> tuple[int, int]:
        """Select an interesting coordinate for ACTION6.

        Strategy (priority order):
        1. Object centroids from detected objects — most likely to trigger effects.
        2. Positions adjacent to objects — may reveal interaction zones.
        3. Previously effective coordinates — re-verify in current state context.
        4. Grid-center and strategic positions — coverage baseline.
        5. Random unexplored positions — fill gaps.

        Parameters
        ----------
        state : State
            Current state with detected objects.

        Returns
        -------
        tuple[int, int]
            (x, y) coordinate in [0, GRID_SIZE-1].
        """
        state_sig = state.state_signature
        candidates: list[tuple[int, int]] = []

        # 0. Dense-scan effective positions (highest priority if available)
        if self._dense_scan_effective:
            candidates.extend(self._dense_scan_effective)

        # 1. Object centroids (highest priority)
        for obj in state.objects:
            pos = obj.position  # (row, col) → treat as (y, x) for coords
            candidates.append((pos[1], pos[0]))  # Convert to (x, y)

        # 2. Adjacent-to-object positions
        for obj in state.objects[:10]:  # Limit to first 10 objects for speed
            r, c = obj.position
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    candidates.append((nc, nr))

        # 3. Previously effective coordinates in this state
        effective = self._effective_coords.get(state_sig, [])
        if effective:
            candidates.extend(effective[-5:])  # Last 5 effective coords

        # 4. Strategic positions: center, corners, edge midpoints
        center = GRID_SIZE // 2
        strategic = [
            (center, center),
            (0, 0), (0, GRID_SIZE - 1),
            (GRID_SIZE - 1, 0), (GRID_SIZE - 1, GRID_SIZE - 1),
            (center, 0), (center, GRID_SIZE - 1),
            (0, center), (GRID_SIZE - 1, center),
        ]
        candidates.extend(strategic)

        # 5. Random positions for coverage
        for _ in range(self.coord_samples):
            candidates.append(
                (self._rng.randint(0, GRID_SIZE - 1),
                 self._rng.randint(0, GRID_SIZE - 1))
            )

        # Filter out already-tried coordinates (unless we have nothing else)
        tried = self._tried_coords.get(state_sig, set())
        untried = [c for c in candidates if c not in tried]

        if untried:
            # Pick the first untried candidate (priority order preserved)
            return untried[0]

        # All candidates tried — pick randomly from full set
        return candidates[self._rng.randint(0, len(candidates) - 1)]

    # ──────────────────────────────────────────────────────────────────────
    # Depth-2 probing & dense click scan
    # ──────────────────────────────────────────────────────────────────────

    @property
    def depth2_probe_needed(self) -> bool:
        """True when all single actions from the current state are no-ops.

        The caller should invoke :meth:`try_depth2_probing` with a step
        function when this flag is set.
        """
        return self._depth2_probe_needed

    def try_depth2_probing(
        self,
        step_fn,
        current_state: State,
    ) -> list[tuple]:
        """When no single action has an effect, probe action PAIRS.

        For each pair (A, B) where A != B:
        1. Execute A (record result even if no change)
        2. Execute B (check if B now has an effect)
        3. If B produces a change after A: record this as a precondition
           discovery.

        Parameters
        ----------
        step_fn :
            Callable ``(action: Action, coords: tuple|None) -> State``
            that executes one action and returns the resulting state.
        current_state : State
            State from which to probe.

        Returns
        -------
        list[tuple]
            List of ``(action_A, action_B, result_state)`` tuples where the
            pair had an effect (i.e. B changed the state after A was applied).

        Notes
        -----
        Budget: tries at most ``len(available_actions)^2`` pairs
        (typically 7^2 = 49 max).  Each pair costs 2 env steps, so the
        worst case is ~98 actions.
        """
        available = self._available_actions
        discoveries: list[tuple] = []

        for action_a in available:
            # Step 1: execute A
            coords_a = self.select_coordinate_action(current_state) if int(action_a) == COORDINATE_ACTION else None
            state_after_a = step_fn(action_a, coords_a)
            self.observe_result(current_state, action_a, coords_a, state_after_a)

            for action_b in available:
                if action_b == action_a:
                    continue
                # Step 2: execute B from state_after_a
                coords_b = self.select_coordinate_action(state_after_a) if int(action_b) == COORDINATE_ACTION else None
                state_after_b = step_fn(action_b, coords_b)
                self.observe_result(state_after_a, action_b, coords_b, state_after_b)

                # Step 3: check if B had an effect after A
                if state_after_b.state_signature != state_after_a.state_signature:
                    discoveries.append((action_a, action_b, state_after_b))
                    self._depth2_discoveries.append(
                        (int(action_a), int(action_b), state_after_b.state_signature)
                    )

            # Return to base state for the next A (caller responsibility
            # is to reset; we just continue from wherever we are).

        self._depth2_probe_needed = False  # Clear the flag after probing
        return discoveries

    def dense_click_scan(
        self,
        step_fn,
        current_state: State,
        grid_size: int = 64,
        step: int = 4,
    ) -> list[tuple[int, int]]:
        """Scan a coarse grid of click positions to find which ones produce
        state changes.

        Strategy (from Occam):
        1. Try clicking every ``step`` pixels (default 4 → 16x16 = 256 positions)
        2. After each click, check if state changed
        3. Keep only positions that produce UNIQUE state changes
        4. Return list of "effective" click positions

        This converts the infinite (64x64 = 4096) coordinate space into a
        small discrete set of meaningful click targets.

        Parameters
        ----------
        step_fn :
            Callable ``(action: Action, coords: tuple|None) -> State``.
        current_state : State
            State from which to scan.
        grid_size : int
            Grid dimension (default 64).
        step : int
            Scan stride (default 4 → 256 probes).

        Returns
        -------
        list[tuple[int, int]]
            Effective ``(x, y)`` click positions.

        Notes
        -----
        Budget: ~256 actions.  Use only when ACTION6 is in
        ``available_actions``, other actions show no progress, and we are
        in the systematic probing phase.
        """
        effective: list[tuple[int, int]] = []
        seen_sigs: set[str] = {current_state.state_signature}
        state = current_state

        for y in range(0, grid_size, step):
            for x in range(0, grid_size, step):
                coords = (x, y)
                next_state = step_fn(Action.ACTION6, coords)
                self.observe_result(state, Action.ACTION6, coords, next_state)

                sig = next_state.state_signature
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    effective.append(coords)

                state = next_state

        self._dense_scan_effective = effective
        self._dense_scan_done = True
        return effective

    def reset_for_new_level(self) -> None:
        """Reset explorer state for a new level.

        Preserves the transition DB (cross-level knowledge may be useful for
        the Modeler) but resets action counters, history, and probing state.
        """
        self.state_history.clear()
        self.unique_states.clear()
        self.actions_taken = 0
        self.new_info_streak = 0
        self._start_time = time.time()
        self._probe_queue.clear()
        self._probed_from.clear()
        self._tried_coords.clear()
        self._effective_coords.clear()
        self._depth2_probe_needed = False
        self._depth2_discoveries.clear()
        self._dense_scan_effective.clear()
        self._dense_scan_done = False
        self._total_new_info = 0
        self._stochastic_discoveries = 0
        # Goal-seeking mode resets per level: a fresh level may have a
        # different win condition, so re-arm the threshold-based activation.
        self._goal_seeking_mode = False
        self._initial_state_sig = None
        # Death avoidance: clear per-level attempt tracker (the TransitionDB's
        # lethal data persists for cross-level knowledge).
        self._lethal_attempted.clear()
        # Note: transition_db is preserved for cross-level analysis

    def get_transition_db(self) -> TransitionDB:
        """Return the transition database for Modeler consumption.

        The Modeler uses this to:
        - Extract deterministic rules
        - Identify stochastic transitions
        - Build the state graph for planning
        """
        return self.transition_db

    # ──────────────────────────────────────────────────────────────────────
    # Scoring functions
    # ──────────────────────────────────────────────────────────────────────

    def expected_information_gain(self, state: State, action: Action) -> float:
        """Estimate how much we'll learn by taking this action.

        Information gain is high when:
        - The (state, action) pair has never been tried → IG = 1.0
        - The transition model is uncertain (multiple outcomes observed)
        - Similar states showed diverse outcomes for this action

        Formula:
        - Untried: IG = 1.0 (maximum uncertainty)
        - Tried N times, 1 outcome: IG = 1/(1+N) (diminishing returns)
        - Tried N times, K distinct outcomes: IG = H(outcomes)/log2(N+1)
          where H is Shannon entropy of the outcome distribution.

        Bonus: +0.2 if this pair previously caused high-impact changes.

        Parameters
        ----------
        state : State
            Current state.
        action : Action
            Candidate action.

        Returns
        -------
        float in [0, ~1.2] — normalized information gain estimate.
        """
        state_sig = state.state_signature
        count = self.transition_db.get_count(state_sig, action)

        if count == 0:
            ig = 1.0
        else:
            dist = self.transition_db.get_outcome_distribution(state_sig, action)
            k = len(dist)
            if k <= 1:
                # Deterministic so far — diminishing returns with more observations
                ig = 1.0 / (1.0 + count)
            else:
                # Stochastic — compute normalized Shannon entropy
                total = sum(dist.values())
                entropy = 0.0
                for freq in dist.values():
                    p = freq / total
                    if p > 0:
                        entropy -= p * math.log2(p)
                # Normalize by max possible entropy for k outcomes
                max_entropy = math.log2(k) if k > 1 else 1.0
                ig = min(1.0, entropy / max_entropy) if max_entropy > 0 else 0.5
                # Boost for stochastic pairs (more observations = more to learn)
                ig = min(1.0, ig + 0.1 * math.log2(1 + count))

        # High-impact bonus
        if self.transition_db.is_high_impact(state_sig, action):
            ig += 0.2

        return ig

    def state_novelty(self, state: State, action: Action) -> float:
        """Estimate how novel the expected next state would be.

        If we can predict the next state (deterministic model), check if that
        state is already well-explored. If we can't predict, maximum novelty
        (unknown = novel).

        Parameters
        ----------
        state : State
            Current state.
        action : Action
            Candidate action.

        Returns
        -------
        float in [0, 1] — novelty estimate.
        """
        state_sig = state.state_signature
        det_model = self.transition_db.get_deterministic_model()
        key = (state_sig, action)

        if key in det_model:
            predicted_next = det_model[key]
            # If predicted next state is already well-explored, low novelty
            next_outgoing = sum(
                self.transition_db.get_count(predicted_next, a)
                for a in self._available_actions
            )
            # Novelty decreases as the target state gets more explored
            return 1.0 / (1.0 + next_outgoing)
        else:
            # Can't predict → unknown → maximum novelty
            # Slight bonus if we've never seen ANY transition from this state
            any_count = sum(
                self.transition_db.get_count(state_sig, a)
                for a in self._available_actions
            )
            if any_count == 0:
                return 1.0
            return 0.8  # High but not maximum (we know something about this state)

    def coverage_bonus(self, state: State, action: Action) -> float:
        """Encourage trying unexplored (state, action) pairs.

        Simple formula: ``1 / (1 + count(state_sig, action))``

        This gives 1.0 for untried pairs and decreases hyperbolically.

        Parameters
        ----------
        state : State
            Current state.
        action : Action
            Candidate action.

        Returns
        -------
        float in (0, 1].
        """
        count = self.transition_db.get_count(state.state_signature, action)
        return 1.0 / (1.0 + count)

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Action selection strategies
    # ──────────────────────────────────────────────────────────────────────

    def _systematic_probe(
        self, state: State
    ) -> Optional[tuple[Action, Optional[tuple[int, int]]]]:
        """Systematic probing phase: try each action from each new state.

        Skips actions known to be lethal (unless never attempted, for info
        gathering). Returns None if probing is complete for this state.
        """
        state_sig = state.state_signature

        # If this state hasn't been probed yet, queue all actions
        if state_sig not in self._probed_from:
            self._probed_from.add(state_sig)
            for a in self._available_actions:
                self._probe_queue.append((state_sig, a))

        # Process probe queue: find entries matching current state
        while self._probe_queue:
            queued_sig, queued_action = self._probe_queue[0]
            if queued_sig == state_sig:
                self._probe_queue.pop(0)
                # ── Death avoidance: skip confirmed-lethal actions during probing,
                #    but only once the free-exploration budget is spent (Fix 4).
                if (
                    self._death_avoidance_active()
                    and self.transition_db.is_lethal(state_sig, int(queued_action), None)
                ):
                    attempt_key = (state_sig, int(queued_action), None)
                    if attempt_key in self._lethal_attempted:
                        logger.debug("Probe skipping lethal action %d from state %s",
                                     int(queued_action), state_sig[:8])
                        continue
                    # Allow one attempt for information gathering
                    self._lethal_attempted.add(attempt_key)
                # Check if already tried (might have been tried via IG selection)
                if self.transition_db.get_count(state_sig, queued_action) == 0:
                    coords = None
                    if int(queued_action) == COORDINATE_ACTION:
                        coords = self.select_coordinate_action(state)
                    return (queued_action, coords)
            else:
                # Queue entry is for a different state — skip it
                # (we'll probe that state when we're actually in it)
                self._probe_queue.pop(0)

        return None  # Probing complete for this state

    def _ig_select(
        self, state: State
    ) -> tuple[Action, Optional[tuple[int, int]]]:
        """Information-gain-maximizing action selection.

        Scores each available action:
            score = α·IG(state, action) + β·novelty(state, action) + γ·coverage(state, action)

        For ACTION6, also considers coordinate diversity.
        Confirmed-lethal actions are softly penalised (Fix 2) rather than hard
        excluded, so they remain selectable when no safe alternative scores
        higher.
        """
        state_sig = state.state_signature

        # ── Death avoidance: soft-filter lethal actions ──
        candidate_actions = self._filter_lethal_actions(state_sig, self._available_actions)
        if not candidate_actions:
            # No actions available at all — force RESET to recover.
            logger.debug("No candidate actions from state %s, forcing RESET", state_sig[:8])
            return (Action.RESET, None)

        best_score = -math.inf
        best_action = candidate_actions[0]
        best_coords: Optional[tuple[int, int]] = None

        for action in candidate_actions:
            ig = self.expected_information_gain(state, action)
            nov = self.state_novelty(state, action)
            cov = self.coverage_bonus(state, action)

            score = self.alpha * ig + self.beta * nov + self.gamma * cov

            # Soft death avoidance (Fix 2): heavily discount confirmed-lethal
            # actions but keep them in the running when nothing safe remains.
            score *= self._lethal_score_multiplier(state_sig, action)

            # Dead-end penalty: if the predicted next state is a dead-end,
            # penalise this action to steer exploration elsewhere.
            if self.is_dead_end_for_action(state_sig, action):
                score -= self._lethal_dead_end_penalty

            # Small random tiebreaker to avoid deterministic loops
            score += self._rng.uniform(0, 0.01)

            if score > best_score:
                best_score = score
                best_action = action
                # Generate coordinates for ACTION6
                if int(action) == COORDINATE_ACTION:
                    best_coords = self.select_coordinate_action(state)
                else:
                    best_coords = None

        return (best_action, best_coords)

    def _select_goal_seeking_action(
        self, state: State
    ) -> Optional[tuple[Action, Optional[tuple[int, int]]]]:
        """Depth-first / frontier-seeking action selection.

        Activated after ``_goal_seeking_threshold`` actions without observing a
        level completion. Unlike IG selection (which favours *informative*
        transitions, often re-probing the same well-known states), goal-seeking
        biases toward NOVEL states deeper in the game:

        1. **Unvisited next-state** (never seen before) → strongest bonus.
           This is the depth-first bias: keep pushing into unknown territory.
        2. **Frontier next-state** (visited, but has at least one unexplored
           outgoing edge) → medium bonus. Navigating toward a frontier extends
           the explored graph rather than circling inside it.
        3. **Distance from the initial state** (BFS hops over the observed
           graph) → tiebreaker. Farther states are more likely to be close to
           a level-completion trigger.
        4. **Avoid no-ops** — actions whose only observed outcome is the same
           state are penalised hard.

        Returns ``None`` when no useful preference can be computed (caller
        falls through to IG selection).
        """
        if not self._available_actions:
            return None

        state_sig = state.state_signature

        # ── Death avoidance: soft-filter lethal actions ──
        candidate_actions = self._filter_lethal_actions(state_sig, self._available_actions)
        if not candidate_actions:
            # No actions available at all — signal dead-end so caller falls
            # through to IG selection.
            return None

        graph = self.transition_db.get_state_graph()
        det_model = self.transition_db.get_deterministic_model()

        # Pre-compute BFS distance from the initial state over the observed
        # graph. Cheap: the graph is small (≤ a few hundred nodes).
        dist_from_init: dict[str, int] = {}
        if self._initial_state_sig and graph:
            from collections import deque as _dq
            q: _dq = _dq([self._initial_state_sig])
            dist_from_init[self._initial_state_sig] = 0
            while q:
                node = q.popleft()
                d = dist_from_init[node]
                for _a, _c, nxt in graph.get(node, []):
                    if nxt not in dist_from_init:
                        dist_from_init[nxt] = d + 1
                        q.append(nxt)

        def is_frontier(sig: str) -> bool:
            """True if *sig* has at least one outgoing edge to an unvisited state."""
            for _a, _c, nxt in graph.get(sig, []):
                if nxt not in self.unique_states:
                    return True
            # A state with NO recorded outgoing edges at all is also a frontier
            # candidate: every action from it is novel.
            return sig not in graph

        best_score = -1e9
        best_action: Optional[Action] = None
        best_coords: Optional[tuple[int, int]] = None

        for action in candidate_actions:
            # Predict the next state(s) for this action.
            outcomes = self.transition_db.get_outcome_distribution(state_sig, action)
            key = (state_sig, action)
            predicted: Optional[str] = det_model.get(key)
            if predicted is None and outcomes:
                predicted = outcomes.most_common(1)[0][0]

            score = 0.0

            if predicted is None:
                # Never tried from this state → maximum novelty (depth-first).
                score += 3.0
            elif predicted not in self.unique_states:
                # Leads to a brand-new state → strong depth-first bonus.
                score += 2.5
            elif predicted == state_sig:
                # Pure no-op → heavily penalised.
                score -= 2.0
            elif is_frontier(predicted):
                # Leads to a frontier state → medium bonus.
                score += 1.0
            else:
                # Leads to a fully-explored interior state → mild penalty.
                score -= 0.5

            # Distance tiebreaker: prefer states farther from the initial one.
            if predicted is not None and predicted in dist_from_init:
                score += 0.1 * dist_from_init[predicted]

            # Stochastic actions (multiple outcomes) get a small bonus: they
            # often hide progress triggers behind a probability.
            if len(outcomes) > 1:
                score += 0.2

            # Soft death avoidance (Fix 2): strongly discourage confirmed-lethal
            # actions with a flat penalty (scores here can be negative, so a
            # multiplier would be unsafe), and mildly discourage actions that
            # killed once. They remain selectable when no safe alternative exists.
            score -= self._lethal_goalseek_penalty_for(state_sig, action)

            # Tiny random tiebreaker to avoid deterministic loops.
            score += self._rng.uniform(0, 0.01)

            if score > best_score:
                best_score = score
                best_action = action
                if int(action) == COORDINATE_ACTION:
                    best_coords = self.select_coordinate_action(state)
                else:
                    best_coords = None

        if best_action is None:
            return None
        return (best_action, best_coords)

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Death avoidance helpers
    # ──────────────────────────────────────────────────────────────────────

    def _death_avoidance_active(self) -> bool:
        """Whether death avoidance should currently influence action choice.

        Disabled during the first ``_lethal_exploration_budget`` actions of a
        level so the agent can probe the environment freely and learn which
        GAME_OVER events are genuinely blocking (Fix 4). ``actions_taken`` is
        reset per level, so every new level gets its own free-exploration window.
        """
        return self.actions_taken >= self._lethal_exploration_budget

    def _lethal_score_multiplier(self, state_sig: str, action) -> float:
        """Score multiplier for *action* in *state_sig* under soft avoidance.

        Gradient (Fix 2), gated by the free-exploration budget (Fix 4):
        - No death observed, or avoidance not yet active → ``1.0`` (no penalty).
        - A single, *unconfirmed* death → ``_lethal_provisional_factor`` (mild):
          steer away from a just-fatal move so deterministic traps are not
          re-triggered, but keep the action selectable.
        - Confirmed lethal (>= threshold deaths) → ``_lethal_penalty_factor``
          (strong). These are normally already excluded by the candidate filter
          unless no safe alternative exists.
        """
        if not self._death_avoidance_active():
            return 1.0
        a_int = int(action)
        if self.transition_db.is_lethal(state_sig, a_int, None):
            return self._lethal_penalty_factor
        if self.transition_db.get_lethal_count(state_sig, a_int, None) > 0:
            return self._lethal_provisional_factor
        # Coordinate actions: lethal for the specific sampled coords is handled
        # by the candidate filter; treat the action id as safe here.
        return 1.0

    def _lethal_goalseek_penalty_for(self, state_sig: str, action) -> float:
        """Flat goal-seeking penalty for *action* (scores there can be negative,
        so a multiplier is unsafe). Mirrors :meth:`_lethal_score_multiplier`.
        """
        if not self._death_avoidance_active():
            return 0.0
        a_int = int(action)
        if self.transition_db.is_lethal(state_sig, a_int, None):
            return self._lethal_goalseek_penalty
        if self.transition_db.get_lethal_count(state_sig, a_int, None) > 0:
            return self._lethal_provisional_goalseek
        return 0.0

    def _filter_lethal_actions(
        self, state_sig: str, available_actions: list
    ) -> list:
        """Soft death-avoidance filter over the available actions.

        Behaviour (tuned, not removed):
        - **Exploration budget** (Fix 4): during the first N actions of a level
          every action is returned untouched so the agent can learn freely.
        - **Soft avoidance** (Fix 2): once avoidance is active, confirmed-lethal
          actions are dropped *only when* a safe alternative exists. If every
          action is confirmed-lethal the full set is returned (heavily penalised
          downstream) rather than empty — we never hard-lock into a forced
          RESET, which is what blocked ls20's only path forward.

        Parameters
        ----------
        state_sig : str
            Current state signature.
        available_actions : list
            List of Action enums or ints.

        Returns
        -------
        list of candidate actions (never empty when ``available_actions`` is
        non-empty).
        """
        if not available_actions:
            return []

        # Fix 4: free exploration window — no avoidance at all.
        if not self._death_avoidance_active():
            return list(available_actions)

        safe: list = []
        lethal: list = []
        for action in available_actions:
            if self.transition_db.is_lethal(state_sig, int(action), None):
                lethal.append(action)
            else:
                safe.append(action)

        # Prefer safe actions; only fall back to lethal ones when there is no
        # safe alternative (soft avoidance — Fix 2).
        if safe:
            return safe
        if lethal:
            logger.debug(
                "All %d actions confirmed-lethal from state %s — allowing them "
                "under soft avoidance (no safe alternative)",
                len(lethal), state_sig[:8],
            )
        return list(available_actions)

    def is_dead_end(self, state_sig: str) -> bool:
        """A state is a dead-end if all non-lethal actions lead to already-visited states.

        Returns True when there is nothing new to discover from this state:
        either all actions are confirmed-lethal, or all safe actions only reach
        states that have already been fully explored.

        Fix 3: only *confirmed* lethal transitions (those that reached
        ``LETHAL_CONFIRM_THRESHOLD`` deaths) count as blocking here. Because
        ``get_safe_actions`` reads ``_lethal_transitions`` — which now contains
        confirmed-lethal triples only — a state whose actions died once but
        might not die again is NOT prematurely flagged as a dead-end.
        """
        all_action_ids = [int(a) for a in self._available_actions]
        safe_ids = self.transition_db.get_safe_actions(state_sig, all_action_ids)
        if not safe_ids:
            return True
        all_known_states = self.unique_states
        for a_id in safe_ids:
            action = Action(a_id) if a_id in [int(x) for x in Action] else a_id
            nexts = self.transition_db.get_transitions(state_sig, action)
            # If any outcome is a state we haven't seen, it's not a dead-end
            if not nexts:
                return False  # Never tried — could lead somewhere new
            if any(n not in all_known_states for n in nexts):
                return False  # Leads to unexplored state
        return True

    def is_dead_end_for_action(self, state_sig: str, action) -> bool:
        """Check if taking *action* from *state_sig* leads to a known dead-end state.

        Used as a penalty signal in action scoring to steer exploration away
        from exhausted regions of the state graph.
        """
        det_model = self.transition_db.get_deterministic_model()
        key = (state_sig, action)
        predicted = det_model.get(key)
        if predicted is None or predicted == state_sig:
            return False  # Unknown or no-op: not a dead-end signal
        if predicted not in self.unique_states:
            return False  # Novel state: definitely not dead-end
        # Check if the predicted state itself is a dead-end
        try:
            return self.is_dead_end(predicted)
        except Exception:
            return False

    # ──────────────────────────────────────────────────────────────────────
    # Internal: Helpers
    # ──────────────────────────────────────────────────────────────────────

    def _describe_change(self, prev_state: State, next_state: State) -> str:
        """Generate a compact change description between two states.

        Avoids importing Perceiver to keep the module self-contained.
        Uses object-level comparison for a quick summary.
        """
        if prev_state.state_signature == next_state.state_signature:
            return "no_change"

        parts: list[str] = []
        prev_objs = {o.obj_id: o for o in prev_state.objects}
        next_objs = {o.obj_id: o for o in next_state.objects}

        # Disappeared objects
        for oid in prev_objs:
            if oid not in next_objs:
                parts.append(f"{oid}@{prev_objs[oid].position} gone")

        # Appeared objects
        for oid in next_objs:
            if oid not in prev_objs:
                parts.append(f"{oid}@{next_objs[oid].position} new")

        # Moved objects
        for oid in prev_objs:
            if oid in next_objs:
                if prev_objs[oid].position != next_objs[oid].position:
                    parts.append(
                        f"{oid} {prev_objs[oid].position}→{next_objs[oid].position}"
                    )

        # Level/game state changes
        if prev_state.levels_completed != next_state.levels_completed:
            parts.append(f"level {prev_state.levels_completed}→{next_state.levels_completed}")
        if prev_state.game_state != next_state.game_state:
            parts.append(f"game {prev_state.game_state.name}→{next_state.game_state.name}")

        if not parts:
            return "state_changed (subtle)"
        return "; ".join(parts[:5])  # Limit description length

    def _get_unexplored_states(self) -> list[str]:
        """Return state signatures that haven't been fully probed.

        A state is 'fully probed' if all available actions have been tried
        from it at least once.
        """
        unexplored: list[str] = []
        for sig in self.unique_states:
            all_tried = all(
                self.transition_db.get_count(sig, a) > 0
                for a in self._available_actions
            )
            if not all_tried:
                unexplored.append(sig)
        return unexplored

    def get_exploration_report(self) -> str:
        """Generate a human-readable exploration report.

        Useful for debugging and for feeding context to the Modeler phase.
        """
        stats = self.get_exploration_stats()
        lines = [
            "═══ EXPLORATION REPORT ═══",
            f"Actions taken: {stats['actions_taken']}",
            f"Unique states: {stats['unique_states']}",
            f"Coverage: {stats['coverage']:.1%}",
            f"New info events: {stats['new_info_count']}",
            f"Stochastic discoveries: {stats['stochastic_discoveries']}",
            f"Deterministic pairs: {stats['deterministic_pairs']}",
            f"Current stall streak: {stats['new_info_streak']}",
            f"Elapsed: {stats['elapsed_seconds']:.1f}s",
            "",
            "─── Transition DB Summary ───",
            self.transition_db.get_observation_summary(max_transitions=30),
        ]
        return "\n".join(lines)

    def get_state_graph_for_planner(self) -> dict[str, list[tuple[Action, Optional[tuple], str]]]:
        """Convenience method: return the state graph for Planner consumption.

        The Planner uses this for BFS/DFS pathfinding from current state to
        goal state.  Each edge is ``(action, coords_or_None, next_state_sig)``.
        """
        return self.transition_db.get_state_graph()

    def get_deterministic_transitions(self) -> dict[tuple[str, Action], str]:
        """Convenience method: return verified deterministic transitions.

        Only includes (state, action) pairs observed ≥2 times with consistent
        outcome. These form the reliable backbone of the world model.
        """
        return self.transition_db.get_deterministic_model()

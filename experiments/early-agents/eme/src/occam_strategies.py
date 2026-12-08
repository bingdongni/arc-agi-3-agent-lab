"""Occam-inspired deterministic strategies for EME.

These algorithms solve games WITHOUT any LLM or world model. They serve as
the "fast path" — tried BEFORE the expensive LLM modeling phase of the EME
pipeline.

Ported from the Occam solver (17/25 games, ~57% RHAE, $0 cost) and adapted to
EME's ``State`` / ``step_fn`` / ``reset_fn`` / ``perceive_fn`` interfaces.

Key techniques
--------------
1. :class:`ActionPruner`      — eliminate no-op and duplicate actions.
2. :class:`ReplayBFS`         — reset-and-replay tree search (no model needed).
3. :class:`NavigationDetector`— identify movement actions / directions / targets.
4. :class:`NavigationAStar`   — A* with Manhattan heuristic for navigation games.
5. :class:`ComboSearch`       — iterative-deepening exhaustive action sequences.
6. :class:`CrossLevelCache`   — reuse winning sequences across levels.
7. :class:`OccamSolver`       — orchestrate the escalation, cheapest first.

Everything here is pure standard-library Python (no numpy). Each strategy
respects a wall-clock time budget and an action budget so it can never eat the
whole run. Actions inside a sequence are either plain ``int`` action ids or
``(action_id, x, y)`` tuples for coordinate actions (ARC-AGI-3 ``ACTION6``).

Competition note: ``reset_fn`` is assumed to reset the CURRENT LEVEL only (not
the whole game), which matches the ARC-AGI-3 online gateway semantics. Every
strategy returns immediately the moment ``levels_completed`` increases, so the
live environment is left in the just-completed state on success and at the
level start on failure.
"""

from __future__ import annotations

import heapq
import logging
import time
from collections import deque
from itertools import product
from typing import Callable, Optional

from .config import COORDINATE_ACTION, GRID_SIZE
from .types import GameState

logger = logging.getLogger(__name__)

# Type aliases for the callable interfaces supplied by the EME agent.
StepFn = Callable[..., object]       # (action, x=None, y=None) -> response
ResetFn = Callable[[], object]       # () -> response
PerceiveFn = Callable[[object], object]  # response -> State | None

# An action element: either an int, or a (action_id, x, y) tuple.
Action_ = object


# ──────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────


def _invoke_step(step_fn: StepFn, action: Action_) -> object:
    """Execute one action through ``step_fn``, handling int and coord forms."""
    if isinstance(action, tuple):
        aid, x, y = action
        return step_fn(int(aid), x, y)
    return step_fn(int(action), None, None)


def _action_key(action: Action_):
    """Return a hashable, comparable key for an action element."""
    if isinstance(action, tuple):
        return tuple(action)
    return int(action)


def _perceive(perceive_fn: PerceiveFn, response: object):
    """Safely perceive a response into a State (or None)."""
    if response is None:
        return None
    try:
        return perceive_fn(response)
    except Exception:  # pragma: no cover - defensive
        return None


def _goal_reached(state, init_levels: int) -> bool:
    """True when *state* indicates the current level was completed."""
    if state is None:
        return False
    if getattr(state, "game_state", None) == GameState.WIN:
        return True
    return getattr(state, "levels_completed", 0) > init_levels


def _game_over(state) -> bool:
    return getattr(state, "game_state", None) == GameState.GAME_OVER


def _changed_objects(before, after) -> list:
    """Lightweight object-diff between two States (ids that moved/appeared/vanished)."""
    if before is None or after is None:
        return []
    b = {o.obj_id: o.position for o in getattr(before, "objects", [])}
    a = {o.obj_id: o.position for o in getattr(after, "objects", [])}
    changed = list(set(b) ^ set(a))
    for oid in set(b) & set(a):
        if b[oid] != a[oid]:
            changed.append(oid)
    return changed


def _find_player_pos(state, player_color: int) -> Optional[tuple]:
    """Find the position of the player object by its color.

    Returns (row, col) or None if not found.
    """
    if state is None or player_color < 0:
        return None
    for obj in getattr(state, "objects", []):
        if obj.color == player_color:
            return tuple(obj.position)
    return None


def _identify_target(state, player_color: int) -> Optional[tuple]:
    """Identify the most likely navigation target in a state.

    Strategy: find the rarest-color non-player object (fewest cells of that
    color in the grid). The rarest color is typically the goal/key/exit.

    Returns (row, col) or None.
    """
    if state is None:
        return None
    objects = getattr(state, "objects", [])
    if not objects:
        return None

    # Count cells per color (excluding player and background)
    color_counts: dict = {}
    color_positions: dict = {}
    for obj in objects:
        c = obj.color
        if c == player_color or c == 0:
            continue
        sz = getattr(obj, "size", 1) or 1
        color_counts[c] = color_counts.get(c, 0) + sz
        if c not in color_positions:
            color_positions[c] = tuple(obj.position)

    if not color_counts:
        # Fallback: first non-player object
        for obj in objects:
            if obj.color != player_color:
                return tuple(obj.position)
        return None

    # Rarest color = smallest total cell count
    rarest = min(color_counts, key=color_counts.get)
    return color_positions.get(rarest)


# ──────────────────────────────────────────────────────────────────────────
# 1. ActionPruner
# ──────────────────────────────────────────────────────────────────────────


class ActionPruner:
    """Discovers and eliminates useless actions.

    Algorithm (from Occam ``_discover_and_prune``):

    1. For each available action: reset to the level start, execute it, and
       observe the resulting state.
    2. If the state signature is unchanged → **no-op** (removed).
    3. If the resulting signature matches another action's → **duplicate**
       (only the first representative is kept).
    4. Result: a minimal *effective* action set that dramatically reduces the
       branching factor for every subsequent search.

    The pruner also records per-action ``(before, after)`` observations so the
    :class:`NavigationDetector` can reason about movement directions, and an
    ``action_impact`` dict mapping action keys to the number of objects changed
    (used for priority ordering in ComboSearch).
    """

    def __init__(self) -> None:
        self.effective_actions: list = []
        self.noop_actions: list = []
        self.duplicate_groups: list = []
        self.observations: list = []
        self.actions_spent: int = 0
        self.action_impact: dict = {}  # action_key -> num objects changed

    def discover(
        self,
        step_fn: StepFn,
        reset_fn: ResetFn,
        perceive_fn: PerceiveFn,
        available_actions: list,
        initial_state,
    ) -> list:
        """Probe each action and classify it as effective / no-op / duplicate.

        Returns the list of effective (non-noop, deduplicated) actions.
        """
        self.effective_actions = []
        self.noop_actions = []
        self.duplicate_groups = []
        self.observations = []
        self.actions_spent = 0
        self.action_impact = {}

        if initial_state is None:
            return []

        init_sig = initial_state.state_signature
        init_levels = initial_state.levels_completed
        sig_to_rep: dict = {}          # resulting signature -> representative action
        dup_map: dict = {}             # representative key -> [duplicate actions]

        for action in available_actions:
            reset_fn()
            self.actions_spent += 1
            resp = _invoke_step(step_fn, action)
            self.actions_spent += 1
            state = _perceive(perceive_fn, resp)
            if state is None:
                self.noop_actions.append(action)
                continue

            changed = _changed_objects(initial_state, state)
            self.observations.append({
                "action": action,
                "state_before": initial_state,
                "state_after": state,
                "objects_changed": changed,
            })
            # Track impact: number of objects changed by this action
            self.action_impact[_action_key(action)] = len(changed)

            # An action that immediately completes the level is always useful.
            if _goal_reached(state, init_levels):
                self.effective_actions.append(action)
                continue

            sig = state.state_signature
            if sig == init_sig:
                self.noop_actions.append(action)
                continue

            if sig in sig_to_rep:
                rep = sig_to_rep[sig]
                dup_map.setdefault(_action_key(rep), []).append(action)
                continue

            sig_to_rep[sig] = action
            self.effective_actions.append(action)

        self.duplicate_groups = [
            [rep] + dups for rep, dups in dup_map.items()
        ]

        # Leave the environment at the level start for the next strategy.
        reset_fn()
        self.actions_spent += 1
        return self.effective_actions


# ──────────────────────────────────────────────────────────────────────────
# 2. ReplayBFS (with iterative deepening)
# ──────────────────────────────────────────────────────────────────────────


class ReplayBFS:
    """Reset-and-replay breadth-first tree search with iterative deepening.

    Key insight: we do not need a world model. We can search by

    1. Resetting to the level start.
    2. Replaying a known prefix (which deterministically reaches a state).
    3. Trying one new action.
    4. Adding genuinely new states to the BFS frontier.
    5. Returning the winning sequence the moment the level completes.

    Iterative deepening: instead of a single BFS pass capped at max_depth,
    we progressively increase the depth limit through a schedule
    (default: 5, 10, 15, 20, 30). The frontier and visited set are shared
    across iterations so nodes discovered in earlier passes are not re-explored.
    This allows finding shallow solutions quickly while still reaching deep ones.
    """

    # Default depth schedule for iterative deepening
    DEFAULT_DEPTH_SCHEDULE = [5, 10, 15, 20, 30]

    def __init__(
        self,
        max_depth: int = 30,
        max_states: int = 5000,
        time_limit: float = 60.0,
    ) -> None:
        self.max_depth = max_depth
        self.max_states = max_states
        self.time_limit = time_limit
        self.actions_spent: int = 0
        self.resets: int = 0
        self.states_seen: int = 0

    def _replay_prefix(self, step_fn: StepFn, reset_fn: ResetFn, actions: list) -> None:
        """Reset to the level start and replay *actions* verbatim."""
        reset_fn()
        self.resets += 1
        self.actions_spent += 1
        for a in actions:
            _invoke_step(step_fn, a)
            self.actions_spent += 1

    def _build_depth_schedule(self) -> list:
        """Build the depth schedule adapted to max_depth."""
        schedule = [d for d in self.DEFAULT_DEPTH_SCHEDULE if d < self.max_depth]
        schedule.append(self.max_depth)
        return schedule

    def search(
        self,
        step_fn: StepFn,
        reset_fn: ResetFn,
        perceive_fn: PerceiveFn,
        effective_actions: list,
        initial_state,
        is_goal_fn: Optional[Callable[[object], bool]] = None,
        lethal_transitions: Optional[set] = None,
    ) -> tuple:
        """BFS via reset-and-replay with iterative deepening.

        Returns ``(winning_action_sequence, found_solution)``. When
        ``is_goal_fn`` is None, a level-completion increase is used as the goal.

        The search uses a shared frontier and visited set across depth
        iterations. Nodes at the current depth limit are deferred to the next
        iteration rather than discarded, preserving BFS optimality.

        Parameters
        ----------
        lethal_transitions : set, optional
            Set of ``(state_sig, action_int, coords_or_None)`` tuples known to
            cause GAME_OVER. Actions in this set are skipped during expansion.
        """
        self.actions_spent = 0
        self.resets = 0
        self.states_seen = 0
        if initial_state is None or not effective_actions:
            return [], False

        init_levels = initial_state.levels_completed
        goal_fn = is_goal_fn or (lambda s: _goal_reached(s, init_levels))
        t0 = time.time()

        root = _perceive(perceive_fn, reset_fn()) or initial_state
        self.resets += 1
        self.actions_spent += 1
        root_sig = root.state_signature
        visited = {root_sig}
        self.states_seen = 1
        frontier: deque = deque([(root_sig, [])])

        depth_schedule = self._build_depth_schedule()

        for depth_limit in depth_schedule:
            if not frontier:
                break
            next_frontier: deque = deque()

            while frontier:
                if time.time() - t0 > self.time_limit or len(visited) >= self.max_states:
                    break
                _sig, prefix = frontier.popleft()

                # Defer nodes at or beyond this depth limit to the next iteration
                if len(prefix) >= depth_limit:
                    next_frontier.append((_sig, prefix))
                    continue

                for action in effective_actions:
                    if time.time() - t0 > self.time_limit or len(visited) >= self.max_states:
                        break
                    # ── Death avoidance: skip lethal actions for this state ──
                    if lethal_transitions:
                        a_key = _action_key(action)
                        a_int = a_key[0] if isinstance(a_key, tuple) else int(a_key)
                        a_coords = (a_key[1], a_key[2]) if isinstance(a_key, tuple) and len(a_key) == 3 else None
                        if (_sig, a_int, a_coords) in lethal_transitions:
                            continue
                    # Return to the node, then branch with one new action.
                    self._replay_prefix(step_fn, reset_fn, prefix)
                    state = _perceive(perceive_fn, _invoke_step(step_fn, action))
                    self.actions_spent += 1
                    if state is None:
                        continue
                    if goal_fn(state):
                        logger.info("ReplayBFS solved: depth=%d", len(prefix) + 1)
                        return prefix + [action], True
                    if _game_over(state):
                        continue
                    nsig = state.state_signature
                    if nsig not in visited:
                        visited.add(nsig)
                        self.states_seen += 1
                        new_prefix = prefix + [action]
                        if len(new_prefix) >= depth_limit:
                            next_frontier.append((nsig, new_prefix))
                        else:
                            frontier.append((nsig, new_prefix))

            # Move deferred nodes to the frontier for the next depth iteration
            frontier = next_frontier
            if time.time() - t0 > self.time_limit or len(visited) >= self.max_states:
                break

        return [], False


# ──────────────────────────────────────────────────────────────────────────
# 3. NavigationDetector
# ──────────────────────────────────────────────────────────────────────────


class NavigationDetector:
    """Detects navigation / movement patterns in a game.

    From Occam: identify which object is the "player" (the one that moves
    consistently), map each action to a direction vector ``(dr, dc)``, and find
    static objects that are likely targets. This enables Manhattan-distance
    heuristics and action re-ordering for directed search.
    """

    def __init__(self) -> None:
        self.action_directions: dict = {}     # action_key -> (dr, dc)
        self.player_color: int = -1
        self.target_positions: list = []      # list of (row, col)
        self.is_navigation_game: bool = False

    def detect(self, observations: list) -> bool:
        """Analyse pruner observations to detect navigation patterns.

        ``observations`` is a list of dicts with keys ``action``,
        ``state_before``, ``state_after`` and ``objects_changed``.
        Returns True when the game looks like a navigation game.
        """
        self.action_directions = {}
        self.player_color = -1
        self.target_positions = []
        self.is_navigation_game = False
        if not observations:
            return False

        move_counts: dict = {}    # color -> times it moved
        dir_votes: dict = {}      # action_key -> list of (dr, dc)
        last_after = None

        for obs in observations:
            before = obs.get("state_before")
            after = obs.get("state_after")
            action = obs.get("action")
            if before is None or after is None:
                continue
            last_after = after
            bobj = {o.obj_id: o for o in getattr(before, "objects", [])}
            aobj = {o.obj_id: o for o in getattr(after, "objects", [])}
            moved = []
            for oid, ob in bobj.items():
                oa = aobj.get(oid)
                if oa is not None and oa.position != ob.position:
                    dr = oa.position[0] - ob.position[0]
                    dc = oa.position[1] - ob.position[1]
                    moved.append((ob.color, dr, dc))
            if len(moved) == 1:
                color, dr, dc = moved[0]
                if (dr, dc) == (0, 0):
                    continue
                move_counts[color] = move_counts.get(color, 0) + 1
                dir_votes.setdefault(_action_key(action), []).append((dr, dc))

        if not move_counts:
            return False

        # The player is the color that moves most consistently.
        self.player_color = max(move_counts.items(), key=lambda kv: kv[1])[0]
        for akey, dirs in dir_votes.items():
            dr = round(sum(d[0] for d in dirs) / len(dirs))
            dc = round(sum(d[1] for d in dirs) / len(dirs))
            if (dr, dc) != (0, 0):
                self.action_directions[akey] = (dr, dc)

        # Targets: static, non-player objects in the most recent observation.
        if last_after is not None:
            for obj in getattr(last_after, "objects", []):
                if obj.color != self.player_color:
                    self.target_positions.append(tuple(obj.position))

        self.is_navigation_game = (
            len(self.action_directions) >= 2
            and move_counts.get(self.player_color, 0) >= 2
        )
        return self.is_navigation_game

    def heuristic(self, current_pos: tuple, target_pos: tuple) -> int:
        """Manhattan distance heuristic for A* / directed search."""
        if current_pos is None or target_pos is None:
            return 0
        return abs(current_pos[0] - target_pos[0]) + abs(current_pos[1] - target_pos[1])

    def ordered_actions(self, effective_actions: list) -> list:
        """Re-order actions so detected movement actions come first.

        Non-movement actions keep their relative order afterwards. This is a
        cheap way to bias exhaustive search toward navigation solutions.
        """
        if not self.is_navigation_game:
            return list(effective_actions)
        movers = [a for a in effective_actions if _action_key(a) in self.action_directions]
        others = [a for a in effective_actions if _action_key(a) not in self.action_directions]
        return movers + others


# ──────────────────────────────────────────────────────────────────────────
# 4. NavigationAStar
# ──────────────────────────────────────────────────────────────────────────


class NavigationAStar:
    """A* search directed by Manhattan-distance heuristic for navigation games.

    When NavigationDetector identifies a navigation game (movement actions cause
    consistent position changes), this replaces blind BFS with a heuristic-
    guided search that dramatically reduces the number of states explored.

    Algorithm:
    1. Identify the target: rarest-color non-player object (likely goal/key/exit).
    2. Use A* with f(n) = g(n) + h(n) where g = actions taken and
       h = Manhattan distance from player to target.
    3. Like ReplayBFS, uses reset-and-replay (no world model needed).
    4. Falls back to BFS order when no target can be identified.

    The A* uses the env's actual step function to evaluate states, not a model.
    """

    def __init__(
        self,
        max_depth: int = 40,
        max_states: int = 4000,
        time_limit: float = 60.0,
    ) -> None:
        self.max_depth = max_depth
        self.max_states = max_states
        self.time_limit = time_limit
        self.actions_spent: int = 0
        self.resets: int = 0
        self.states_seen: int = 0

    def _replay_prefix(self, step_fn: StepFn, reset_fn: ResetFn, actions: list) -> None:
        """Reset to the level start and replay *actions* verbatim."""
        reset_fn()
        self.resets += 1
        self.actions_spent += 1
        for a in actions:
            _invoke_step(step_fn, a)
            self.actions_spent += 1

    def search(
        self,
        step_fn: StepFn,
        reset_fn: ResetFn,
        perceive_fn: PerceiveFn,
        effective_actions: list,
        initial_state,
        nav_detector: NavigationDetector,
        lethal_transitions: Optional[set] = None,
    ) -> tuple:
        """A* search using Manhattan distance heuristic.

        Returns ``(winning_action_sequence, found_solution)``.

        Parameters
        ----------
        nav_detector :
            Must have been run already (``detect()`` called). Provides
            ``player_color`` and ``action_directions`` for the heuristic.
        lethal_transitions : set, optional
            Set of ``(state_sig, action_int, coords_or_None)`` tuples known to
            cause GAME_OVER. Treated as walls — never expanded.
        """
        self.actions_spent = 0
        self.resets = 0
        self.states_seen = 0
        if initial_state is None or not effective_actions:
            return [], False
        if not nav_detector.is_navigation_game:
            return [], False

        init_levels = initial_state.levels_completed
        player_color = nav_detector.player_color
        t0 = time.time()

        # Identify the target position
        target_pos = _identify_target(initial_state, player_color)
        if target_pos is None and nav_detector.target_positions:
            target_pos = nav_detector.target_positions[0]
        if target_pos is None:
            logger.debug("NavigationAStar: no target identified, skipping")
            return [], False

        logger.debug("NavigationAStar: target=%s player_color=%d", target_pos, player_color)

        # Initialize root
        root = _perceive(perceive_fn, reset_fn()) or initial_state
        self.resets += 1
        self.actions_spent += 1
        root_sig = root.state_signature

        # Compute initial heuristic
        root_player_pos = _find_player_pos(root, player_color)
        h0 = nav_detector.heuristic(root_player_pos, target_pos) if root_player_pos else 0

        # Priority queue: (f_score, counter, state_sig, prefix, player_pos)
        counter = 0
        open_set: list = [(h0, counter, root_sig, [], root_player_pos)]
        g_scores: dict = {root_sig: 0}
        visited: set = set()
        self.states_seen = 1

        while open_set:
            if time.time() - t0 > self.time_limit or len(visited) >= self.max_states:
                break

            f, _, sig, prefix, player_pos = heapq.heappop(open_set)

            if sig in visited:
                continue
            visited.add(sig)

            if len(prefix) >= self.max_depth:
                continue

            for action in effective_actions:
                if time.time() - t0 > self.time_limit or len(visited) >= self.max_states:
                    break

                # ── Death avoidance: skip lethal actions for this state ──
                if lethal_transitions:
                    a_key = _action_key(action)
                    a_int = a_key[0] if isinstance(a_key, tuple) else int(a_key)
                    a_coords = (a_key[1], a_key[2]) if isinstance(a_key, tuple) and len(a_key) == 3 else None
                    if (sig, a_int, a_coords) in lethal_transitions:
                        continue

                # Reset and replay to reach this node, then try the action
                self._replay_prefix(step_fn, reset_fn, prefix)
                state = _perceive(perceive_fn, _invoke_step(step_fn, action))
                self.actions_spent += 1

                if state is None:
                    continue
                if _goal_reached(state, init_levels):
                    logger.info("NavigationAStar solved: depth=%d", len(prefix) + 1)
                    return prefix + [action], True
                if _game_over(state):
                    continue

                nsig = state.state_signature
                if nsig in visited:
                    continue

                g = len(prefix) + 1
                if g > g_scores.get(nsig, float("inf")):
                    continue
                g_scores[nsig] = g

                # Compute heuristic from new player position
                new_player_pos = _find_player_pos(state, player_color)
                h = nav_detector.heuristic(new_player_pos, target_pos) if new_player_pos else 0
                f_new = g + h

                counter += 1
                self.states_seen += 1
                heapq.heappush(open_set, (f_new, counter, nsig, prefix + [action], new_player_pos))

        logger.debug("NavigationAStar: exhausted (states=%d, actions=%d)",
                     self.states_seen, self.actions_spent)
        return [], False


# ──────────────────────────────────────────────────────────────────────────
# 5. ComboSearch
# ──────────────────────────────────────────────────────────────────────────


class ComboSearch:
    """Iterative-deepening exhaustive search over short action sequences.

    From Occam: try every combination of effective actions up to length N,
    shortest first. Because the effective action set is already pruned (no-ops
    and duplicates removed), the branching factor stays small. Useful for games
    whose solution is a specific short sequence ("press A, B, C in order").

    The maximum depth is adaptive:
    - When branching factor <= 4 and max_length >= 6: extend to depth 8
      (4^8 = 65536, manageable with time limit)
    - When branching > 4: keep max_length (default 6) to avoid explosion
    - Further reduced for very large branching factors (>6, >10, >16)

    The wall-clock limit is authoritative.
    """

    def __init__(self, max_length: int = 6, time_limit: float = 30.0) -> None:
        self.max_length = max_length
        self.time_limit = time_limit
        self.actions_spent: int = 0

    def _depth_cap(self, branching: int) -> int:
        """Compute the effective depth cap based on branching factor.

        Low branching (<=4) with default max_length allows deeper search (8).
        High branching forces shallower limits to avoid combinatorial explosion.
        """
        cap = self.max_length
        # Low branching factor: extend depth for better coverage
        if branching <= 4 and self.max_length >= 6:
            cap = 8
        if branching > 6:
            cap = min(cap, 4)
        if branching > 10:
            cap = min(cap, 3)
        if branching > 16:
            cap = min(cap, 2)
        return max(1, cap)

    def search(
        self,
        step_fn: StepFn,
        reset_fn: ResetFn,
        perceive_fn: PerceiveFn,
        effective_actions: list,
        initial_state,
        lethal_transitions: Optional[set] = None,
    ) -> tuple:
        """Iterative-deepening search. Returns ``(winning_sequence, found)``.

        Parameters
        ----------
        lethal_transitions : set, optional
            Set of ``(state_sig, action_int, coords_or_None)`` tuples known to
            cause GAME_OVER. Lethal actions from the initial state are filtered
            out of the combination space to avoid guaranteed-death branches.
        """
        self.actions_spent = 0
        if initial_state is None or not effective_actions:
            return [], False

        # ── Death avoidance: filter lethal actions from initial state ──
        if lethal_transitions:
            init_sig = initial_state.state_signature
            filtered = []
            for a in effective_actions:
                a_key = _action_key(a)
                a_int = a_key[0] if isinstance(a_key, tuple) else int(a_key)
                a_coords = (a_key[1], a_key[2]) if isinstance(a_key, tuple) and len(a_key) == 3 else None
                if (init_sig, a_int, a_coords) not in lethal_transitions:
                    filtered.append(a)
            if filtered:
                effective_actions = filtered
            # If ALL actions are lethal, keep the original set (last resort)

        init_levels = initial_state.levels_completed
        t0 = time.time()
        depth_cap = self._depth_cap(len(effective_actions))

        for depth in range(1, depth_cap + 1):
            if time.time() - t0 > self.time_limit:
                break
            for combo in product(effective_actions, repeat=depth):
                if time.time() - t0 > self.time_limit:
                    return [], False
                reset_fn()
                self.actions_spent += 1
                for a in combo:
                    state = _perceive(perceive_fn, _invoke_step(step_fn, a))
                    self.actions_spent += 1
                    if state is None:
                        break
                    if _goal_reached(state, init_levels):
                        logger.info("ComboSearch solved: depth=%d", depth)
                        return list(combo), True
                    if _game_over(state):
                        break

        return [], False


# ──────────────────────────────────────────────────────────────────────────
# 6. CrossLevelCache
# ──────────────────────────────────────────────────────────────────────────


class CrossLevelCache:
    """Caches winning action sequences and replays them on later levels.

    From Occam (a large share of its RHAE win): many games have levels with
    near-identical mechanics. If level 1 was solved with a given sequence, that
    same sequence — or a prefix of it — is a very cheap first guess for level 2.

    Strategies tried, in order:

    1. The most recent winning sequence (most likely to still apply).
    2. Every previously winning sequence.
    3. Truncations (prefixes) of those sequences.
    """

    def __init__(self) -> None:
        self.winning_sequences: list = []
        self.effective_actions_per_level: list = []
        self.actions_spent: int = 0

    def reset(self) -> None:
        """Clear the cache (call at the start of each new game)."""
        self.winning_sequences = []
        self.effective_actions_per_level = []
        self.actions_spent = 0

    def record_win(self, level_idx: int, sequence: list, effective_actions: list) -> None:
        """Record a winning sequence for future reuse (dedup consecutive equal)."""
        if not sequence:
            return
        if self.winning_sequences and self.winning_sequences[-1] == list(sequence):
            self.effective_actions_per_level.append(list(effective_actions or []))
            return
        self.winning_sequences.append(list(sequence))
        self.effective_actions_per_level.append(list(effective_actions or []))

    def try_cached_sequences(
        self,
        step_fn: StepFn,
        reset_fn: ResetFn,
        perceive_fn: PerceiveFn,
        current_state,
    ) -> tuple:
        """Try previously winning sequences on the current level.

        Returns ``(winning_sequence, found)``.
        """
        self.actions_spent = 0
        if current_state is None or not self.winning_sequences:
            return [], False

        init_levels = current_state.levels_completed

        # Build an ordered, de-duplicated candidate list.
        candidates: list = []
        candidates.append(self.winning_sequences[-1])
        for seq in reversed(self.winning_sequences):
            candidates.append(seq)
            for length in range(len(seq) - 1, 0, -1):
                candidates.append(seq[:length])

        seen: set = set()
        for seq in candidates:
            key = tuple(_action_key(a) for a in seq)
            if not key or key in seen:
                continue
            seen.add(key)

            reset_fn()
            self.actions_spent += 1
            for a in seq:
                state = _perceive(perceive_fn, _invoke_step(step_fn, a))
                self.actions_spent += 1
                if state is None:
                    break
                if _goal_reached(state, init_levels):
                    logger.info("CrossLevelCache solved: len=%d", len(seq))
                    return list(seq), True
                if _game_over(state):
                    break

        # Leave env at level start for the next strategy.
        reset_fn()
        self.actions_spent += 1
        return [], False


# ──────────────────────────────────────────────────────────────────────────
# 7. OccamSolver — orchestrator
# ──────────────────────────────────────────────────────────────────────────


class OccamSolver:
    """Complete Occam-inspired solver orchestrating all deterministic strategies.

    Escalation order with budget allocation:

    1. :class:`CrossLevelCache`    (5%)  — replay a previous winning sequence.
    2. :class:`ActionPruner`       (5%)  — discover the effective action set.
    3. :class:`ComboSearch`        (30%) — try short exhaustive sequences.
    4. :class:`NavigationAStar`    (30%) — A* for navigation games.
    5. :class:`ReplayBFS`          (30%) — full reset-and-replay tree search.

    If everything fails, ``solve_level`` returns ``(None, False, info)`` and EME
    falls through to its normal EXPLORE → MODEL → PLAN → EXECUTE pipeline. The
    ``info`` dict still carries the discovered effective actions / navigation
    hints so the LLM path can benefit from the cheap probing already done.

    For ACTION6 (click) games, effective click positions are discovered via
    quick probing and used as a "virtual action set", reducing the branching
    factor from 4096 (64x64 grid) to typically 3-8 meaningful positions.
    """

    def __init__(self, time_budget: float = 120.0) -> None:
        self.pruner = ActionPruner()
        self.replay_bfs = ReplayBFS()
        self.nav_detector = NavigationDetector()
        self.nav_astar = NavigationAStar()
        self.combo_search = ComboSearch()
        self.cache = CrossLevelCache()
        self.time_budget = time_budget

    # ── lifecycle ────────────────────────────────────────────────────────
    def reset_for_new_game(self) -> None:
        """Clear cross-level state at the start of each game."""
        self.cache.reset()

    # ── action expansion ─────────────────────────────────────────────────
    def _click_candidates(self, state, cap: int = 12) -> list:
        """Coordinate click targets derived from perceived objects + centre."""
        cands: list = []
        if state is not None:
            for obj in getattr(state, "objects", [])[:cap]:
                r, c = obj.position
                cands.append((int(c), int(r)))  # (x, y)
        centre = GRID_SIZE // 2
        cands.append((centre, centre))
        seen: set = set()
        out: list = []
        for p in cands:
            if p not in seen:
                seen.add(p)
                out.append(p)
            if len(out) >= cap:
                break
        return out

    def _expand_actions(self, available_actions: list, state,
                        effective_clicks: Optional[list] = None) -> list:
        """Expand ``ACTION6`` into concrete ``(6, x, y)`` coordinate actions.

        If ``effective_clicks`` is provided (from dense_click_scan or Occam's
        own probing) AND the set is small (≤ 16), only those positions are used
        — dramatically reducing the branching factor from 4096 to a handful of
        virtual actions. If the set is too large (non-discriminative game),
        falls back to object-based candidates.
        """
        actions: list = []
        has_coord = False
        for a in available_actions:
            if int(a) == COORDINATE_ACTION:
                has_coord = True
            else:
                actions.append(int(a))
        if has_coord:
            if effective_clicks and len(effective_clicks) <= 16:
                # Use only discovered effective click positions (small virtual set)
                for (x, y) in effective_clicks:
                    actions.append((COORDINATE_ACTION, int(x), int(y)))
            else:
                for (x, y) in self._click_candidates(state):
                    actions.append((COORDINATE_ACTION, x, y))
        return actions

    def _discover_effective_clicks(
        self,
        step_fn: StepFn,
        reset_fn: ResetFn,
        perceive_fn: PerceiveFn,
        state,
        deadline: float,
        max_probes: int = 64,
    ) -> list:
        """Quick probe to find effective click positions within Occam.

        Scans a coarse grid (step=8 → 64 positions) and keeps only those
        where clicking causes a state change. This converts the 4096-position
        coordinate space into a small virtual action set.

        IMPORTANT: If too many positions are effective (> 50% or > 16), the
        game responds to clicks everywhere and the discovery is NOT
        discriminative. In that case, returns empty so the caller falls back
        to object-based click candidates (which are more targeted).

        Parameters
        ----------
        deadline : float
            Absolute time (time.time()) after which probing must stop.
        max_probes : int
            Maximum number of positions to test.

        Returns
        -------
        list of (x, y) tuples that caused state changes (empty if non-discriminative).
        """
        if state is None:
            return []

        effective: list = []
        init_sig = state.state_signature
        step_size = 8  # 8x8 = 64 positions
        probes = 0
        early_exit = False

        for y in range(0, GRID_SIZE, step_size):
            for x in range(0, GRID_SIZE, step_size):
                if probes >= max_probes or time.time() > deadline:
                    break
                probes += 1
                reset_fn()
                resp = step_fn(COORDINATE_ACTION, x, y)
                new_state = _perceive(perceive_fn, resp)
                if new_state is not None:
                    if new_state.state_signature != init_sig:
                        effective.append((x, y))
                    if _goal_reached(new_state, state.levels_completed):
                        # Immediate win from a single click!
                        effective.insert(0, (x, y))
                # Early exit: if first 16 probes are ALL effective, the game
                # responds to clicks everywhere — not discriminative.
                if probes == 16 and len(effective) >= 16:
                    early_exit = True
                    break
            if early_exit or probes >= max_probes or time.time() > deadline:
                break

        reset_fn()  # Leave env at level start

        # Discriminative check: if most positions are effective, the game
        # responds to clicks everywhere — not useful for reducing branching.
        if probes > 0 and (len(effective) > 16 or len(effective) > probes * 0.5):
            logger.debug("Click discovery non-discriminative (%d/%d effective), "
                         "falling back to object-based candidates",
                         len(effective), probes)
            return []

        if effective:
            logger.debug("Discovered %d effective click positions (from %d probes)",
                         len(effective), probes)
        return effective

    def _order_by_impact(self, effective: list, action_impact: dict) -> list:
        """Order actions by impact (objects changed), highest first.

        Actions that caused more state changes are tried first in ComboSearch,
        increasing the chance of finding solutions with impactful action combos.
        Actions not in the impact dict retain their original relative order.
        """
        if not action_impact:
            return list(effective)

        def impact_key(a):
            return -action_impact.get(_action_key(a), 0)

        return sorted(effective, key=impact_key)

    # ── main entry point ─────────────────────────────────────────────────
    def solve_level(
        self,
        step_fn: StepFn,
        reset_fn: ResetFn,
        perceive_fn: PerceiveFn,
        available_actions: list,
        initial_state,
        level_idx: int = 0,
        use_cache: bool = True,
        effective_clicks: Optional[list] = None,
        lethal_transitions: Optional[set] = None,
    ) -> tuple:
        """Attempt to solve the current level deterministically.

        Returns ``(winning_sequence, solved, info)`` where ``info`` contains
        ``strategy_used``, ``actions_spent``, ``time_spent``, ``effective_actions``
        and ``is_navigation_game``.

        Parameters
        ----------
        effective_clicks : list of (x, y), optional
            Pre-discovered effective click positions from dense_click_scan or
            the explorer. If None and ACTION6 is available, Occam will do its
            own quick probing to find them.
        lethal_transitions : set, optional
            Set of ``(state_sig, action_int, coords_or_None)`` tuples known to
            cause GAME_OVER. Passed to sub-strategies so they skip deadly branches.

        ``use_cache=False`` skips the CrossLevelCache replay entirely. The caller
        sets this when a previous cache hit turned out to be a *false* solve
        (the engine did not advance ``levels_completed``), so the real solvers
        (ComboSearch / ReplayBFS) still get a chance on that level instead of
        the level being abandoned to the (model-dependent) EME pipeline.

        Budget allocation (fractions of self.time_budget):
        - CrossLevelCache: 5%
        - ActionPruner + click discovery: 5%
        - ComboSearch: 30%
        - NavigationAStar: 30%
        - ReplayBFS: 30%
        """
        t0 = time.time()
        budget = self.time_budget
        info = {
            "strategy_used": None,
            "actions_spent": 0,
            "time_spent": 0.0,
            "effective_actions": [],
            "is_navigation_game": False,
        }

        # Compute absolute deadlines for each phase
        cache_dl = t0 + budget * 0.05
        prune_dl = t0 + budget * 0.10
        combo_dl = t0 + budget * 0.40
        nav_dl = t0 + budget * 0.70
        bfs_dl = t0 + budget * 1.00

        # Reset to the level start and take a fresh reading.
        state = _perceive(perceive_fn, reset_fn()) or initial_state
        if state is None:
            return None, False, info

        raw_actions = list(available_actions) if available_actions else [
            int(a) for a in getattr(state, "available_actions", [])
        ]

        # ── Handle ACTION6 click games: discover effective positions ──
        has_coord = any(int(a) == COORDINATE_ACTION for a in raw_actions)
        clicks_to_use = effective_clicks
        if has_coord and not clicks_to_use:
            # Do our own quick probing within the prune budget
            clicks_to_use = self._discover_effective_clicks(
                step_fn, reset_fn, perceive_fn, state,
                deadline=min(prune_dl, t0 + budget * 0.08),
            )

        expanded = self._expand_actions(raw_actions, state, clicks_to_use)

        # ── 1. Cross-level cache (cheapest, 5% budget) ──
        if use_cache and time.time() < cache_dl:
            seq, solved = self.cache.try_cached_sequences(step_fn, reset_fn, perceive_fn, state)
            info["actions_spent"] += self.cache.actions_spent
            if solved:
                info.update(strategy_used="cross_level_cache", time_spent=time.time() - t0)
                return seq, True, info

        # ── 2. Action pruning (5% budget) ──
        effective = self.pruner.discover(
            step_fn, reset_fn, perceive_fn, expanded, state
        )
        info["actions_spent"] += self.pruner.actions_spent
        # IMPORTANT: set effective_actions BEFORE any reordering so callers
        # see the raw pruned set (test compatibility).
        info["effective_actions"] = list(effective)

        # ── 3. Navigation detection (biases ordering) ──
        is_nav = self.nav_detector.detect(self.pruner.observations)
        info["is_navigation_game"] = is_nav
        if is_nav:
            effective = self.nav_detector.ordered_actions(effective)

        if not effective:
            reset_fn()
            info["time_spent"] = time.time() - t0
            return None, False, info

        # Order by impact for ComboSearch (actions with more state changes first)
        combo_actions = self._order_by_impact(effective, self.pruner.action_impact)

        # ── 4. Combo search (30% budget) ──
        if time.time() < combo_dl:
            combo_time = max(0.5, combo_dl - time.time())
            self.combo_search.time_limit = combo_time
            seq, solved = self.combo_search.search(
                step_fn, reset_fn, perceive_fn, combo_actions, state,
                lethal_transitions=lethal_transitions,
            )
            info["actions_spent"] += self.combo_search.actions_spent
            if solved:
                self.cache.record_win(level_idx, seq, effective)
                info.update(strategy_used="combo_search", time_spent=time.time() - t0)
                return seq, True, info

        # ── 5. Navigation A* (30% budget) ──
        if is_nav and time.time() < nav_dl:
            nav_time = max(0.5, nav_dl - time.time())
            self.nav_astar.time_limit = nav_time
            seq, solved = self.nav_astar.search(
                step_fn, reset_fn, perceive_fn, effective, state, self.nav_detector,
                lethal_transitions=lethal_transitions,
            )
            info["actions_spent"] += self.nav_astar.actions_spent
            if solved:
                self.cache.record_win(level_idx, seq, effective)
                info.update(strategy_used="nav_astar", time_spent=time.time() - t0)
                return seq, True, info

        # ── 6. Replay BFS with iterative deepening (30% budget) ──
        if time.time() < bfs_dl:
            bfs_time = max(0.5, bfs_dl - time.time())
            self.replay_bfs.time_limit = bfs_time
            seq, solved = self.replay_bfs.search(
                step_fn, reset_fn, perceive_fn, effective, state,
                lethal_transitions=lethal_transitions,
            )
            info["actions_spent"] += self.replay_bfs.actions_spent
            if solved:
                self.cache.record_win(level_idx, seq, effective)
                info.update(strategy_used="replay_bfs", time_spent=time.time() - t0)
                return seq, True, info

        # All strategies exhausted — leave env at level start for EME.
        reset_fn()
        info["time_spent"] = time.time() - t0
        return None, False, info

    # ── cross-level bookkeeping ──────────────────────────────────────────
    def record_level_result(
        self, level_idx: int, sequence: list, effective_actions: list, solved: bool
    ) -> None:
        """Record a level outcome so future levels can reuse the sequence."""
        if solved and sequence:
            self.cache.record_win(level_idx, sequence, effective_actions or [])

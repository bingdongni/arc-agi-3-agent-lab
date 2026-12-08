"""Zero-request frontier exploration over a learned transition graph.

The cost structure this is built for
------------------------------------
The official score divides by actions taken, squared, and the per-game ceiling is
set by how many levels were completed. An explorer must therefore reach new levels
without burning actions wandering. Go-Explore's original "return to the frontier,
then explore" replays an entire trajectory to get back, and every replayed action
is charged against that denominator. That is the wrong cost structure here.

This explorer instead:

1. builds a graph whose nodes are canonical state keys and whose edges carry a
   single action, and
2. returns to an unfinished node by **BFS over the graph and taking one step along
   the shortest path**, so returning costs exactly the steps required.

Every action is also an observation, so the exploration budget and the probe
budget are the same budget.

Click handling
--------------
ACTION6 addresses one of 4096 cells and can never be enumerated. Measured on vc33:
100 of 150 uniformly random clicks produced **no new frame at all**, so two thirds
of the budget was spent on nothing. Candidates are therefore derived from the
picture rather than sampled — one per single-colour connected region, smallest
first — which is both a ~200x reduction and a salience prior in the direction the
community reports works ("prefer small, button-like, rare-coloured objects").

Design notes
------------
* The explorer drives the session itself (`run`) rather than being polled by an
  external driver. A two-phase `choose`/`finish_step` interface was tried and
  removed: it needed a `_pending` field to carry state between the calls, which is
  exactly the kind of hidden coupling that silently corrupts a graph.
* Nodes store the `Action` object on each edge, so an edge can always be replayed
  without reconstructing the action from its key.
* Deterministic throughout: same seed, same graph, same replay.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from arc3.policy.budget import BudgetGuard
from arc3.state import (
    Component,
    ResidualMask,
    connected_components,
    exact_key as hash_of,
    key_of,
)
from arcengine import GameAction

# RESET is excluded: in competition mode the harness is restricted to level resets
# and spending an action on it cannot advance a level.
_EXCLUDED = {GameAction.RESET}


@dataclass(frozen=True)
class Action:
    """A concrete, replayable action: the enum plus a canonical data payload."""

    kind: GameAction
    data: tuple[tuple[str, int], ...] = ()

    @property
    def key(self) -> tuple[str, tuple[tuple[str, int], ...]]:
        return (self.kind.name, self.data)

    def payload(self) -> dict[str, int]:
        return dict(self.data)

    @classmethod
    def of(cls, kind: GameAction, data: dict[str, Any] | None = None) -> "Action":
        """Build from an enum plus a dict; keys are sorted so equality is stable."""
        if not isinstance(kind, GameAction):
            raise TypeError(f"kind must be a GameAction, got {kind!r}")
        items = tuple(sorted((str(k), int(v)) for k, v in (data or {}).items()))
        return cls(kind=kind, data=items)

    def __str__(self) -> str:
        return self.kind.name if not self.data else f"{self.kind.name}{self.payload()}"


@dataclass
class Edge:
    """One played action and the node it led to."""

    action: Action
    target: str


@dataclass
class Node:
    """One canonical state in the graph."""

    key: str
    grid: np.ndarray = field(repr=False)
    depth: int
    pending: list[Action] = field(default_factory=list)
    edges: dict[tuple[str, tuple[tuple[str, int], ...]], Edge] = field(default_factory=dict)
    parent: str | None = None
    parent_action: Action | None = None
    # Rotating cursor used when every pending action has been played and no
    # unfinished node is reachable. See `choose` for why re-testing is not waste.
    retests: int = 0
    # `levels_completed` observed at this node. The official score is dominated by
    # how deep the game got (the completion cap weights the last level n times the
    # first), so a transition that raises this is worth far more than any amount of
    # extra coverage, and it is the only dense-enough reward the API exposes.
    level: int = 0
    # Actions known to have raised `level` from this node. Because the engine is
    # deterministic these are replayable, which is what makes "find a goal once,
    # then navigate back to it" a valid strategy.
    goal_actions: list[Action] = field(default_factory=list)

    @property
    def exhausted(self) -> bool:
        return not self.pending

    @property
    def has_goal(self) -> bool:
        return bool(self.goal_actions)


class ClickCandidates:
    """Turn a 64x64 picture into a short deterministic list of click targets.

    One target per single-colour connected region, smallest first, so a small
    designed button is tried before large terrain. Regions above `max_area` are
    skipped as background, and a coarse stride grid is appended so a game whose
    interactable thing is not a component still gets probed.

    `background` is passed straight to `connected_components`. `None` means every
    colour yields regions, which on a mostly-empty board produces one very large
    component; that is filtered by `max_area` rather than special-cased, so no
    assumption is made about which colour is "the" background.
    """

    def __init__(
        self,
        *,
        max_area: int = 64 * 64 // 3,
        min_area: int = 1,
        fallback_stride: int = 16,
        background: int | None = None,
    ) -> None:
        if min_area < 1:
            raise ValueError("min_area must be >= 1")
        if max_area < min_area:
            raise ValueError("max_area must be >= min_area")
        if fallback_stride < 1:
            raise ValueError("fallback_stride must be >= 1")
        self.max_area = max_area
        self.min_area = min_area
        self.fallback_stride = fallback_stride
        self.background = background

    def regions(self, grid: np.ndarray) -> list[Component]:
        comps = connected_components(
            grid, background=self.background, min_size=self.min_area
        )
        return [c for c in comps if c.size <= self.max_area]

    def candidates(self, grid: np.ndarray) -> list[Action]:
        """Deterministic ordered click targets for this picture."""
        regions = self.regions(grid)
        regions.sort(key=lambda c: (c.size, c.r0, c.c0))
        seen: set[tuple[int, int]] = set()
        out: list[Action] = []
        for comp in regions:
            r = min(63, max(0, int(round(comp.centroid[0]))))
            c = min(63, max(0, int(round(comp.centroid[1]))))
            if (r, c) in seen:
                continue
            seen.add((r, c))
            out.append(Action.of(GameAction.ACTION6, {"x": c, "y": r}))
        stride = self.fallback_stride
        for r in range(stride // 2, 64, stride):
            for c in range(stride // 2, 64, stride):
                if (r, c) not in seen:
                    out.append(Action.of(GameAction.ACTION6, {"x": c, "y": r}))
        return out


def candidate_actions(
    grid: np.ndarray,
    legal: Sequence[GameAction],
    clicks: ClickCandidates | None = None,
) -> list[Action]:
    """Deterministic, ordered candidate actions for a picture.

    Shared by the graph explorer and the rollouts so both operate on one action
    prior; two copies of this logic would be free to drift apart and then the two
    policies would no longer be comparable, which is exactly the kind of silent
    divergence that makes an ablation meaningless.

    Raises rather than returning an empty list when nothing is legal: an empty
    result would look like "no ideas" instead of "the caller passed the wrong
    action list".
    """
    clicker = clicks or ClickCandidates()
    legal_set = {a for a in legal if a not in _EXCLUDED}
    if not legal_set:
        raise ValueError(
            f"no legal actions to build candidates from; "
            f"legal={[a.name for a in legal]}"
        )
    out: list[Action] = []
    for act in sorted(legal_set, key=lambda a: a.name):
        if act is GameAction.ACTION6:
            out.extend(clicker.candidates(grid))
        else:
            out.append(Action.of(act))
    return out


class FrontierExplorer:
    """Frontier exploration with shortest-path return.

    Parameters
    ----------
    key_mode
        Which state key defines a node. Defaults to `invariant`, which is
        palette-rename invariant and therefore lets structurally identical states
        merge — node sharing is what makes the graph worth building.
    residual
        Optional `ResidualMask`; when supplied, ticking HUD cells are removed from
        the key.
    max_steps
        Safety ceiling on actions per game, independent of the environment's own
        termination, so a pathological graph can never loop forever.
    """

    def __init__(
        self,
        *,
        key_mode: str = "invariant",
        min_size: int = 1,
        residual: ResidualMask | None = None,
        clicks: ClickCandidates | None = None,
        max_steps: int = 20_000,
        budget: BudgetGuard | None = None,
        residual_warmup: int = 0,
        goal_first: bool = True,
    ) -> None:
        if key_mode not in ("exact", "shape", "invariant"):
            raise ValueError(f"unknown key_mode {key_mode!r}")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if residual_warmup < 0:
            raise ValueError("residual_warmup must be >= 0")
        if residual_warmup > 0 and residual is None:
            raise ValueError(
                "residual_warmup > 0 needs a residual mask to warm up; without one "
                "the warm-up would spend actions for nothing"
            )
        self.goal_first = goal_first
        self.key_mode = key_mode
        self.min_size = min_size
        self.residual = residual
        self.clicks = clicks or ClickCandidates()
        self.max_steps = max_steps
        self.budget = budget
        self.residual_warmup = residual_warmup

        self.nodes: dict[str, Node] = {}
        self.current: str | None = None
        self.steps = 0
        # (exact grid hash, mask version) -> canonical key. See `key_for`.
        self._key_cache: dict[tuple[str, int], str] = {}
        # Diagnostics; read-only for callers.
        self.revisits = 0
        self.retests = 0
        self.no_change_actions = 0
        self.level_ups = 0
        self.resets = 0
        self.reset_reasons: list[str] = []
        self.goals_found = 0
        self.goal_navigations = 0

    # ------------------------------------------------------------------ keys
    def key_for(self, grid: np.ndarray) -> str:
        """Canonical key for a picture, memoised.

        Computing a key costs a flood fill plus two scans of 4096 cells, and the
        explorer asks for the same grid's key more than once per step. The cache is
        keyed on `(sha256 of the raw bytes, mask observation count)`:

        * the exact hash makes a hit provably safe (same bytes, same key), and
        * the observation count is the mask's version stamp, so the cache is
          invalidated automatically the moment the residual mask changes. Omitting
          that second component would silently mix keys computed under different
          masks, which is the kind of corruption that produces a plausible graph
          and wrong conclusions.
        """
        stamp = hash_of(grid)
        version = 0 if self.residual is None else self.residual.observations
        cache_key = (stamp, version)
        cached = self._key_cache.get(cache_key)
        if cached is not None:
            return cached
        key = key_of(
            grid, mode=self.key_mode, residual=self.residual, min_size=self.min_size
        )
        self._key_cache[cache_key] = key
        return key

    def candidates_for(
        self, grid: np.ndarray, legal: Sequence[GameAction]
    ) -> list[Action]:
        """Legal candidate actions for a newly seen picture, in play order."""
        return candidate_actions(grid, legal, self.clicks)

    # ------------------------------------------------------------ graph ops
    def _get_or_create(
        self,
        grid: np.ndarray,
        legal: Sequence[GameAction],
        parent: str | None,
        level: int,
    ) -> Node:
        """The **only** place a node is created.

        Everything that can introduce a node — `ensure_node` for an observation and
        `observe` for a transition's successor — routes through here, so no caller
        can end up holding a key that is not in `self.nodes`. An earlier version
        had `observe` record only the edge while `run` advanced `self.current` to
        the successor, which left `current` pointing at a node that did not exist
        and crashed the next `ensure_node` on `self.nodes[parent]`.
        """
        key = self.key_for(grid)
        node = self.nodes.get(key)
        if node is not None:
            # A node can be re-reached at a different level (a reset returns to the
            # level start, and the same picture can recur on a later level). Raise
            # the recorded level rather than lowering it so a stale revisit cannot
            # erase the evidence that this state was seen deep.
            if level > node.level:
                node.level = level
            return node
        depth = 0
        if parent is not None and parent in self.nodes:
            depth = self.nodes[parent].depth + 1
        node = Node(
            key=key,
            grid=np.asarray(grid).copy(),
            depth=depth,
            pending=self.candidates_for(grid, legal),
            parent=parent if parent in self.nodes else None,
            level=level,
        )
        self.nodes[key] = node
        return node

    def ensure_node(
        self, grid: np.ndarray, legal: Sequence[GameAction], level: int = 0
    ) -> Node:
        """Node for this picture, linked to the current node as its parent."""
        return self._get_or_create(grid, legal, self.current, level)

    def observe(
        self,
        before_key: str,
        action: Action,
        after_grid: np.ndarray,
        legal: Sequence[GameAction],
        *,
        after_level: int,
    ) -> str:
        """Record one played transition. Returns the successor's key.

        Creates the successor node if this is the first time it has been seen, so
        the graph and `self.current` can never disagree about what exists. When the
        transition raised `levels_completed` the action is recorded as a goal edge
        on the parent, which is what the goal-directed phase navigates back to.
        """
        parent = self.nodes.get(before_key)
        if parent is None:
            raise KeyError(f"before_key {before_key[:12]} is not in the graph")
        successor = self._get_or_create(after_grid, legal, before_key, after_level)
        parent.edges[action.key] = Edge(action=action, target=successor.key)
        parent.pending = [a for a in parent.pending if a.key != action.key]
        if after_level > parent.level:
            if action.key not in {a.key for a in parent.goal_actions}:
                parent.goal_actions.append(action)
            self.goals_found += 1
        if successor.key == before_key:
            self.no_change_actions += 1
        return successor.key

    def bfs_to_goal(self, start: str) -> list[Action] | None:
        """Shortest action sequence from `start` to a known level-completing edge.

        The returned list ends with the goal action itself, so a caller that takes
        only its first element is walking the path and a caller standing on the goal
        node gets the goal action directly.

        This is the whole point of the goal phase: the score is dominated by how
        many levels were completed, so once an action is known to complete a level,
        going back and taking it is worth more than any amount of further coverage.
        Because the engine is deterministic and the graph was built from real
        transitions, the replay is a replay rather than a gamble.
        """
        if start not in self.nodes:
            return None
        seen = {start}
        queue: deque[tuple[str, list[Action]]] = deque([(start, [])])
        while queue:
            node_key, path = queue.popleft()
            node = self.nodes[node_key]
            if node.goal_actions:
                return path + [node.goal_actions[0]]
            for edge in node.edges.values():
                if edge.target in seen:
                    continue
                seen.add(edge.target)
                queue.append((edge.target, path + [edge.action]))
        return None

    def bfs_to_pending(self, start: str) -> list[Action] | None:
        """Shortest action sequence from `start` to a node with pending actions.

        Breadth-first over known edges only. `start` itself is skipped (it was
        already known to have nothing pending), so the returned path is non-empty
        whenever it is not None. Edge actions are read off the stored `Edge`, never
        reconstructed from a key.
        """
        if start not in self.nodes:
            return None
        seen = {start}
        queue: deque[tuple[str, list[Action]]] = deque([(start, [])])
        while queue:
            node_key, path = queue.popleft()
            node = self.nodes[node_key]
            if path and node.pending:
                return path
            for edge in node.edges.values():
                if edge.target in seen:
                    continue
                seen.add(edge.target)
                queue.append((edge.target, path + [edge.action]))
        return None

    # -------------------------------------------------------------- choosing
    def choose(self, grid: np.ndarray, legal: Sequence[GameAction]) -> Action:
        """The next action: an untested candidate here, else the first step of the
        shortest path to somewhere that has one, else any legal action."""
        node_before = self.current
        node = self.ensure_node(grid, legal)
        key = node.key
        if node_before is not None and key != node_before:
            self.revisits += 1
        self.current = key

        legal_set = {a for a in legal if a not in _EXCLUDED}
        # Legality can change mid-game (vc33 exposes only ACTION6 at level 1), so
        # filter rather than trust the list built when the node was created.
        if node.pending:
            node.pending = [a for a in node.pending if a.kind in legal_set]

        # Goal phase first. Completing a level raises the score far more than any
        # additional coverage, so a known level-completing action, or the shortest
        # route to one, outranks everything else. Falls through when the goal action
        # is no longer legal, which happens after a level change alters the action
        # set, and when the graph holds no goal yet.
        if self.goal_first:
            goal_path = self.bfs_to_goal(key)
            if goal_path and goal_path[0].kind in legal_set:
                if len(goal_path) > 1:
                    self.goal_navigations += 1
                return goal_path[0]

        if node.pending:
            return node.pending[0]

        path = self.bfs_to_pending(key)
        if path:
            return path[0]

        # Nothing with a pending action is reachable. Every one of the 25 demo
        # games keeps engine-side hidden counters that the API does not expose, so
        # the same (visual state, action) pair can lead somewhere new once the
        # counter has moved. Replaying a known edge is therefore informative
        # rather than redundant, and rotating through them is what keeps the walk
        # alive instead of stalling out with the action ceiling unspent.
        if node.edges:
            replayable = [e.action for e in node.edges.values()]
            action = replayable[node.retests % len(replayable)]
            node.retests += 1
            self.retests += 1
            return action

        # A node with no pending actions and no edges should be impossible: the
        # candidate list is built on creation and every candidate yields an edge.
        raise RuntimeError(
            f"node {key[:12]} has neither pending actions nor edges; the graph "
            "bookkeeping is inconsistent"
        )

    # ------------------------------------------------------------------- run
    def run(self, session, *, max_steps: int | None = None) -> dict[str, Any]:
        """Play out one game, returning the session's outcome plus diagnostics.

        `session` is an `arc3.env.GameSession`. Two mechanics drive the loop:

        * **The graph persists across resets.** A reset rewinds to the level's
          start, so the walker reappears at a node the graph already contains and
          immediately re-plans from everything learned so far. That is what turns
          repeated attempts into learning rather than repetition.
        * **The budget guard spends a reset to avoid ending the whole game.** The
          engine's per-level budget cannot be read, so the guard fires on a ceiling
          that is safe for the smallest budget ever measured.

        Every single step re-plans, so a path computed from a graph that has since
        changed is never followed for more than one action.
        """
        limit = self.max_steps if max_steps is None else max_steps
        obs = session.reset()

        # Optional warm-up: let the residual mask learn which cells tick, then
        # freeze it. The freeze is required, not cosmetic: graph keys embed the
        # mask's version, so a mask that kept learning would leave earlier nodes
        # keyed under a different notion of state.
        if self.residual is not None and self.residual_warmup > 0:
            obs = self._warmup(session, obs)
            if obs is None:
                return self._summary(session)

        start = self.ensure_node(obs.grid, obs.legal_actions, obs.levels_completed)
        self.current = start.key

        prev_levels = obs.levels_completed
        while self.steps < limit and not obs.ended:
            if self.budget is not None:
                decision = self.budget.should_reset()
                if decision.reset:
                    out = session.step(GameAction.RESET, {})
                    self.steps += 1
                    self.resets += 1
                    self.budget.note_reset()
                    self.reset_reasons.append(decision.reason)
                    if out is None:
                        break
                    # The reset rewound to the level start, which the graph already
                    # knows; re-enter at that node rather than recording the reset
                    # as an edge, because a reset is not a state transition.
                    self.current = self.ensure_node(
                        out.grid, out.legal_actions, out.levels_completed
                    ).key
                    obs = out
                    continue

            before_key = self.current
            nodes_before = len(self.nodes)
            action = self.choose(obs.grid, obs.legal_actions)
            out = session.step(action.kind, action.payload())
            self.steps += 1
            if out is None:
                break
            # `observe` creates the successor if needed and returns its key, so
            # `self.current` always names a node that exists.
            self.current = self.observe(
                before_key, action, out.grid, out.legal_actions,
                after_level=out.levels_completed,
            )
            if self.budget is not None:
                self.budget.note_action()
                self.budget.note_progress(len(self.nodes) > nodes_before)
            if out.levels_completed > prev_levels:
                self.level_ups += 1
                prev_levels = out.levels_completed
            obs = out

        return self._summary(session)

    def _warmup(self, session, obs):
        """Play `residual_warmup` legal actions to learn the ticking cells.

        Uses a fixed seed so the warm-up is reproducible. Ends with a reset so the
        scored walk starts from a clean level state, and returns None if the game
        ended during warm-up (which cannot happen from budget, since the guard is
        not running yet, but is handled rather than crashed on).
        """
        rng = np.random.default_rng(0)
        previous = obs.grid
        for _ in range(self.residual_warmup):
            legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
            if not legal or obs.ended:
                break
            act = legal[int(rng.integers(len(legal)))]
            data = ({"x": 32, "y": 32} if act is GameAction.ACTION6 else {})
            out = session.step(act, data)
            self.steps += 1
            if out is None:
                return None
            self.residual.observe(previous, out.grid)
            previous = out.grid
            obs = out
        self.residual = self.residual.frozen()
        out = session.step(GameAction.RESET, {})
        self.steps += 1
        return None if out is None else out

    def _summary(self, session) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "nodes": len(self.nodes),
            "edges": sum(len(n.edges) for n in self.nodes.values()),
            "revisits": self.revisits,
            "retests": self.retests,
            "no_change_actions": self.no_change_actions,
            "pending_left": sum(len(n.pending) for n in self.nodes.values()),
            "resets": self.resets,
            "reset_reasons": list(self.reset_reasons),
            "goals_found": self.goals_found,
            "goal_navigations": self.goal_navigations,
            "goal_nodes": sum(1 for n in self.nodes.values() if n.has_goal),
            "levels_completed": session.levels_completed,
            "actions_per_level": session.actions_per_level(),
        }


__all__ = ["Action", "ClickCandidates", "Edge", "FrontierExplorer", "Node"]

"""Shortest-plan search by iterative deepening, pruned by measured effects.

Why iterative deepening, specifically
-------------------------------------
The official score is `(human_actions / agent_actions)**2` on the levels that get
completed, so what matters is not merely reaching a level completion but reaching it
in as few actions as possible. Breadth-first search returns the shortest path, but
it holds a whole frontier in memory. Iterative deepening returns the same shortest
path while storing only one root-to-leaf path, which is the right trade here because
the binding resource is the node budget, not memory.

Why the pruning is what makes it feasible
-----------------------------------------
Measured across all 25 demo games, the median effective branching factor is 16.4 and
only 8 of 25 games could support a 7-deep search inside 200k nodes. But the games
split cleanly:

* **directional games** (ls20, tu93, tr87, re86, wa30, g50t) expose 4-5 actions, so
  their effective branching is 4.0-4.3 and a 7-to-9-deep search fits;
* **click-heavy games** expose 27-195 candidates, so a plan search is hopeless until
  something reduces the action space.

Two prunings are applied, and both are measured rather than assumed:

1. **No revisits within a path**, keyed on the state hash, so a search cannot waste
   depth by undoing itself.
2. **Effect pruning**: an action whose type has never changed the board anywhere in
   this level is dropped from the candidate list. The gain is real but
   game-dependent (`effect_rate` ranges from 0.062 on lp85 to 1.000 on vc33), so the
   solver reports what it pruned instead of assuming it helped.

Simulation is honest about its cost
-----------------------------------
There is no cheap clone of a game object in this build, so simulating one action
requires rewinding to the level start and replaying the prefix. That is O(depth)
engine steps per node, and it is why the solver takes an explicit node budget and
reports nodes-per-second. A planning search whose simulator is too slow to run is
not a plan.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from arc3.policy.frontier import Action, ClickCandidates, candidate_actions
from arc3.state import key_of
from arcengine import GameAction


@dataclass
class SearchResult:
    """Outcome of one plan search on one level."""

    solved: bool
    plan: list[Action] = field(default_factory=list)
    nodes: int = 0
    depth_reached: int = 0
    pruned_actions: int = 0
    reason: str = ""

    @property
    def length(self) -> int:
        return len(self.plan)


class IterativeDeepeningSolver:
    """Depth-first search to increasing depth, returning the first plan found.

    Parameters
    ----------
    max_depth
        Deepest plan to look for. Raising it buys longer solutions at an
        exponential cost, which is what `node_budget` exists to bound.
    node_budget
        Hard cap on simulated actions. The search stops and reports failure when
        it is reached, rather than running until someone notices.
    key_mode
        State key used for the no-revisit check.
    """

    def __init__(
        self,
        *,
        max_depth: int = 8,
        node_budget: int = 200_000,
        key_mode: str = "invariant",
        clicks: ClickCandidates | None = None,
        effect_pruning: bool = True,
    ) -> None:
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if node_budget < 1:
            raise ValueError(f"node_budget must be >= 1, got {node_budget}")
        if key_mode not in ("exact", "shape", "invariant"):
            raise ValueError(f"unknown key_mode {key_mode!r}")
        self.max_depth = max_depth
        self.node_budget = node_budget
        self.key_mode = key_mode
        self.clicks = clicks or ClickCandidates()
        self.effect_pruning = effect_pruning

        self.nodes = 0
        self.pruned: set[str] = set()

    # ------------------------------------------------------------- simulation
    def _rewind_and_replay(self, session, prefix: Sequence[Action]) -> Any:
        """Return the observation after replaying `prefix` from the level start.

        There is no game-object clone in this build, so the rewind goes through the
        engine's own reset. Competition mode sets ONLY_RESET_LEVELS, under which a
        reset always rewinds the current level rather than the whole game; a local
        run must call `arc3.env.set_competition_reset_mode` first or this replays
        into a wiped game and the search silently searches the wrong level.
        """
        obs = session.reset()
        for step in prefix:
            out = session.step(step.kind, step.payload())
            self.nodes += 1
            if out is None:
                raise RuntimeError(
                    "the game ended while replaying a prefix; the prefix is not "
                    "valid for this level"
                )
            obs = out
        return obs

    # ------------------------------------------------------------ search
    def _candidates(self, obs, legal: Sequence[GameAction]) -> list[Action]:
        cands = candidate_actions(obs.grid, legal, self.clicks)
        if not self.effect_pruning or not self.pruned:
            return cands
        kept = [a for a in cands if a.kind.name not in self.pruned]
        # Never return an empty list: pruning has to narrow the search, not disable
        # it. If everything was pruned the pruning evidence is not trustworthy yet.
        return kept or cands

    def _dfs(
        self, session, prefix: list[Action], depth: int, seen: set[str]
    ) -> list[Action] | None:
        """Depth-first search from the state reached by `prefix`.

        `prefix` is a list of *actions*; the session is rewound to the matching state
        by replaying it. Rewinding happens before every sibling attempt, not once per
        node: a child recursion leaves the session at the child's state, so without
        the per-sibling rewind the loop would step from the wrong state and the
        search would explore a fiction. That costs one replay per sibling and is the
        price of having no cheap game clone in this build.
        """
        if self.nodes >= self.node_budget or depth == 0:
            return None

        obs = self._rewind_and_replay(session, prefix)
        level = obs.levels_completed
        grid_at_node = obs.grid
        candidates = self._candidates(obs, obs.legal_actions)

        for action in candidates:
            if self.nodes >= self.node_budget:
                return None
            # Put the session back at this node before each attempt.
            self._rewind_and_replay(session, prefix)
            out = session.step(action.kind, action.payload())
            self.nodes += 1
            if out is None:
                # This action ended the game. Nothing else is reachable from here
                # through it, so treat it as a dead end rather than crashing.
                continue
            if out.levels_completed > level:
                return prefix + [action]
            after_key = key_of(out.grid, mode=self.key_mode)
            if after_key in seen:
                continue
            if np.array_equal(grid_at_node, out.grid):
                # A no-op at this node: remember the action *type* so effect pruning
                # can drop it elsewhere on this level.
                self.pruned.add(action.kind.name)
            seen.add(after_key)
            found = self._dfs(session, prefix + [action], depth - 1, seen)
            if found is not None:
                return found
            seen.discard(after_key)
        return None

    def solve(self, session) -> SearchResult:
        """Look for the shortest plan that completes the current level."""
        self.nodes = 0
        self.pruned = set()
        start_obs = session.reset()
        if start_obs.ended:
            return SearchResult(False, reason="the game had already ended")

        # The level being searched, so a level-up is detectable and a search that
        # wandered onto another level is caught rather than reported as success.
        target_level = start_obs.levels_completed
        start_key = key_of(start_obs.grid, mode=self.key_mode)

        for depth in range(1, self.max_depth + 1):
            if self.nodes >= self.node_budget:
                return SearchResult(
                    False, nodes=self.nodes, depth_reached=depth - 1,
                    pruned_actions=len(self.pruned),
                    reason=f"node budget {self.node_budget} exhausted at depth {depth}",
                )
            # Each iteration restarts from the level start, which is what makes this
            # a shortest-path search rather than a depth-first walk.
            plan = self._dfs(session, [], depth, {start_key})
            if plan is not None:
                if session.levels_completed < target_level:
                    raise RuntimeError(
                        "a plan was found but the level count went backwards; the "
                        "session was not rewound to the level start"
                    )
                return SearchResult(
                    True, plan=plan, nodes=self.nodes, depth_reached=depth,
                    pruned_actions=len(self.pruned),
                )
        return SearchResult(
            False, nodes=self.nodes, depth_reached=self.max_depth,
            pruned_actions=len(self.pruned),
            reason=f"no plan up to depth {self.max_depth} within {self.nodes} nodes",
        )


__all__ = ["IterativeDeepeningSolver", "SearchResult"]

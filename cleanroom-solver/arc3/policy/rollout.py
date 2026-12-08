"""Depth-capable exploration: random rollouts over the collapsed candidate set.

Why this module exists, stated as the measured reason
----------------------------------------------------
`FrontierExplorer` plays each state's untried candidates once, which makes it a
breadth-first sweep over states. The levels need solutions of length 7 to 233
actions, so at a branching factor near 20 a breadth-first sweep would have to visit
~20^7 states to reach depth 7 — and the measurement agreed: across six games, two
seeds and four arms, **zero** level-completing transitions were found by any
graph-search arm, while a uniform-random walk stumbled onto one.

Two things were wrong, and this module fixes both:

1. **Depth.** A rollout takes a fixed number of random steps rather than one
   untried step, so it reaches deep states cheaply instead of exhausting breadth.
2. **Action prior.** ACTION6 addresses 4096 cells. Measured on vc33, 100 of 150
   uniform random clicks produced *no new frame at all* — two thirds of the budget
   spent on nothing. Sampling instead from one target per connected region (about
   20 candidates) is the same reduction that `ClickCandidates` already provides for
   the graph search, now applied to the rollout.

What this module deliberately is not
------------------------------------
It is not a solver and it makes no claim to be. It is the *data gatherer* and the
*plan executor*: it produces trajectories that expose which actions change what,
and it can replay a known action sequence exactly. The inference of a level's
mechanism is a separate, sparse-LLM step; a search this cheap is not expected to
find long solutions on its own, and the benchmark is written to report that honestly
rather than to hide it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from arc3.policy.budget import BudgetGuard
from arc3.policy.frontier import Action, ClickCandidates, candidate_actions
from arcengine import GameAction


@dataclass
class Solution:
    """A recorded action sequence that completed a level."""

    level_before: int
    actions: list[Action] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.actions)


class RolloutExplorer:
    """Random rollouts that reach depth, with resets between attempts.

    Parameters
    ----------
    horizon
        Actions per attempt. This is the depth dial: too small and long solutions
        are unreachable, too large and each failed attempt costs more when resets
        are the only way back.
    restarts
        Maximum number of attempts. Each attempt is charged one action for the
        reset, so the total cost of failure is `restarts * (horizon + 1)`; that
        number is reported so the cost of a policy can never be mistaken for free.
    guard
        Optional `BudgetGuard`. Strongly recommended: the engine ends the whole
        game when a level's budget is exceeded, and a rollout of length `horizon`
        can exceed a tight budget such as lp85's 13.
    """

    def __init__(
        self,
        *,
        horizon: int = 12,
        restarts: int = 20,
        seed: int = 0,
        clicks: ClickCandidates | None = None,
        guard: BudgetGuard | None = None,
        max_steps: int = 20_000,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if restarts < 1:
            raise ValueError(f"restarts must be >= 1, got {restarts}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.horizon = horizon
        self.restarts = restarts
        self.seed = seed
        self.clicks = clicks or ClickCandidates()
        self.guard = guard
        self.max_steps = max_steps

        self.steps = 0
        self.attempts = 0
        self.resets = 0
        self.solutions: list[Solution] = []
        self.action_effect: dict[str, int] = {}
        self.action_tries: dict[str, int] = {}

    # ------------------------------------------------------------------ run
    def run(self, session, *, max_steps: int | None = None) -> dict[str, Any]:
        """Play out one game: repeated rollouts, resetting between attempts."""
        limit = self.max_steps if max_steps is None else max_steps
        rng = np.random.default_rng(self.seed)
        obs = session.reset()
        attempt: list[Action] = []
        attempt_level = obs.levels_completed
        attempts_used = 0
        # Actions played since the last reset or level change. The engine performs a
        # **full** reset whenever its own action count is zero, so resetting twice
        # in a row wipes every completed level; this counter is what prevents that.
        since_rewind = 0

        while self.steps < limit and not obs.ended:
            # Enter an attempt: either we are at the start of one, or the guard
            # wants a rewind, or the horizon is spent.
            need_restart = (
                not attempt
                or len(attempt) >= self.horizon
                or (self.guard is not None and self.guard.should_reset().reset)
            )
            if need_restart:
                if attempts_used >= self.restarts:
                    break
                if since_rewind > 0:
                    out = session.step(GameAction.RESET, {})
                    self.steps += 1
                    self.resets += 1
                    if self.guard is not None:
                        self.guard.note_reset()
                    if out is None:
                        break
                    obs = out
                since_rewind = 0
                attempts_used += 1
                self.attempts += 1
                attempt = []
                attempt_level = obs.levels_completed

            candidates = candidate_actions(obs.grid, obs.legal_actions, self.clicks)
            action = candidates[int(rng.integers(len(candidates)))]
            key = self._effect_key(action)
            self.action_tries[key] = self.action_tries.get(key, 0) + 1

            before = obs.grid
            out = session.step(action.kind, action.payload())
            self.steps += 1
            since_rewind += 1
            if self.guard is not None:
                self.guard.note_action()
            if out is None:
                break
            changed = not np.array_equal(before, out.grid)
            if changed:
                self.action_effect[key] = self.action_effect.get(key, 0) + 1
            attempt.append(action)

            if out.levels_completed > attempt_level:
                self.solutions.append(Solution(attempt_level, list(attempt)))
                attempt = []
                attempt_level = out.levels_completed
                # A level change also zeroes the engine's action count, so the next
                # reset would be a full reset; treat it as already rewound.
                since_rewind = 0
                if self.guard is not None:
                    self.guard.note_progress(True)
            elif self.guard is not None:
                self.guard.note_progress(changed)
            obs = out

        return {
            "steps": self.steps,
            "attempts": self.attempts,
            "resets": self.resets,
            "solutions": len(self.solutions),
            "levels_completed": session.levels_completed,
            "n_levels": session.n_levels,
            "actions_per_level": session.actions_per_level(),
            "action_effect": dict(self.action_effect),
            "action_tries": dict(self.action_tries),
        }

    @staticmethod
    def _effect_key(action: Action) -> str:
        """A coarse, transferable label for an action.

        Clicks are labelled by stem only, not by coordinate: the question this
        dictionary answers is "which kinds of action do anything at all", and a
        per-coordinate key would be 4096 near-empty counters instead of a table
        that can be reasoned about. Non-click actions keep their name.
        """
        return action.kind.name

    def change_rate(self, action_name: str) -> float:
        """Fraction of attempts at `action_name` that changed the board.

        Returns 0.0 when the action was never tried, which reads as "no evidence"
        rather than raising: the caller is building a picture, not validating input.
        """
        tries = self.action_tries.get(action_name, 0)
        if tries == 0:
            return 0.0
        return self.action_effect.get(action_name, 0) / tries


__all__ = ["RolloutExplorer", "Solution", "candidate_actions"]

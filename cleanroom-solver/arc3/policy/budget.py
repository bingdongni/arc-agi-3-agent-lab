"""Action-budget guarding, and the reset contract that makes it possible.

The mechanism, read out of `arcengine/base_game.py` rather than inferred:

    def _set_action(self, action_input):            # :269
        if action_input.id != GameAction.RESET:
            self._action_count += 1                 # RESET does not count

    def level_reset(self):                          # :326
        self._levels[i] = self._clean_levels[i].clone()
        self.set_level(self._current_level_index)

    def set_level(self, index):                     # :148
        self._current_level_index = index
        self._action_count = 0                      # budget fully restored

and each game calls `self.lose()` from its own `step` once
`self._action_count >= self._max_actions` (e.g. vc33 sets `_max_actions` from the
level's `StepCounter`, measured per level at 13..1024).

So, exactly:

* every level grants a fresh budget of `StepCounter` actions,
* **exceeding it ends the entire game**, not just the level,
* `RESET` is free engine-side, restores the budget to zero, and rewinds to the
  level's start,
* `RESET` costs exactly one action **on the scorecard**, and the official score
  charges every action taken between one level completion and the next.

The resulting objective is therefore

    minimise, over levels k = 1..m, the count of (actions + resets) spent between
    completing level k-1 and completing level k,

because that difference is precisely the per-level `actions_taken` the scorer
divides by, squared.

Because the budget is not exposed through the API (the counter is rendered by the
game but does not appear in the observation: measured across 40 frames, no cell
changed on every step), the guard cannot read it. It therefore resets on a
schedule chosen to be safe for the **smallest budget we have measured** (13), and
additionally on a stall, which is when further actions were unlikely to help.
"""
from __future__ import annotations

from dataclasses import dataclass


# Smallest per-level StepCounter seen across the games whose level data exposes it
# (lp85 level 1 = 13). The guard stays strictly below this so that even the
# tightest level cannot be blown before the first scheduled reset.
MIN_OBSERVED_BUDGET = 13


@dataclass
class BudgetDecision:
    """Why the guard wants to act, so the driver can log and ablate it."""

    reset: bool
    reason: str = ""


class BudgetGuard:
    """Decides when to spend a `RESET` to avoid ending the whole game.

    Parameters
    ----------
    reset_every
        Reset once this many actions have been played since the last reset. The
        default is one below the smallest budget ever measured, so no game can be
        lost to the budget before the first reset fires.
    stall_after
        Also reset when the explorer has reported no progress for this many
        actions. A stalled explorer is burning budget without information, so
        rewinding is strictly better than continuing.
    """

    def __init__(
        self,
        *,
        reset_every: int = MIN_OBSERVED_BUDGET - 1,
        max_reset_every: int | None = None,
        stall_after: int | None = None,
        enabled: bool = True,
    ) -> None:
        if reset_every < 1:
            raise ValueError(f"reset_every must be >= 1, got {reset_every}")
        if max_reset_every is not None and max_reset_every < reset_every:
            raise ValueError(
                f"max_reset_every ({max_reset_every}) must be >= reset_every "
                f"({reset_every})"
            )
        if stall_after is not None and stall_after < 1:
            raise ValueError(f"stall_after must be >= 1 or None, got {stall_after}")
        self.reset_every = reset_every
        # Ceiling for the adaptive raise below. None means uncapped, which is safe
        # by the same argument: we never plan to exceed a count we have survived.
        self.max_reset_every = max_reset_every
        self.stall_after = stall_after
        self.enabled = enabled
        self.since_reset = 0
        self.resets = 0
        self.stall_streak = 0
        # Longest run survived since the last reset. Every action that does not end
        # the game proves the budget is strictly greater than this count, so the
        # ceiling can be raised towards the true budget instead of staying at the
        # worst case forever. This is the difference between resetting every 12
        # actions on a 200-action level and resetting only when actually necessary.
        self.survived_max = 0

    def note_action(self) -> None:
        """Record that one action was played and did not end the game.

        Deliberately does **not** raise `survived_max`. An earlier version did, and
        the consequence was that the ceiling always tracked one step ahead of
        `since_reset` (`ceiling = survived_max + 1 = since_reset + 1`), so
        `since_reset >= ceiling` was never true and the ceiling trigger never fired —
        the guard silently degraded to stall-only. Survival evidence is committed at
        the end of an attempt, in `note_reset`, which keeps the ceiling fixed for the
        duration of an attempt and growing only across attempts.
        """
        self.since_reset += 1

    def note_progress(self, progressed: bool) -> None:
        """Record whether the last action produced anything new.

        `progressed` is supplied by the explorer (a new node or a newly retired
        candidate) rather than guessed here, so the guard's notion of "stalled"
        is the same as the learner's notion of "learned nothing".
        """
        self.stall_streak = 0 if progressed else self.stall_streak + 1

    def note_reset(self) -> None:
        """Close out the current attempt, committing its survival evidence.

        The attempt survived `since_reset` actions, which proves the engine's budget
        strictly exceeds that count, so the ceiling may rise to `since_reset + 1` for
        the next attempt. `survived_max` is monotonically non-decreasing: evidence
        about the game's budget does not expire.
        """
        self.survived_max = max(self.survived_max, self.since_reset)
        self.since_reset = 0
        self.stall_streak = 0
        self.resets += 1

    def ceiling(self) -> int:
        """Current reset threshold: the configured floor, raised by what we survived.

        Safe by construction — surviving N actions proves the budget exceeds N, so
        planning to run to N+1 cannot be the run that blows it.
        """
        raised = max(self.reset_every, self.survived_max + 1)
        if self.max_reset_every is not None:
            raised = min(raised, self.max_reset_every)
        return raised

    def should_reset(self) -> BudgetDecision:
        if not self.enabled:
            return BudgetDecision(False, "disabled")
        # Never reset with zero actions played since the last reset or level change.
        # The engine's `handle_reset` performs a **full** reset (wiping every
        # completed level, not just the current one) whenever its own action count
        # is zero, so an immediate second reset destroys progress. Measured
        # consequence before this guard existed: a rollout recorded one solution and
        # still finished the game with zero levels completed.
        if self.since_reset == 0:
            return BudgetDecision(False, "no actions played since the last reset")
        ceiling = self.ceiling()
        if self.since_reset >= ceiling:
            return BudgetDecision(
                True,
                f"{self.since_reset} actions since the last reset reached the "
                f"ceiling {ceiling} (floor {self.reset_every}, longest survived "
                f"{self.survived_max})",
            )
        if self.stall_after is not None and self.stall_streak >= self.stall_after:
            return BudgetDecision(
                True,
                f"no progress for {self.stall_streak} actions; rewinding is "
                "cheaper than spending more budget on a stuck state",
            )
        return BudgetDecision(False)

    def headroom(self) -> int:
        """Actions still available before the scheduled reset fires."""
        return max(0, self.ceiling() - self.since_reset)


__all__ = ["MIN_OBSERVED_BUDGET", "BudgetDecision", "BudgetGuard"]

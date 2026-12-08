"""Exact replication of the ARC-AGI-3 official scoring.

Every constant and both min() placements below were read out of the installed
`arc_agi` package rather than taken from documentation:

    arc_agi/scorecard.py, EnvironmentScoreCalculator.add_level
        if completed:
            if actions_taken > 0:
                score = ((baseline_actions / actions_taken) ** 2) * 100
                score = min(score, 115.0)          # <- cap AFTER squaring
            else:
                score = 0.0
            ...
        else:
            # Not completed, append 0
            self.level_indices.append(level_index)
            self.level_scores.append(0.0)

    arc_agi/scorecard.py, EnvironmentScorecard._calculate_score
        for i in range(len(self.level_scores)):
            weight = self.level_indices[i]
            total_score += self.level_scores[i] * weight
            total_weights += weight
            if self.level_scores[i] > 0:
                max_weights += weight
        score = total_score / total_weights
        max_score = max_weights / total_weights * 100
        score = min(score, max_score)

    arc_agi/scorecard.py (call site)
        for level_idx, baseline in enumerate(env_info.baseline_actions):
            ...
            calculator.add_level(level_index=level_idx + 1, ...)

Three consequences that decide strategy, and that are easy to get wrong:

1. The cap is applied to the *squared* ratio: `min(115, (h/a)**2 * 100)`, so the
   maximum per level is 1.15, not 1.15**2 = 1.3225. The cap binds as soon as
   `a <= 0.9325 * h`, i.e. about 6.75% better than the human baseline.
2. The call site iterates over every entry of `baseline_actions`, so levels that
   were never completed are still appended with score 0.0 and still contribute to
   `total_weights`. The completion cap therefore has the *full* n in its
   denominator: `sum_{l<=k} l / sum_{l<=n} l`.
3. `max_weights` sums the weights of levels whose score is > 0, not levels flagged
   completed. These agree whenever a completed level took at least one action;
   they diverge only when a level is marked completed with zero actions, which is
   reproduced faithfully here rather than normalised away.

All public functions are pure: no global state, no I/O, no mutation of inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

# Read from arc_agi/scorecard.py:171 (`score = min(score, 115.0)`); the package
# works on a 0..100 scale, so the per-level ceiling is 115 points = 1.15.
PER_LEVEL_CAP = 115.0


def level_score(baseline_actions: int, agent_actions: int) -> float:
    """Official single-level score on the package's 0..100 scale.

    `min(115, (baseline/agent)**2 * 100)` when `agent_actions > 0`, else 0.0.

    The zero-action branch mirrors `arc_agi`'s own guard: a level recorded as
    completed with no actions scores 0.0 rather than raising. Keeping the branch
    means our numbers stay identical to the leaderboard's on degenerate input
    instead of silently diverging.
    """
    if agent_actions <= 0:
        return 0.0
    return min(PER_LEVEL_CAP, (baseline_actions / agent_actions) ** 2 * 100.0)


def completion_cap(n_levels: int, completed_levels: int) -> float:
    """Score ceiling when the first `completed_levels` of `n_levels` are cleared.

    Both are 1-based weight sums; the denominator spans all n levels (see the
    call site note above). Returned on the 0..100 scale.
    """
    if n_levels <= 0:
        return 0.0
    total = n_levels * (n_levels + 1) / 2.0
    done = max(0, min(completed_levels, n_levels))
    return (done * (done + 1) / 2.0) / total * 100.0


def game_score(
    baseline_actions: Sequence[int],
    agent_actions: Sequence[int],
    *,
    completed_levels: int,
) -> float:
    """Official per-game score on the 0..100 scale.

    `baseline_actions` is the human baseline for every level of the game (length
    n). `agent_actions` holds what we spent per level; it may be shorter than
    `baseline_actions` when we stopped early, in which case the remaining levels
    are treated exactly as the package does — recorded, scored 0.0, and counted
    in `total_weights`.

    Raises ValueError on a negative count or an agent list longer than the
    baseline list, because either indicates a caller bug that would otherwise
    produce a plausible-looking but wrong number.
    """
    n = len(baseline_actions)
    if n == 0:
        return 0.0
    if completed_levels < 0:
        raise ValueError(f"completed_levels must be >= 0, got {completed_levels}")
    if len(agent_actions) > n:
        raise ValueError(
            f"agent_actions has {len(agent_actions)} entries but the game has "
            f"{n} levels; per-level accounting would be ambiguous"
        )
    if any(a < 0 for a in agent_actions):
        raise ValueError("agent_actions must be non-negative")

    total_score = 0.0
    total_weights = 0.0
    max_weights = 0.0
    for idx in range(n):
        weight = float(idx + 1)  # 1-based level index, exactly as the package
        spent = agent_actions[idx] if idx < len(agent_actions) else 0
        # A level counts as completed when it is inside the recorded range. The
        # package additionally ORs in the whole-game WIN flag; we take the
        # explicit count so the function stays pure and testable.
        done = idx < completed_levels
        score = level_score(baseline_actions[idx], spent) if done else 0.0
        total_score += score * weight
        total_weights += weight
        if score > 0:
            max_weights += weight

    if total_weights <= 0:
        return 0.0
    return min(total_score / total_weights, max_weights / total_weights * 100.0)


@dataclass(frozen=True)
class GameResult:
    """One game's outcome, in the units the scorer needs."""

    game_id: str
    baseline_actions: tuple[int, ...]
    agent_actions: tuple[int, ...]
    completed_levels: int

    def score(self) -> float:
        return game_score(
            self.baseline_actions, self.agent_actions,
            completed_levels=self.completed_levels,
        )


def aggregate(results: Iterable[GameResult]) -> float:
    """Total score = arithmetic mean of the per-game scores, 0..100.

    Returns 0.0 for an empty input rather than raising: a run with no results
    should read as zero, not crash a report.
    """
    rows = list(results)
    if not rows:
        return 0.0
    return sum(r.score() for r in rows) / len(rows)


def actions_to_cap(baseline_actions: int) -> float:
    """Smallest action count that still reaches the 1.15 per-level cap.

    Solving `(h/a)**2 * 100 >= 115` gives `a <= h * sqrt(100/115)`. Returned as a
    float so callers can compare directly; used by budget planning, never by the
    scorer itself.
    """
    return baseline_actions * (100.0 / PER_LEVEL_CAP) ** 0.5


__all__ = [
    "PER_LEVEL_CAP",
    "GameResult",
    "actions_to_cap",
    "aggregate",
    "completion_cap",
    "game_score",
    "level_score",
]

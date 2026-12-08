"""Tests for arc3.scoring.

Two independent kinds of check, deliberately:

* **Hand-derived constants.** The expected numbers are computed from the formula
  by hand (e.g. ft09 clearing 4 of 6 levels at human parity is 10/21 = 47.619).
  These catch a wrong formula.
* **Parity with the installed package.** If `arc_agi` is importable, the same
  level inputs are pushed through `EnvironmentScoreCalculator` and the two level
  scores are compared exactly. This catches a formula that is right in spirit but
  differs in a constant or a rounding step.

Run:  python -m pytest tests/test_scoring.py -q      (or run this file directly)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.scoring import (  # noqa: E402
    PER_LEVEL_CAP,
    GameResult,
    actions_to_cap,
    aggregate,
    completion_cap,
    game_score,
    level_score,
)

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def near(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


# --------------------------------------------------------------- level_score
def test_level_score_matches_the_published_formula() -> None:
    check("at human parity -> 100", near(level_score(10, 10), 100.0),
          str(level_score(10, 10)))
    check("twice the human count -> 25 (squared, not linear)",
          near(level_score(10, 20), 25.0), str(level_score(10, 20)))
    check("the 5x cutoff case -> 4", near(level_score(10, 50), 4.0),
          str(level_score(10, 50)))
    check("three times the human count -> 11.11",
          near(level_score(9, 27), 100.0 / 9), str(level_score(9, 27)))


def test_cap_is_applied_after_squaring_not_before() -> None:
    """The distinction that decides whether the ceiling is 1.15 or 1.3225.

    arc_agi/scorecard.py:170-171 squares first, then caps at 115. Capping the
    ratio first would give 1.15**2 = 1.3225 and would let an agent bank extra
    score, so this is pinned explicitly.
    """
    half = level_score(10, 5)
    check("a = h/2 -> 115, i.e. the cap", near(half, PER_LEVEL_CAP), str(half))
    check("cap is 115, not 115**2", near(half, 115.0))
    check("never exceeds 115 for a very fast clear",
          near(level_score(1000, 1), 115.0), str(level_score(1000, 1)))
    # The cap binds exactly when (h/a)^2 >= 1.15.
    boundary = actions_to_cap(100)
    check("actions_to_cap solves (h/a)^2 = 1.15",
          near(level_score(100, math.floor(boundary)), 115.0), str(boundary))
    check("one action slower than the boundary falls below the cap",
          level_score(100, math.ceil(boundary) + 1) < 115.0)


def test_degenerate_level_inputs() -> None:
    check("zero agent actions -> 0.0 (package guard, not an exception)",
          near(level_score(10, 0), 0.0))
    check("negative agent actions -> 0.0", near(level_score(10, -3), 0.0))
    check("zero baseline with actions -> 0.0", near(level_score(0, 5), 0.0))


# ----------------------------------------------------------- completion_cap
def test_completion_cap_uses_all_levels_in_the_denominator() -> None:
    """The call site iterates every entry of baseline_actions, so levels that
    were never reached still occupy the denominator."""
    check("n=7, k=3 -> 6/28", near(completion_cap(7, 3), 6 / 28 * 100))
    check("n=7, k=6 -> 21/28", near(completion_cap(7, 6), 21 / 28 * 100))
    check("n=7, k=7 -> 100", near(completion_cap(7, 7), 100.0))
    check("n=6, k=4 -> 10/21 = 47.62", near(completion_cap(6, 4), 10 / 21 * 100))
    check("k=0 -> 0", near(completion_cap(6, 0), 0.0))
    check("n=0 -> 0", near(completion_cap(0, 0), 0.0))
    check("k > n is clamped", near(completion_cap(6, 99), 100.0))


def test_completion_cap_is_convex_in_depth() -> None:
    """The reason this competition is a depth game: each successive level buys
    more than the previous one."""
    steps = [completion_cap(7, k) for k in range(8)]
    gains = [steps[i + 1] - steps[i] for i in range(7)]
    check("marginal gain strictly increases with depth",
          all(gains[i] < gains[i + 1] for i in range(len(gains) - 1)), str(gains))
    check("the last level of a 7-level game is worth far more than the first",
          gains[-1] > 5 * gains[0], f"first={gains[0]:.2f} last={gains[-1]:.2f}")


# --------------------------------------------------------------- game_score
def test_game_score_reproduces_the_known_data_point() -> None:
    """ft09 is a 6-level game. Clearing 4 levels at exactly human parity is
    10/21 = 47.619, which the community measured as 47.62."""
    baseline = [43, 12, 23, 28, 65, 37]
    spent = list(baseline[:4]) + [0, 0]
    got = game_score(baseline, spent, completed_levels=4)
    check("ft09 clear 4/6 at parity -> 47.619", near(got, 10 / 21 * 100, 1e-6),
          f"{got:.3f}")


def test_game_score_full_clear_at_parity_is_hundred() -> None:
    baseline = [7, 18, 44, 61, 131, 34, 152]
    got = game_score(baseline, list(baseline), completed_levels=7)
    check("vc33 clear 7/7 at parity -> 100", near(got, 100.0), f"{got:.6f}")


def test_game_score_is_capped_by_completion() -> None:
    """Super-human efficiency on the levels reached cannot beat the cap."""
    baseline = [43, 12, 23, 28, 65, 37]
    spent = [1, 1, 1, 1, 0, 0]  # absurdly fast on four levels
    got = game_score(baseline, spent, completed_levels=4)
    check("capped at 10/21 * 100 even at 115 per level",
          near(got, 10 / 21 * 100), f"{got:.4f}")


def test_game_score_short_agent_list_matches_the_packages_behaviour() -> None:
    """Stopping early leaves the remaining levels recorded at zero and still in
    the denominator, so the cap is unchanged by the shorter list."""
    baseline = [10, 10, 10, 10]
    full = game_score(baseline, [10, 0, 0, 0], completed_levels=1)
    short = game_score(baseline, [10], completed_levels=1)
    check("a shorter list scores the same", near(full, short),
          f"{full} vs {short}")
    check("value is 1/10 of the weight -> 10.0", near(full, 10.0), str(full))


def test_game_score_rejects_caller_bugs() -> None:
    for bad, label in (
        (([10, 10], [1, 1, 1]), "agent list longer than the game"),
        (([10, 10], [-1, 1]), "negative action count"),
    ):
        try:
            game_score(bad[0], bad[1], completed_levels=1)
            check(f"raises on {label}", False, "no exception")
        except ValueError:
            check(f"raises on {label}", True)
    try:
        game_score([10], [1], completed_levels=-1)
        check("raises on negative completed_levels", False)
    except ValueError:
        check("raises on negative completed_levels", True)
    check("empty game -> 0.0", near(game_score([], [], completed_levels=0), 0.0))


def test_aggregate_and_gameresult() -> None:
    # A 2-level game, level 1 cleared at exactly human parity, level 2 untouched.
    # Weights are 1 and 2 (total 3); only level 1 scores, so the raw mean is
    # 100/3 and the completion cap is also 1/3 * 100 -> 33.333.
    r1 = GameResult("a", (10, 10), (10, 0), 1)
    r2 = GameResult("b", (10, 10), (10, 10), 2)
    check("GameResult delegates to game_score", near(r1.score(), 100 / 3),
          str(r1.score()))
    check("full clear -> 100", near(r2.score(), 100.0), str(r2.score()))
    check("aggregate is the mean of 33.333 and 100",
          near(aggregate([r1, r2]), (100 / 3 + 100) / 2),
          str(aggregate([r1, r2])))
    check("empty aggregate -> 0.0", near(aggregate([]), 0.0))


# ---------------------------------------------------- parity with the package
def test_level_score_parity_with_arc_agi() -> None:
    """Push identical inputs through the installed package and compare."""
    try:
        from arc_agi.scorecard import EnvironmentScoreCalculator
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[skip] arc_agi not importable: {exc!r}")
        return

    mismatches = 0
    cases = [(43, 43), (43, 86), (43, 215), (12, 6), (100, 1), (7, 7), (0, 5)]
    for baseline, taken in cases:
        calc = EnvironmentScoreCalculator(id="parity")
        calc.add_level(
            level_index=1, completed=True,
            actions_taken=taken, baseline_actions=baseline,
        )
        mine = level_score(baseline, taken)
        theirs = calc.level_scores[0]
        if not near(mine, theirs):
            mismatches += 1
            print(f"       mismatch b={baseline} a={taken}: mine={mine} pkg={theirs}")
    check(f"level_score agrees with the package on {len(cases)} cases",
          mismatches == 0, f"{mismatches} mismatches")


def test_completion_cap_parity_by_full_enumeration() -> None:
    """For every n in 1..12 and every k in 0..n, our cap must equal the
    package's `max_weights / total_weights * 100` computed from its own bookkeeping."""
    try:
        from arc_agi.scorecard import EnvironmentScoreCalculator
    except Exception as exc:  # pragma: no cover
        print(f"[skip] arc_agi not importable: {exc!r}")
        return

    bad = []
    for n in range(1, 13):
        for k in range(0, n + 1):
            calc = EnvironmentScoreCalculator(id="cap")
            for idx in range(n):
                calc.add_level(
                    level_index=idx + 1, completed=idx < k,
                    actions_taken=10, baseline_actions=10,
                )
            total_w = float(sum(calc.level_indices))
            max_w = float(sum(w for w, s in zip(calc.level_indices, calc.level_scores) if s > 0))
            theirs = max_w / total_w * 100.0
            mine = completion_cap(n, k)
            if not near(mine, theirs):
                bad.append((n, k, mine, theirs))
    check(f"completion_cap agrees with the package on {sum(range(2, 14))} (n,k) pairs",
          not bad, str(bad[:4]))


def test_game_score_parity_on_randomised_runs() -> None:
    """End-to-end: replay the package's own aggregation loop over randomised
    level outcomes and compare against game_score."""
    try:
        from arc_agi.scorecard import EnvironmentScoreCalculator
    except Exception as exc:  # pragma: no cover
        print(f"[skip] arc_agi not importable: {exc!r}")
        return

    import random

    rng = random.Random(20260919)
    bad = []
    for _ in range(300):
        n = rng.randint(1, 10)
        baseline = [rng.randint(1, 200) for _ in range(n)]
        k = rng.randint(0, n)
        spent = [rng.randint(1, 5 * baseline[i]) for i in range(k)]
        calc = EnvironmentScoreCalculator(id="e2e")
        for idx in range(n):
            calc.add_level(
                level_index=idx + 1,
                completed=idx < k,
                actions_taken=(spent[idx] if idx < k else 0),
                baseline_actions=baseline[idx],
            )
        total_w = float(sum(calc.level_indices))
        total_s = float(sum(s * w for s, w in zip(calc.level_scores, calc.level_indices)))
        max_w = float(sum(w for w, s in zip(calc.level_indices, calc.level_scores) if s > 0))
        theirs = min(total_s / total_w, max_w / total_w * 100.0)
        mine = game_score(baseline, spent, completed_levels=k)
        if not near(mine, theirs, 1e-9):
            bad.append((baseline, spent, k, mine, theirs))
    check("game_score matches the package on 300 randomised runs", not bad,
          str(bad[:2]))


if __name__ == "__main__":
    test_level_score_matches_the_published_formula()
    test_cap_is_applied_after_squaring_not_before()
    test_degenerate_level_inputs()
    test_completion_cap_uses_all_levels_in_the_denominator()
    test_completion_cap_is_convex_in_depth()
    test_game_score_reproduces_the_known_data_point()
    test_game_score_full_clear_at_parity_is_hundred()
    test_game_score_is_capped_by_completion()
    test_game_score_short_agent_list_matches_the_packages_behaviour()
    test_game_score_rejects_caller_bugs()
    test_aggregate_and_gameresult()
    test_level_score_parity_with_arc_agi()
    test_completion_cap_parity_by_full_enumeration()
    test_game_score_parity_on_randomised_runs()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all scoring checks passed")

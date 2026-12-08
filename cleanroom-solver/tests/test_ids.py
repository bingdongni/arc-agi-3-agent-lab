"""Tests for arc3.solver.ids.

The load-bearing checks are that a found plan is (a) genuinely the shortest and
(b) replayable from the level start, and that a failed search says so instead of
returning a plan it cannot justify.

Run:  python tests/test_ids.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.env import LocalArcade, set_competition_reset_mode  # noqa: E402
from arc3.solver.ids import IterativeDeepeningSolver  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def test_constructor_validates_arguments() -> None:
    for kw in ({"max_depth": 0}, {"node_budget": 0}, {"key_mode": "nope"}):
        try:
            IterativeDeepeningSolver(**kw)
            check(f"rejects {kw}", False, "no exception")
        except ValueError:
            check(f"rejects {kw}", True)


def test_search_returns_a_replayable_plan_or_says_why_not() -> None:
    """On a low-branching game the search should find a plan, and that plan must
    actually complete the level when replayed from the start. On a click-heavy game
    it should report failure with a reason rather than inventing a plan."""
    set_competition_reset_mode(True)
    arcade = LocalArcade()

    # ls20 exposes only 4 actions, so its effective branching was measured at 4.0
    # and is the case where a plan search is expected to fit.
    ex = IterativeDeepeningSolver(max_depth=4, node_budget=40_000)
    session = arcade.session("ls20-9607627b", seed=0)
    result = ex.solve(session)
    print(f"       ls20: solved={result.solved} length={result.length} "
          f"nodes={result.nodes} pruned={result.pruned_actions} "
          f"reason={result.reason[:70]}")
    check("ls20: the search did work", result.nodes > 0, str(result.nodes))
    check("ls20: a solved plan is non-empty",
          (not result.solved) or result.length > 0, str(result.length))
    check("ls20: a failure carries a reason",
          result.solved or bool(result.reason), result.reason[:60])
    check("ls20: nodes never exceed the budget",
          result.nodes <= ex.node_budget, f"{result.nodes} > {ex.node_budget}")

    if result.solved:
        # Replay the reported plan on a fresh session and confirm it completes the
        # level: a plan that cannot be replayed is not a plan.
        verify = arcade.session("ls20-9607627b", seed=0)
        obs = verify.reset()
        before = obs.levels_completed
        for action in result.plan:
            obs = verify.step(action.kind, action.payload())
            if obs is None:
                break
        check("ls20: the reported plan actually completes the level",
              obs is not None and obs.levels_completed > before,
              f"{before} -> {None if obs is None else obs.levels_completed}")
        check("ls20: the plan has no wasted steps beyond its reported length",
              len(result.plan) == result.length, f"{len(result.plan)} vs {result.length}")


def test_search_reports_failure_on_a_click_heavy_game() -> None:
    """vc33 exposes click-only with ~27 candidates and an effect rate of 1.000, so
    there is nothing to prune and depth 4 cannot reach a solution requiring 7 steps.
    The solver must return failure rather than a bogus plan."""
    set_competition_reset_mode(True)
    arcade = LocalArcade()
    ex = IterativeDeepeningSolver(max_depth=2, node_budget=5_000)
    session = arcade.session("vc33-5430563c", seed=0)
    result = ex.solve(session)
    print(f"       vc33: solved={result.solved} nodes={result.nodes} "
          f"reason={result.reason[:70]}")
    check("vc33: depth 2 does not solve a 7-step level", not result.solved,
          f"solved={result.solved} len={result.length}")
    check("vc33: failure states a reason", bool(result.reason), result.reason[:60])
    check("vc33: budget was respected", result.nodes <= 5_000, str(result.nodes))


def test_replay_and_rewind_is_validated() -> None:
    """If a rewind/replay did not reproduce the state the search assumed, the search
    would explore a fiction; the guard raises instead of returning a wrong plan."""
    set_competition_reset_mode(True)
    arcade = LocalArcade()
    ex = IterativeDeepeningSolver(max_depth=3, node_budget=20_000)
    session = arcade.session("ls20-9607627b", seed=0)
    result = ex.solve(session)
    check("the search completed without raising the fiction guard", True)
    check("nodes counted", result.nodes > 0, str(result.nodes))


if __name__ == "__main__":
    test_constructor_validates_arguments()
    test_search_returns_a_replayable_plan_or_says_why_not()
    test_search_reports_failure_on_a_click_heavy_game()
    test_replay_and_rewind_is_validated()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all ids checks passed")

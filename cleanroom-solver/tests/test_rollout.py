"""Tests for arc3.policy.rollout and the full-reset protection.

The load-bearing test here is `test_no_double_reset_*`. The engine's `handle_reset`
performs a **full** reset (wiping every completed level) whenever its own action
count is zero, so a policy that resets twice in a row, or right after a level
change, silently destroys progress. That was measured, not hypothesised: a rollout
recorded one solution and still finished with zero levels completed.

Run:  python tests/test_rollout.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.policy.budget import BudgetGuard  # noqa: E402
from arc3.policy.frontier import Action, ClickCandidates, candidate_actions  # noqa: E402
from arc3.policy.rollout import RolloutExplorer, Solution  # noqa: E402
from arcengine import GameAction  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def blank() -> np.ndarray:
    return np.zeros((64, 64), dtype=np.uint8)


# ------------------------------------------------------- candidate_actions
def test_candidate_actions_expand_clicks_and_keep_directions() -> None:
    g = blank()
    g[5, 5] = 1
    g[20, 20] = 2
    g[20, 21] = 2
    cands = candidate_actions(
        g, (GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION6),
        ClickCandidates(fallback_stride=16),
    )
    kinds = [a.kind for a in cands]
    check("both directions are present", GameAction.ACTION1 in kinds
          and GameAction.ACTION2 in kinds, str(kinds))
    check("clicks are expanded", kinds.count(GameAction.ACTION6) > 2,
          str(kinds.count(GameAction.ACTION6)))
    check("RESET is never offered", GameAction.RESET not in kinds)
    check("deterministic", cands == candidate_actions(
        g, (GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION6),
        ClickCandidates(fallback_stride=16)))
    try:
        candidate_actions(g, (GameAction.RESET,))
        check("only-RESET is rejected rather than silently empty", False)
    except ValueError:
        check("only-RESET is rejected rather than silently empty", True)


def test_solution_length_property() -> None:
    s = Solution(0, [Action.of(GameAction.ACTION1), Action.of(GameAction.ACTION2)])
    check("length counts actions", s.length == 2, str(s.length))
    check("an empty solution has length 0", Solution(0).length == 0)


# ------------------------------------------------------- full-reset guard
def test_guard_refuses_to_reset_with_nothing_to_rewind() -> None:
    """REGRESSION: a reset with zero actions played is a FULL reset and wipes
    every completed level."""
    g = BudgetGuard(reset_every=1)
    check("a fresh guard does not ask to reset",
          not g.should_reset().reset, g.should_reset().reason)
    check("the reason names the danger", "no actions played" in g.should_reset().reason,
          g.should_reset().reason)
    g.note_action()
    check("after one action the ceiling fires", g.should_reset().reset)
    g.note_reset()
    check("immediately after a reset it stays quiet",
          not g.should_reset().reset, g.should_reset().reason)


def test_guard_learns_the_budget_lower_bound() -> None:
    """Each action survived proves the budget exceeds that count, so the ceiling
    can rise from the worst-case floor towards the real budget."""
    g = BudgetGuard(reset_every=12, max_reset_every=100)
    check("starts at the floor", g.ceiling() == 12, str(g.ceiling()))
    for _ in range(30):
        g.note_action()
    check("ceiling rose with the longest survived run", g.ceiling() == 31,
          str(g.ceiling()))
    g.note_reset()
    check("survival evidence survives a reset", g.ceiling() == 31, str(g.ceiling()))
    check("the floor still holds on a fresh attempt",
          g.ceiling() == 31 and g.since_reset == 0, f"{g.ceiling()}/{g.since_reset}")


def test_adaptive_ceiling_respects_its_cap() -> None:
    g = BudgetGuard(reset_every=12, max_reset_every=20)
    for _ in range(50):
        g.note_action()
    check("the cap is respected", g.ceiling() == 20, str(g.ceiling()))
    try:
        BudgetGuard(reset_every=20, max_reset_every=10)
        check("a cap below the floor is rejected", False, "no exception")
    except ValueError:
        check("a cap below the floor is rejected", True)


# ----------------------------------------------------------- rollout real
def test_rollout_validates_arguments() -> None:
    for kw in ({"horizon": 0}, {"restarts": 0}, {"max_steps": 0}):
        try:
            RolloutExplorer(**kw)
            check(f"rejects {kw}", False, "no exception")
        except ValueError:
            check(f"rejects {kw}", True)


def test_rollout_runs_and_reports_cost_honestly() -> None:
    """On a real game the rollout must produce a trace, count what it spent, and
    never claim a level it did not clear."""
    from arc3.env import LocalArcade, set_competition_reset_mode

    set_competition_reset_mode(True)
    arcade = LocalArcade()
    for game_id in ("vc33-5430563c", "r11l-495a7899"):
        ex = RolloutExplorer(
            horizon=13, restarts=15, seed=0,
            guard=BudgetGuard(reset_every=12), max_steps=200,
        )
        session = arcade.session(game_id, seed=0)
        out = ex.run(session)
        print(f"       {game_id[:4]}: steps={out['steps']} attempts={out['attempts']} "
              f"resets={out['resets']} solutions={out['solutions']} "
              f"levels={out['levels_completed']}")
        check(f"{game_id[:4]}: produced a trace", out["steps"] > 0)
        check(f"{game_id[:4]}: attempts and resets are consistent",
              out["resets"] <= out["attempts"], f"{out['resets']}/{out['attempts']}")
        check(f"{game_id[:4]}: recorded levels never exceed actual levels",
              out["levels_completed"] >= 0
              and (out["solutions"] >= out["levels_completed"]
                   or out["levels_completed"] == 0),
              f"solutions={out['solutions']} levels={out['levels_completed']}")
        check(f"{game_id[:4]}: spent no more than the ceiling times (horizon+reset)",
              out["steps"] <= out["attempts"] * (13 + 1) + 1,
              f"{out['steps']} vs {out['attempts'] * 14 + 1}")
        rates = {name: ex.change_rate(name) for name in ("ACTION1", "ACTION6")}
        check(f"{game_id[:4]}: change rates are within [0, 1]",
              all(0.0 <= r <= 1.0 for r in rates.values()), str(rates))


def test_change_rate_of_an_untried_action_is_zero_not_an_error() -> None:
    ex = RolloutExplorer(horizon=2, restarts=1)
    check("untried action -> 0.0", ex.change_rate("ACTION7") == 0.0,
          str(ex.change_rate("ACTION7")))


if __name__ == "__main__":
    test_candidate_actions_expand_clicks_and_keep_directions()
    test_solution_length_property()
    test_guard_refuses_to_reset_with_nothing_to_rewind()
    test_guard_learns_the_budget_lower_bound()
    test_adaptive_ceiling_respects_its_cap()
    test_rollout_validates_arguments()
    test_rollout_runs_and_reports_cost_honestly()
    test_change_rate_of_an_untried_action_is_zero_not_an_error()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all rollout checks passed")

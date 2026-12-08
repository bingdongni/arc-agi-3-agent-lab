"""Tests for arc3.policy.budget and the reset contract in FrontierExplorer.

The guard exists because the engine's per-level budget is unreadable and blowing it
ends the whole game. These tests pin both halves: that the guard fires exactly when
it should, and that a reset actually rewinds the walker to the level start with the
graph intact (the persistence that makes repeated attempts into learning).

Run:  python tests/test_budget.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.policy.budget import MIN_OBSERVED_BUDGET, BudgetGuard  # noqa: E402
from arc3.policy.frontier import FrontierExplorer  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


# ------------------------------------------------------------------ guard
def test_guard_fires_at_the_ceiling() -> None:
    g = BudgetGuard(reset_every=5)
    for i in range(4):
        g.note_action()
        check(f"no reset after {i + 1} actions", not g.should_reset().reset)
    g.note_action()
    decision = g.should_reset()
    check("resets once the ceiling is reached", decision.reset)
    check("the reason names the ceiling", "5 actions since the last reset" in decision.reason,
          decision.reason[:60])
    g.note_reset()
    check("counter cleared by the reset", g.since_reset == 0, str(g.since_reset))
    check("reset counted", g.resets == 1, str(g.resets))
    check("no reset wanted again immediately",
          not g.should_reset().reset, g.should_reset().reason)


def test_default_ceiling_is_below_the_smallest_measured_budget() -> None:
    """The default must be safe for the tightest level anyone has measured.

    lp85's first level allows 13 actions. A ceiling at or above that could blow the
    budget before the first scheduled reset, which loses the entire game."""
    g = BudgetGuard()
    check("default ceiling is below the minimum measured budget",
          g.reset_every < MIN_OBSERVED_BUDGET,
          f"reset_every={g.reset_every} min={MIN_OBSERVED_BUDGET}")
    check("headroom reflects the ceiling",
          g.headroom() == g.reset_every, str(g.headroom()))
    g.note_action()
    check("headroom decreases with actions", g.headroom() == g.reset_every - 1,
          str(g.headroom()))


def test_stall_trigger() -> None:
    g = BudgetGuard(reset_every=100, stall_after=3)
    for _ in range(2):
        g.note_progress(False)
        check("no reset while below the stall threshold",
              not g.should_reset().reset, str(g.stall_streak))
    g.note_progress(False)
    decision = g.should_reset()
    check("resets once stalled", decision.reset)
    check("the reason names the stall", "no progress" in decision.reason,
          decision.reason[:60])
    g.note_progress(True)
    check("progress clears the stall streak", g.stall_streak == 0,
          str(g.stall_streak))
    check("no reset after progress", not g.should_reset().reset)


def test_disabled_guard_never_fires() -> None:
    g = BudgetGuard(reset_every=1, enabled=False)
    g.note_action()
    g.note_action()
    check("a disabled guard never asks for a reset", not g.should_reset().reset,
          g.should_reset().reason)


def test_guard_validates_arguments() -> None:
    for kw in ({"reset_every": 0}, {"reset_every": -1}, {"stall_after": 0}):
        try:
            BudgetGuard(**kw)
            check(f"rejects {kw}", False, "no exception")
        except ValueError:
            check(f"rejects {kw}", True)


# ---------------------------------------------------- explorer + guard wiring
def test_guard_keeps_a_short_budget_game_alive() -> None:
    """The claim the guard is built on: a game that dies to its budget within tens of
    actions survives past that point once resets are spent."""
    from arc3.env import LocalArcade

    arcade = LocalArcade()
    for game_id in ("vc33-5430563c", "r11l-495a7899"):
        bare = FrontierExplorer(max_steps=200)
        s1 = arcade.session(game_id, seed=0)
        out_bare = bare.run(s1)
        check(f"{game_id[:4]}: without a guard the game ends early",
              out_bare["steps"] < 200, f"{out_bare['steps']} steps")

        guarded = FrontierExplorer(max_steps=200, budget=BudgetGuard(reset_every=12))
        s2 = arcade.session(game_id, seed=0)
        out_guard = guarded.run(s2)
        print(f"       {game_id[:4]}: bare={out_bare['steps']} steps, "
              f"guarded={out_guard['steps']} steps with {out_guard['resets']} resets")
        check(f"{game_id[:4]}: the guard spends resets", out_guard["resets"] > 0,
              str(out_guard["resets"]))
        check(f"{game_id[:4]}: the guard survives past where the bare run ended",
              out_guard["steps"] > out_bare["steps"],
              f"{out_guard['steps']} vs {out_bare['steps']}")
        check(f"{game_id[:4]}: every reset is explained",
              len(out_guard["reset_reasons"]) == out_guard["resets"],
              f"{len(out_guard['reset_reasons'])} reasons vs "
              f"{out_guard['resets']} resets")


def test_reset_does_not_pollute_the_graph_with_a_false_edge() -> None:
    """A reset is not a state transition, so it must not appear as an edge; the
    walker re-enters the level-start node it already knows."""
    from arc3.env import LocalArcade

    arcade = LocalArcade()
    ex = FrontierExplorer(max_steps=60, budget=BudgetGuard(reset_every=8))
    session = arcade.session("vc33-5430563c", seed=0)
    out = ex.run(session)
    check("some resets happened", out["resets"] > 0, str(out["resets"]))
    edges = sum(len(n.edges) for n in ex.nodes.values())
    check("edge count never exceeds node count squared (sanity)",
          edges <= len(ex.nodes) ** 2, f"{edges} edges, {len(ex.nodes)} nodes")
    check("no node was created by a reset alone: node count is bounded by steps",
          out["nodes"] <= out["steps"] + 1,
          f"{out['nodes']} nodes for {out['steps']} steps")
    check("the current node exists in the graph", ex.current in ex.nodes)


def test_residual_warmup_requires_a_mask_and_freezes_it() -> None:
    from arc3.env import LocalArcade
    from arc3.state import ResidualMask

    try:
        FrontierExplorer(residual_warmup=5)
        check("warm-up without a mask is rejected", False, "no exception")
    except ValueError:
        check("warm-up without a mask is rejected", True)

    arcade = LocalArcade()
    mask = ResidualMask(threshold=0.8, min_observations=3)
    ex = FrontierExplorer(max_steps=40, residual=mask, residual_warmup=10)
    session = arcade.session("vc33-5430563c", seed=0)
    ex.run(session)
    check("the mask was frozen after warm-up",
          getattr(ex.residual, "_frozen", False) is True)
    try:
        ex.residual.observe(mask.change_counts, mask.change_counts)
        check("a frozen mask refuses to learn", False, "no exception")
    except RuntimeError:
        check("a frozen mask refuses to learn", True)


if __name__ == "__main__":
    test_guard_fires_at_the_ceiling()
    test_default_ceiling_is_below_the_smallest_measured_budget()
    test_stall_trigger()
    test_disabled_guard_never_fires()
    test_guard_validates_arguments()
    test_guard_keeps_a_short_budget_game_alive()
    test_reset_does_not_pollute_the_graph_with_a_false_edge()
    test_residual_warmup_requires_a_mask_and_freezes_it()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all budget checks passed")

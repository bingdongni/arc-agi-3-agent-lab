"""Tests for Experiment 14: budget-aware stop-loss.

Measured motivation. The competition gives ~34-54 actions per game, and the
official human baselines put a hard ceiling of 2.3-3.9 on the score there, so
gold is arithmetically unreachable at that budget. Run E shows the budget leaking:
3,769 actions produced 26 completed levels, while 26 levels at human parity would
cost ~1,560 actions. Actions on a level that never completes cost nothing in
*score* -- an unfinished level contributes zero -- but they consume budget a fresh
game could convert.

Thresholds are measured from 75 recorded traces (taaf-arc3-b/c/e), where the
completed-level action counts have p90 = 79 (L1), 40 (L2), 34 (L3), 103 (L4).

Invariants these tests pin, both directions:
  * off by default, so nothing changes unless the arm is chosen;
  * below the level's limit -> never signals;
  * a level whose object inventory changed recently -> never signals, however
    long it has run (this is the guard that stops the rule murdering games that
    are still moving);
  * signals exactly once per game, so the scheduler is not spammed;
  * the solver actually consults it -- implemented-but-unwired is a failure mode
    this project has already hit.

Run with:
    bash _wsl_test.sh test_abandon_stall.py
"""
from __future__ import annotations

import os
import pathlib
import re

from inference.agent.governor import Governor, GovernorConfig

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _governor(**overrides) -> Governor:
    gov = Governor(GovernorConfig(**overrides))
    gov.reset()
    return gov


def _spend(gov: Governor, actions: int, *, level: int = 1, since: int = 0) -> None:
    """Put the governor in a state with `actions` spent and `since` stale."""
    gov._level = level
    gov._stats().actions = actions
    gov._milestones._since_milestone[level] = since
    gov._milestones._milestone_actions[level] = actions


def test_off_by_default() -> None:
    gov = _governor()
    check("default is off", gov.config.abandon_stall is False)
    _spend(gov, actions=10_000, since=10_000)
    check("never signals when off", gov.wants_abandon() is False)
    check("no limit published", gov.abandon_limit() is None)


def test_below_limit_never_signals() -> None:
    gov = _governor(abandon_stall=True)
    _spend(gov, actions=79, since=79)
    check("one action short of L1 limit", gov.abandon_limit() == 80,
          str(gov.abandon_limit()))
    check("does not signal below the limit", gov.wants_abandon() is False)


def test_signals_once_when_stale_and_over_limit() -> None:
    gov = _governor(abandon_stall=True)
    _spend(gov, actions=90, since=90)
    check("signals", gov.wants_abandon() is True)
    check("reason names the numbers", "90 actions" in gov.abandon_reason(),
          gov.abandon_reason())
    check("counted", gov.counters.get("abandon_signals") == 1)
    check("only once", gov.wants_abandon() is False)
    check("still only once", gov.wants_abandon() is False)
    check("counter not inflated", gov.counters.get("abandon_signals") == 1)


def test_still_progressing_is_never_parked() -> None:
    """The guard that matters most: a long level that is still moving."""

    gov = _governor(abandon_stall=True, abandon_progress_grace=12)
    _spend(gov, actions=10_000, since=11)
    check("grace just inside -> no signal", gov.wants_abandon() is False)
    _spend(gov, actions=10_000, since=12)
    check("grace reached -> signals", gov.wants_abandon() is True)


def test_limits_are_per_level_and_scale() -> None:
    gov = _governor(abandon_stall=True)
    gov._level = 1
    check("L1 limit", gov.abandon_limit() == 80, str(gov.abandon_limit()))
    gov._level = 2
    check("L2 limit is tighter", gov.abandon_limit() == 45, str(gov.abandon_limit()))
    gov._level = 3
    check("L3 limit", gov.abandon_limit() == 40, str(gov.abandon_limit()))
    gov._level = 4
    check("L4 limit", gov.abandon_limit() == 110, str(gov.abandon_limit()))
    gov._level = 9
    check("beyond the table clamps to the last entry",
          gov.abandon_limit() == 110, str(gov.abandon_limit()))

    scaled = _governor(abandon_stall=True, abandon_scale=0.5)
    scaled._level = 1
    check("scale halves the whole table", scaled.abandon_limit() == 40,
          str(scaled.abandon_limit()))


def test_incomplete_table_falls_back_to_last_entry() -> None:
    gov = _governor(abandon_stall=True, abandon_level_p90=(100,))
    gov._level = 3
    check("short table clamps", gov.abandon_limit() == 100, str(gov.abandon_limit()))


def test_milestone_library_reports_staleness() -> None:
    """The signal the stop-loss reads must track the trace, not a counter guess."""

    from inference.agent.epistemic_core import TraceStep
    from inference.agent.milestone_library import MilestoneLibrary

    lib = MilestoneLibrary()

    def board(agent: tuple[int, int], extra: tuple[int, int] | None = None):
        """6x6 board: a connected 2-pixel agent at `agent`, optional 2-pixel blob.

        The agent blob is at least 2 pixels so it survives `min_pixels=2`, and
        the previous position is not carried over -- that is what makes a move a
        move.
        """
        g = [[0] * 6 for _ in range(6)]
        g[agent[0]][agent[1]] = 1
        g[agent[0]][agent[1] + 1] = 1
        if extra is not None:
            g[extra[0]][extra[1]] = 2
            g[extra[0]][extra[1] + 1] = 2
        return g

    a = board((1, 1))
    b = board((3, 1))            # agent moved: same inventory, so no milestone
    trace = [
        TraceStep(stem="DOWN", action="DOWN", before=a, after=b),
        TraceStep(stem="DOWN", action="DOWN", before=b, after=b),
    ]
    lib.sync(level=1, trace=trace)
    check("counts actions since the last inventory change",
          lib.actions_since_milestone(level=1) == 2,
          str(lib.actions_since_milestone(level=1)))
    check("counts actions on the level",
          lib.actions_on_level(level=1) == 2, str(lib.actions_on_level(level=1)))

    c = board((3, 1), extra=(5, 2))   # a new object appears: milestone boundary
    trace.append(TraceStep(stem="DOWN", action="DOWN", before=b, after=c))
    lib.sync(level=1, trace=trace)
    check("resets on a milestone", lib.actions_since_milestone(level=1) == 0,
          str(lib.actions_since_milestone(level=1)))
    check("still counts the level total", lib.actions_on_level(level=1) == 3,
          str(lib.actions_on_level(level=1)))


def test_env_knobs_are_reachable() -> None:
    os.environ["ARC3_GOV_ABANDON_STALL"] = "1"
    os.environ["ARC3_GOV_ABANDON_LEVEL_P90"] = "50,30"
    os.environ["ARC3_GOV_ABANDON_SCALE"] = "2"
    os.environ["ARC3_GOV_ABANDON_GRACE"] = "5"
    try:
        cfg = GovernorConfig.from_env()
        check("stall read", cfg.abandon_stall is True)
        check("table parsed", cfg.abandon_level_p90 == (50, 30),
              str(cfg.abandon_level_p90))
        check("scale read", cfg.abandon_scale == 2.0, str(cfg.abandon_scale))
        check("grace read", cfg.abandon_progress_grace == 5,
              str(cfg.abandon_progress_grace))
    finally:
        for key in ("ARC3_GOV_ABANDON_STALL", "ARC3_GOV_ABANDON_LEVEL_P90",
                    "ARC3_GOV_ABANDON_SCALE", "ARC3_GOV_ABANDON_GRACE"):
            del os.environ[key]

    os.environ["ARC3_GOV_ABANDON_LEVEL_P90"] = "80,not-a-number,40"
    try:
        cfg = GovernorConfig.from_env()
        check("malformed table falls back to the measured default",
              cfg.abandon_level_p90 == (80, 45, 40, 110, 110, 110),
              str(cfg.abandon_level_p90))
    finally:
        del os.environ["ARC3_GOV_ABANDON_LEVEL_P90"]


def test_solver_actually_consults_the_stop_loss() -> None:
    """Implemented-but-unwired would make this whole experiment a no-op."""

    solver = pathlib.Path(
        "/mnt/e/Kaggle/arc3-gold/src/ARC3-Inference/inference/framework/solver.py"
    ).read_text(encoding="utf-8")
    check("solver calls wants_abandon",
          re.search(r"governor\.wants_abandon\(\)", solver) is not None)
    check("solver reads the reason for attribution",
          "governor.abandon_reason()" in solver)
    check("parking is recorded on the run",
          "parked by stop-loss" in solver)
    check("it breaks the play loop like the timeout guard",
          re.search(r"wants_abandon\(\):[\s\S]{0,400}?\n\s+break", solver) is not None)


if __name__ == "__main__":
    test_off_by_default()
    test_below_limit_never_signals()
    test_signals_once_when_stale_and_over_limit()
    test_still_progressing_is_never_parked()
    test_limits_are_per_level_and_scale()
    test_incomplete_table_falls_back_to_last_entry()
    test_milestone_library_reports_staleness()
    test_env_knobs_are_reachable()
    test_solver_actually_consults_the_stop_loss()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all stop-loss checks passed")

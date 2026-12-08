"""Tests for the wave/budget arithmetic in preflight.

Why this exists
---------------
`_wave_count = ceil(games / concurrency)` and one notebook is shared by every
game. So the window a game actually receives is `min(per_game_cap, budget/waves)`
-- and a cap copied from a 25-game run is silently unspendable when the same
settings meet the competition's 110 games:

    25 games, C=25, EXP_MIN=520 -> 1 wave  -> 520 min per game
    110 games, C=25, EXP_MIN=520 -> 5 waves -> 104 min per game

That is a 4.4x budget loss with no error message anywhere, so it gets a test.

Run with:
    bash _wsl_test.sh test_budget_plan.py
"""
from __future__ import annotations

from preflight import plan_budget

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def test_demonstration_config_is_single_wave() -> None:
    """The e-full settings: 25 games at concurrency 25."""

    p = plan_budget(games=25, conc=25, exp_min=520, per_game_min=520)
    check("one wave", p["waves"] == 1, str(p["waves"]))
    check("full window delivered", p["effective_min"] == 520, str(p["effective_min"]))
    check("nothing wasted", p["wasted_fraction"] == 0.0, str(p["wasted_fraction"]))


def test_competition_dilution_is_visible() -> None:
    """The same settings against the 110 eval games -- the trap."""

    p = plan_budget(games=110, conc=25, exp_min=520, per_game_min=520)
    check("five waves", p["waves"] == 5, str(p["waves"]))
    check("share is a fifth of the budget", abs(p["share_min"] - 104) < 1e-9,
          str(p["share_min"]))
    check("effective window collapses to the share",
          abs(p["effective_min"] - 104) < 1e-9, str(p["effective_min"]))
    check("80% of the declared cap is unspendable",
          abs(p["wasted_fraction"] - 0.8) < 1e-9, str(p["wasted_fraction"]))


def test_sizing_the_cap_to_the_wave_removes_the_waste() -> None:
    p = plan_budget(games=110, conc=25, exp_min=520, per_game_min=104)
    check("waste gone", p["wasted_fraction"] == 0.0, str(p["wasted_fraction"]))
    check("window unchanged", abs(p["effective_min"] - 104) < 1e-9,
          str(p["effective_min"]))


def test_all_games_at_once_is_one_wave() -> None:
    """Concurrency at or above the game count must not create phantom waves."""

    for conc in (110, 128, 200):
        p = plan_budget(games=110, conc=conc, exp_min=500, per_game_min=500)
        check(f"conc={conc} -> single wave", p["waves"] == 1, str(p["waves"]))
        check(f"conc={conc} -> full window", p["effective_min"] == 500,
              str(p["effective_min"]))


def test_serial_execution_is_fully_diluted() -> None:
    p = plan_budget(games=110, conc=1, exp_min=520, per_game_min=520)
    check("110 waves", p["waves"] == 110, str(p["waves"]))
    check("each game gets 1/110 of the budget",
          abs(p["effective_min"] - 520 / 110) < 1e-9, str(p["effective_min"]))


def test_cap_max_can_be_hit_exactly() -> None:
    """A cap equal to the share is the boundary; it must not be flagged."""

    p = plan_budget(games=50, conc=25, exp_min=200, per_game_min=100)
    check("2 waves", p["waves"] == 2, str(p["waves"]))
    check("no waste at the boundary", p["wasted_fraction"] == 0.0,
          str(p["wasted_fraction"]))


if __name__ == "__main__":
    test_demonstration_config_is_single_wave()
    test_competition_dilution_is_visible()
    test_sizing_the_cap_to_the_wave_removes_the_waste()
    test_all_games_at_once_is_one_wave()
    test_serial_execution_is_fully_diluted()
    test_cap_max_can_be_hit_exactly()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all budget-plan checks passed")

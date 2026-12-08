"""Tests for arc3.env against the real bundled games.

These exercise the measured quirks directly (enum construction, frame-as-list,
available_actions, local action counting, determinism) so that a regression in
any of them fails loudly instead of producing plausible but wrong numbers.

Run:  python tests/test_env.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3 import scoring  # noqa: E402
from arc3.env import (  # noqa: E402
    LocalArcade,
    action_from_int,
    action_from_name,
    sweep,
)
from arcengine import GameAction, GameState  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def grid_hash(grid: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(grid).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------- enum plumbing
def test_action_lookup_is_by_name_and_value_not_constructor() -> None:
    check("value 6 maps to ACTION6", action_from_int(6) is GameAction.ACTION6)
    check("value 0 maps to RESET", action_from_int(0) is GameAction.RESET)
    check("name 'ACTION6' maps to ACTION6",
          action_from_name("ACTION6") is GameAction.ACTION6)
    for bad in ("action6", "ACTION9", ""):
        try:
            action_from_name(bad)
            check(f"action_from_name({bad!r}) raises", False, "no exception")
        except KeyError:
            check(f"action_from_name({bad!r}) raises", True)
    try:
        action_from_int(99)
        check("action_from_int(99) raises", False, "no exception")
    except KeyError:
        check("action_from_int(99) raises", True)


# ------------------------------------------------------------------- arcade
def test_arcade_lists_25_games_with_real_baselines() -> None:
    arcade = LocalArcade()
    specs = arcade.specs
    check("25 games enumerated", len(specs) == 25, str(len(specs)))
    check("every game has a non-empty baseline",
          all(s.baseline_actions for s in specs))
    by_id = {s.game_id: s for s in specs}
    check("vc33 baseline matches the measured values",
          by_id["vc33-5430563c"].baseline_actions == (7, 18, 44, 61, 131, 34, 152),
          str(by_id["vc33-5430563c"].baseline_actions))
    check("ar25 baseline matches the measured values",
          by_id["ar25-0c556536"].baseline_actions == (32, 50, 75, 37, 89, 159, 233, 73),
          str(by_id["ar25-0c556536"].baseline_actions))
    check("n_levels agrees with the baseline length",
          all(s.n_levels == len(s.baseline_actions) for s in specs))


# ------------------------------------------------------------------ session
def test_session_observation_shape_and_counting() -> None:
    arcade = LocalArcade()
    session = arcade.session("vc33-5430563c", seed=0)
    obs = session.reset()
    check("grid is 64x64 uint8", obs.grid.shape == (64, 64) and obs.grid.dtype == np.uint8,
          f"{obs.grid.shape} {obs.grid.dtype}")
    check("at least one animation frame reported", obs.n_frames >= 1, str(obs.n_frames))
    check("win_levels is 7 for vc33", obs.win_levels == 7, str(obs.win_levels))
    check("counters start at zero",
          session.actions_spent == 0 and obs.levels_completed == 0)
    check("no level transitions yet", session.actions_per_level() == [])

    # vc33's first level announces click-only legality; the whole point of
    # reading available_actions instead of assuming the 7-action space.
    check("vc33 level 1 exposes only ACTION6",
          obs.available_actions == (6,), str(obs.available_actions))
    check("legal_actions mirrors available_actions",
          obs.legal_actions == (GameAction.ACTION6,), str(obs.legal_actions))

    for _ in range(5):
        session.step(GameAction.ACTION6, {"x": 10, "y": 10})
    check("actions counted locally (the API does not expose its own counter)",
          session.actions_spent == 5, str(session.actions_spent))


def test_step_before_reset_is_an_error() -> None:
    arcade = LocalArcade()
    session = arcade.session("vc33-5430563c")
    try:
        session.step(GameAction.ACTION6, {"x": 1, "y": 1})
        check("step before reset raises", False, "no exception")
    except RuntimeError:
        check("step before reset raises", True)


def test_reset_clears_local_accounting() -> None:
    arcade = LocalArcade()
    session = arcade.session("vc33-5430563c")
    session.reset()
    for _ in range(4):
        session.step(GameAction.ACTION6, {"x": 2, "y": 2})
    session.reset()
    check("actions_spent reset to 0", session.actions_spent == 0,
          str(session.actions_spent))
    check("transitions reset to empty", session.actions_per_level() == [])


def test_determinism_same_seed_same_actions_same_grid() -> None:
    """The engine is deterministic; a policy may rely on it, so it is asserted."""
    arcade = LocalArcade()
    plan = [(GameAction.ACTION6, {"x": 5, "y": 7}),
            (GameAction.ACTION6, {"x": 31, "y": 12}),
            (GameAction.ACTION6, {"x": 1, "y": 1}),
            (GameAction.ACTION6, {"x": 60, "y": 60})]
    hashes = []
    for _ in range(2):
        session = arcade.session("vc33-5430563c", seed=7)
        session.reset()
        for act, data in plan:
            out = session.step(act, data)
            if out is None:
                break
        hashes.append(grid_hash(session.observation.grid))
    check("identical runs hash identically", hashes[0] == hashes[1], str(hashes))


# -------------------------------------------------------------- full pipeline
def _random_policy(rng: np.random.Generator):
    def policy(obs, session):
        choices = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not choices:
            choices = list(obs.legal_actions) or [GameAction.ACTION5]
        act = choices[int(rng.integers(len(choices)))]
        data = {}
        if act is GameAction.ACTION6:
            data = {"x": int(rng.integers(64)), "y": int(rng.integers(64))}
        return act, data
    return policy


def test_sweep_produces_scoreable_records() -> None:
    arcade = LocalArcade()
    rng = np.random.default_rng(0)
    records = list(sweep(
        arcade, _random_policy(rng), seeds=(0,),
        max_steps=40, game_ids=["vc33-5430563c", "ar25-0c556536"],
    ))
    check("one record per game", len(records) == 2, str(len(records)))
    for rec in records:
        check(f"{rec['game_id'][:4]}: baseline length matches n_levels",
              len(rec["baseline_actions"]) == rec["n_levels"],
              f"{len(rec['baseline_actions'])} vs {rec['n_levels']}")
        check(f"{rec['game_id'][:4]}: action count matches the per-level sums",
              rec["actions_total"] == sum(rec["actions_per_level"])
              or rec["levels_completed"] == 0,
              f"total={rec['actions_total']} per_level={rec['actions_per_level']}")
        got = scoring.game_score(
            rec["baseline_actions"], rec["actions_per_level"],
            completed_levels=rec["levels_completed"],
        )
        check(f"{rec['game_id'][:4]}: scores in [0, 100]", 0.0 <= got <= 100.0,
              f"{got:.3f}")

    # End-to-end: build GameResults and aggregate, exactly as a run report would.
    results = [
        scoring.GameResult(
            game_id=r["game_id"],
            baseline_actions=tuple(r["baseline_actions"]),
            agent_actions=tuple(r["actions_per_level"]),
            completed_levels=r["levels_completed"],
        )
        for r in records
    ]
    total = scoring.aggregate(results)
    check("aggregate is finite and within range", 0.0 <= total <= 100.0, f"{total:.4f}")


def test_sweep_over_all_25_games_runs_quickly() -> None:
    """A full sweep is the unit of local experimentation, so its cost matters.

    The engine measured ~3,090 steps/s; this asserts the whole 25-game sweep at a
    small step budget completes (and reports the wall time) rather than asserting
    a machine-specific threshold.
    """
    import time

    arcade = LocalArcade()
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    records = list(sweep(arcade, _random_policy(rng), seeds=(0,), max_steps=30))
    dt = time.perf_counter() - t0
    check("all 25 games produced a record", len(records) == 25, str(len(records)))
    check("no game errored out to a non-state string",
          all(isinstance(r["state"], str) and r["state"] for r in records))
    print(f"       25 games x 30 steps in {dt:.2f}s "
          f"({sum(r['actions_total'] for r in records)} steps)")


if __name__ == "__main__":
    test_action_lookup_is_by_name_and_value_not_constructor()
    test_arcade_lists_25_games_with_real_baselines()
    test_session_observation_shape_and_counting()
    test_step_before_reset_is_an_error()
    test_reset_clears_local_accounting()
    test_determinism_same_seed_same_actions_same_grid()
    test_sweep_produces_scoreable_records()
    test_sweep_over_all_25_games_runs_quickly()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all env checks passed")

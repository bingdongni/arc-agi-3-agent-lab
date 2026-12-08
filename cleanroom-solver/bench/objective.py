"""The real objective: exact score for three arms, with resets accounted.

Arms
----
`random`          uniform legal actions, uniform click coordinates. The floor.
`frontier`        the graph explorer, no budget guard. Measures whether exploration
                  alone helps once the per-level budget is in play.
`frontier+guard`  the same explorer wrapped in `BudgetGuard`, so a reset is spent
                  before the level budget can be blown. The guard's premise is that
                  a reset costs 1 action while blowing the budget costs the whole
                  game, which is only worth it if the game would otherwise be lost.

The score is the official one (`arc3.scoring`), including the completion cap, so
"cleared 4 of 6 levels" reads as 47.62 rather than as a raw level count.

Usage:
    python bench/objective.py [--steps N] [--seeds K] [--games a,b]
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3 import scoring  # noqa: E402
from arc3.env import LocalArcade, set_competition_reset_mode  # noqa: E402
from arc3.policy.budget import BudgetGuard  # noqa: E402
from arc3.policy.frontier import FrontierExplorer  # noqa: E402
from arcengine import GameAction  # noqa: E402


def _play_random(arcade, game_id, seed, steps):
    session = arcade.session(game_id, seed=seed)
    obs = session.reset()
    rng = np.random.default_rng(seed)
    taken = 0
    while taken < steps and not obs.ended:
        legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        act = legal[int(rng.integers(len(legal)))]
        data = ({"x": int(rng.integers(64)), "y": int(rng.integers(64))}
                if act is GameAction.ACTION6 else {})
        out = session.step(act, data)
        taken += 1
        if out is None:
            break
        obs = out
    return {
        "levels": session.levels_completed,
        "n_levels": session.n_levels,
        "actions_per_level": session.actions_per_level(),
        "actions": session.actions_spent,
        "resets": 0,
        "ended_state": str(obs.state),
    }


def _play_frontier(
    arcade, game_id, seed, steps, *, guard: bool, stall_after=None,
    goal_first: bool = True, reset_every: int | None = None,
):
    budget = None
    if guard:
        budget = (BudgetGuard(stall_after=stall_after) if reset_every is None
                  else BudgetGuard(reset_every=reset_every, stall_after=stall_after))
    ex = FrontierExplorer(max_steps=steps, budget=budget, goal_first=goal_first)
    session = arcade.session(game_id, seed=seed)
    out = ex.run(session)
    return {
        "levels": out["levels_completed"],
        "n_levels": session.n_levels,
        "actions_per_level": out["actions_per_level"],
        "actions": out["steps"],
        "resets": out["resets"],
        "nodes": out["nodes"],
        "revisits": out["revisits"],
        "retests": out["retests"],
        "no_change": out["no_change_actions"],
        "goals_found": out["goals_found"],
        "goal_nodes": out["goal_nodes"],
        "goal_navigations": out["goal_navigations"],
        "ended_state": "?",
    }


def _play_rollout(arcade, game_id, seed, steps, *, horizon, restarts,
                  guard: bool, reset_every=None):
    from arc3.policy.rollout import RolloutExplorer

    budget = None
    if guard:
        budget = (BudgetGuard() if reset_every is None
                  else BudgetGuard(reset_every=reset_every))
    ex = RolloutExplorer(
        horizon=horizon, restarts=restarts, seed=seed, guard=budget, max_steps=steps
    )
    session = arcade.session(game_id, seed=seed)
    out = ex.run(session)
    return {
        "levels": out["levels_completed"],
        "n_levels": session.n_levels,
        "actions_per_level": out["actions_per_level"],
        "actions": out["steps"],
        "resets": out["resets"],
        "goals_found": out["solutions"],
        "ended_state": "?",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--games", type=str, default="")
    ap.add_argument("--stall-after", type=int, default=None)
    ap.add_argument("--reset-every", type=int, default=None)
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--restarts", type=int, default=60)
    args = ap.parse_args()

    # Competition runs set ONLY_RESET_LEVELS=true; without it a reset with a
    # zero engine action count performs a FULL reset and wipes completed levels.
    set_competition_reset_mode(True)
    arcade = LocalArcade()
    specs = arcade.specs
    if args.games:
        want = {g.strip() for g in args.games.split(",") if g.strip()}
        specs = [s for s in specs if s.game_id.split("-")[0] in want]
        if not specs:
            print(f"no games matched {args.games}")
            return 2

    arms = {
        "random": lambda g, s: _play_random(arcade, g, s, args.steps),
        "frontier": lambda g, s: _play_frontier(
            arcade, g, s, args.steps, guard=False, goal_first=False),
        "frontier+goal": lambda g, s: _play_frontier(
            arcade, g, s, args.steps, guard=False, goal_first=True),
        "guard+goal": lambda g, s: _play_frontier(
            arcade, g, s, args.steps, guard=True, goal_first=True,
            stall_after=args.stall_after, reset_every=args.reset_every),
        "rollout": lambda g, s: _play_rollout(
            arcade, g, s, args.steps, horizon=args.horizon,
            restarts=args.restarts, guard=False),
        "rollout+guard": lambda g, s: _play_rollout(
            arcade, g, s, args.steps, horizon=args.horizon,
            restarts=args.restarts, guard=True, reset_every=args.reset_every),
    }
    if args.arms:
        wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
        unknown = [a for a in wanted if a not in arms]
        if unknown:
            print(f"unknown arms: {unknown}; available: {list(arms)}")
            return 2
        chosen = wanted
    else:
        chosen = list(arms)

    print("=" * 110)
    print(f"steps/game={args.steps} seeds={args.seeds} games={len(specs)} "
          f"stall_after={args.stall_after} reset_every={args.reset_every}")
    print("=" * 110)
    head = f"{'game':<7}{'n':>3}"
    for a in chosen:
        head += f"|{a[:9] + ' lvl':>10}{'score':>9}{'act':>8}{'rst':>6}"
    print(head)
    print("-" * len(head))

    per_arm: dict[str, list[float]] = {a: [] for a in chosen}
    levels_total = {a: 0 for a in chosen}
    goal_total = {a: 0 for a in chosen}
    t0 = time.perf_counter()

    for spec in specs:
        row = f"{spec.game_id.split('-')[0]:<7}{spec.n_levels:>3}"
        for arm in chosen:
            scores, lv, acts, rst, goals = [], 0, 0, 0, 0
            for seed in range(args.seeds):
                rec = arms[arm](spec.game_id, seed)
                scores.append(scoring.game_score(
                    spec.baseline_actions, rec["actions_per_level"],
                    completed_levels=rec["levels"],
                ))
                lv += rec["levels"]
                acts += rec["actions"]
                rst += rec["resets"]
                goals += rec.get("goals_found", 0)
            per_arm[arm].extend(scores)
            levels_total[arm] += lv
            goal_total[arm] += goals
            row += f"|{lv:>10}{st.mean(scores):>9.3f}{acts:>8}{rst:>6}"
        print(row)

    print("-" * len(head))
    summary = f"{'MEAN':<7}{'':>3}"
    for a in chosen:
        summary += (f"|{levels_total[a]:>10}"
                    f"{(st.mean(per_arm[a]) if per_arm[a] else 0.0):>9.3f}{'':>8}{'':>6}")
    print(summary)
    print(f"{'goals':<7}{'':>3}" + "".join(
        f"|{goal_total[a]:>10}" + " " * 23 for a in chosen))
    dt = time.perf_counter() - t0
    print(f"\nwall-clock {dt:.1f}s")
    print("legend: lvl = total levels cleared across seeds; score = mean official "
          "per-game score (0-100, completion cap applied); goals = level-completing "
          "transitions discovered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

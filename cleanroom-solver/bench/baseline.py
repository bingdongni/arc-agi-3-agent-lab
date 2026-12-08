"""First real numbers: frontier exploration vs uniform random, scored exactly.

The point of this script is to establish a measured baseline that every later
change is compared against, using the official scorer rather than a proxy. It
reports, per arm:

* level completions and the exact per-game score (completion cap included),
* the action cost per completed level against the real human baseline,
* wall-clock, because the state key is the current bottleneck and an experiment
  that cannot be run is not an experiment.

Two arms are provided:

* `random`  - uniformly samples from the actions the engine declares legal, with
              uniform click coordinates. This is the sanity floor: any explorer
              that cannot beat it is not earning its complexity.
* `frontier`- the graph explorer with connectivity-derived click candidates.

Usage:
    python bench/baseline.py [--steps N] [--seeds K] [--games a,b,c]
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
from arc3.env import LocalArcade  # noqa: E402
from arc3.policy.frontier import ClickCandidates, FrontierExplorer  # noqa: E402
from arcengine import GameAction  # noqa: E402

_ACTIONABLE = [a for a in GameAction if a is not GameAction.RESET]


def run_random(arcade: LocalArcade, game_id: str, seed: int, steps: int) -> dict:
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
        "actions_total": session.actions_spent,
    }


def run_frontier(
    arcade: LocalArcade, game_id: str, seed: int, steps: int, **kw
) -> dict:
    ex = FrontierExplorer(max_steps=steps, **kw)
    session = arcade.session(game_id, seed=seed)
    out = ex.run(session)
    return {
        "levels": out["levels_completed"],
        "n_levels": session.n_levels,
        "actions_per_level": out["actions_per_level"],
        "actions_total": out["steps"],
        "nodes": out["nodes"],
        "edges": out["edges"],
        "revisits": out["revisits"],
        "retests": out["retests"],
        "no_change": out["no_change_actions"],
    }


def score_of(rec: dict, baseline: tuple[int, ...]) -> float:
    return scoring.game_score(
        baseline, rec["actions_per_level"], completed_levels=rec["levels"]
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--games", type=str, default="")
    ap.add_argument("--arms", type=str, default="random,frontier")
    args = ap.parse_args()

    arcade = LocalArcade()
    specs = arcade.specs
    if args.games:
        wanted = {g.strip() for g in args.games.split(",") if g.strip()}
        specs = [s for s in specs if s.game_id.split("-")[0] in wanted]
        if not specs:
            print(f"no games matched {sorted(wanted)}")
            return 2

    arms = {
        "random": lambda gid, seed: run_random(arcade, gid, seed, args.steps),
        "frontier": lambda gid, seed: run_frontier(arcade, gid, seed, args.steps),
    }
    chosen = [a.strip() for a in args.arms.split(",") if a.strip() in arms]

    header = f"{'game':<7}{'n':>3}"
    for arm in chosen:
        header += f"{arm + ' lvl':>13}{arm + ' score':>13}{arm + ' act':>11}"
    print("=" * len(header))
    print(f"steps/game={args.steps}  seeds={args.seeds}  "
          f"arms={chosen}  games={len(specs)}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    totals: dict[str, list[float]] = {a: [] for a in chosen}
    level_totals: dict[str, int] = {a: 0 for a in chosen}
    t0 = time.perf_counter()

    for spec in specs:
        row = f"{spec.game_id.split('-')[0]:<7}{spec.n_levels:>3}"
        for arm in chosen:
            scores, levels, acts = [], 0, 0
            for seed in range(args.seeds):
                rec = arms[arm](spec.game_id, seed)
                scores.append(score_of(rec, spec.baseline_actions))
                levels += rec["levels"]
                acts += rec["actions_total"]
            mean_score = st.mean(scores) if scores else 0.0
            totals[arm].extend(scores)
            level_totals[arm] += levels
            row += f"{levels:>13}{mean_score:>13.3f}{acts:>11}"
        print(row)

    print("-" * len(header))
    summary = f"{'MEAN':<7}{'':>3}"
    for arm in chosen:
        summary += (f"{level_totals[arm]:>13}"
                    f"{st.mean(totals[arm]) if totals[arm] else 0.0:>13.3f}"
                    f"{'':>11}")
    print(summary)
    dt = time.perf_counter() - t0
    print(f"\nwall-clock {dt:.1f}s for {len(specs) * args.seeds * len(chosen)} runs "
          f"({len(specs) * args.seeds * len(chosen) * args.steps} steps max) "
          f"= {len(specs) * args.seeds * len(chosen) * args.steps / max(dt, 1e-9):.0f} steps/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

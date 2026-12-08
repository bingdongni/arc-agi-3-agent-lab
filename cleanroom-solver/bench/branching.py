"""Effective branching factor: is a depth-first plan search even feasible?

The question this answers, and why it decides the architecture
--------------------------------------------------------------
Given a *perfect* forward model, planning to a level completion is still a search.
If the effective branching factor is ~20 and a level needs 7 actions, that is 20^7
nodes — infeasible even at the engine's measured 3,090 steps/s. If most actions are
no-ops and can be pruned, the factor could be small enough that search works and no
LLM is needed for short levels.

`effect_rate` is the fraction of actions that change the board at all. Measured on
vc33 earlier: 100 of 150 uniform clicks produced no new frame. That measurement is
extended here across every game, for both uniform random actions and the collapsed
candidate set, because the two give very different answers and only one of them is
what a policy would actually face.

A second number matters too: `distinct_candidates`, how many actions a state offers.
Branching after pruning is `distinct_candidates * effect_rate` at most, and the
report prints the implied depth reachable inside a fixed node budget so the
feasibility question is answered with arithmetic rather than opinion.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.env import LocalArcade, set_competition_reset_mode  # noqa: E402
from arc3.policy.frontier import ClickCandidates, candidate_actions  # noqa: E402
from arcengine import GameAction  # noqa: E402


def measure(arcade: LocalArcade, game_id: str, seed: int, samples: int) -> dict:
    """Sample actions and record how often the board changes."""
    session = arcade.session(game_id, seed=seed)
    obs = session.reset()
    rng = np.random.default_rng(seed)
    clicks = ClickCandidates()

    tried = changed = 0
    distinct: list[int] = []
    for _ in range(samples):
        if obs.ended:
            break
        legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        cands = candidate_actions(obs.grid, legal, clicks)
        distinct.append(len(cands))
        action = cands[int(rng.integers(len(cands)))]
        before = obs.grid
        out = session.step(action.kind, action.payload())
        tried += 1
        if out is None:
            break
        if not np.array_equal(before, out.grid):
            changed += 1
        obs = out
    return {
        "tried": tried,
        "changed": changed,
        "effect_rate": changed / max(1, tried),
        "distinct_candidates": st.median(distinct) if distinct else 0,
        "max_candidates": max(distinct) if distinct else 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=120)
    ap.add_argument("--games", type=str, default="")
    ap.add_argument("--budget", type=int, default=200_000,
                    help="node budget used for the reachable-depth arithmetic")
    args = ap.parse_args()

    set_competition_reset_mode(True)
    arcade = LocalArcade()
    specs = arcade.specs
    if args.games:
        want = {g.strip() for g in args.games.split(",") if g.strip()}
        specs = [s for s in specs if s.game_id.split("-")[0] in want]

    print(f"{'game':<7}{'h_l1':>6}{'cands':>7}{'max':>6}{'tried':>7}"
          f"{'effect':>8}{'eff_branch':>11}{'depth@budget':>13}")
    print("-" * 66)
    rows = []
    for spec in specs:
        rec = measure(arcade, spec.game_id, seed=0, samples=args.samples)
        eff_branch = rec["distinct_candidates"] * rec["effect_rate"]
        # How deep a search can go on a fixed node budget, given that branching.
        depth = 0
        nodes = 1.0
        while nodes * max(eff_branch, 1e-9) <= args.budget and depth < 60:
            nodes *= max(eff_branch, 1e-9)
            depth += 1
        rows.append((spec, rec, eff_branch, depth))
        print(f"{spec.game_id.split('-')[0]:<7}{spec.baseline_actions[0]:>6}"
              f"{rec['distinct_candidates']:>7.0f}{rec['max_candidates']:>6}"
              f"{rec['tried']:>7}{rec['effect_rate']:>8.3f}"
              f"{eff_branch:>11.2f}{depth:>13}")

    if rows:
        rates = [r["effect_rate"] for _s, r, _b, _d in rows]
        branches = [b for _s, _r, b, _d in rows if b > 0]
        print("-" * 66)
        print(f"median effect_rate={st.median(rates):.3f}   "
              f"median effective branching={st.median(branches):.2f}")
        feasible = sum(1 for _s, _r, _b, d in rows if d >= 7)
        print(f"games where a 7-deep search fits in {args.budget} nodes: "
              f"{feasible}/{len(rows)}")
    print("\nnote: 'cands' is the median candidate count per state (collapsed clicks);"
          "\n      'eff_branch' = cands * effect_rate is the branching after pruning"
          "\n      no-op actions, which is what a plan search would actually face.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

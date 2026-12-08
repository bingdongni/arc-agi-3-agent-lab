"""Depth model: turns/game x per-turn hazard -> expected ARC-AGI-3 score.

Grounded in two measurements, not assumptions:

1. ``hazard.py`` on the recorded public run gives the per-request completion
   hazard. Calibrated so that at the observed ~59 requests/game:
       P(complete level 1)            ~= 0.91   -> ~25 requests/level
       P(complete a later level)      ~= 0.61   -> ~70 requests/level
   The hazard does NOT decay to zero late in the budget (0.011/req in the
   30-50 window vs 0.018/req in 0-20), so "abandon the tail" is a weak lever.

2. ``score_decomposition.py`` on the same runs gives the per-level efficiency
   ratio h_k/a_k. Observed: level 1 is usually *better* than human (capped at
   115), later levels land at 0.4-0.8.

The model answers one question with numbers: is it better to buy more turns per
game (throughput) or a higher per-turn hazard (stronger model / less wasted
turn)? Both multiply depth, and depth is worth ~4.8x efficiency (V9 section 1.5).

Usage:
    python depth_model.py BENCHMARK.json [--sims 20000]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

# (level-cost multiplier relative to the "level 1" cost)
LEVEL1_REQUESTS = 25.0     # calibrated: 1 - exp(-59/25) ~= 0.91
LATER_REQUESTS = 70.0      # calibrated: 1 - exp(-59/70) ~= 0.57  (observed 0.61)
# Deeper levels are harder, and the recorded runs have too few deep completions
# to measure that separately. Without a ramp the model assumes level 6 costs the
# same as level 2 and therefore over-predicts deep progress (it would report a
# near-saturated score once turns are plentiful). 0.15 is a deliberately
# conservative stand-in; sensitivity to it is printed at the end.
RAMP = 0.15


def load_shape(bench_path: Path) -> tuple[list[int], list[float], list[float]]:
    """Per-game level counts, level-1 efficiency, later-level efficiency."""
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    n_levels: list[int] = []
    eff_first: list[float] = []
    eff_later: list[float] = []
    for run in data.get("game_runs") or []:
        n = int(run.get("number_of_levels") or 0)
        base = list(run.get("base_actions_per_level") or [])
        acts = list(run.get("actions_per_level") or [])
        done = int(run.get("levels_completed") or 0)
        if n <= 0 or len(base) < n:
            continue
        n_levels.append(n)
        for k in range(done):
            a = acts[k] if k < len(acts) else 0
            if a <= 0 or not base[k]:
                continue
            ratio = base[k] / a  # h/a ; score = min(115, 100*ratio^2)
            (eff_first if k == 0 else eff_later).append(ratio)
    return n_levels, eff_first, eff_later


def simulate(
    n_levels: list[int],
    eff_first: list[float],
    eff_later: list[float],
    *,
    turns_per_game: float,
    hazard_scale: float,
    rng: random.Random,
    sims: int,
) -> float:
    scores: list[float] = []
    for _ in range(sims):
        n = rng.choice(n_levels)
        w_total = n * (n + 1) // 2
        used = 0.0
        total = 0.0
        done_w = 0
        for k in range(n):
            cost = (LEVEL1_REQUESTS if k == 0 else LATER_REQUESTS * (1.0 + RAMP * k)) / hazard_scale
            used += rng.expovariate(1.0 / cost)
            if used > turns_per_game:
                break
            ratio = rng.choice(eff_first if k == 0 else eff_later)
            total += (k + 1) * min(115.0, 100.0 * ratio * ratio)
            done_w += k + 1
        if done_w == 0:
            scores.append(0.0)
            continue
        score = total / w_total
        cap = done_w / w_total * 100.0
        scores.append(min(score, cap))
    return st.fmean(scores)


def main() -> int:
    global RAMP

    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark")
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ramp", type=float, default=RAMP,
                    help="per-level cost growth for levels after the first")
    args = ap.parse_args()

    RAMP = args.ramp

    n_levels, eff_first, eff_later = load_shape(Path(args.benchmark))
    print(f"games={len(n_levels)}  level-1 h/a samples={len(eff_first)}  later h/a samples={len(eff_later)}")
    if eff_first:
        print(f"  mean h/a level 1 = {st.fmean(eff_first):.2f}   (>=1.0 means at/above human)")
    if eff_later:
        print(f"  mean h/a later   = {st.fmean(eff_later):.2f}")
    print(f"\ncalibration: level-1 cost {LEVEL1_REQUESTS:.0f} req, later cost {LATER_REQUESTS:.0f} req\n")

    rng = random.Random(args.seed)
    turns = [40, 59, 90, 120, 160, 200]
    scales = [1.0, 1.5, 2.0]

    print(f"{'turns/game':>11s}" + "".join(f"{'hazard x' + str(s):>12s}" for s in scales))
    base = None
    for t in turns:
        row = []
        for s in scales:
            v = simulate(
                n_levels, eff_first, eff_later,
                turns_per_game=t, hazard_scale=s, rng=rng, sims=args.sims,
            )
            row.append(v)
        if t == 59:
            base = row[0]
        print(f"{t:>11d}" + "".join(f"{v:>12.2f}" for v in row))

    print("\nWHAT ONE UNIT OF EFFORT BUYS (mean score, 25-public-game scale)")
    r_throughput = simulate(n_levels, eff_first, eff_later,
                            turns_per_game=118, hazard_scale=1.0, rng=rng, sims=args.sims)
    r_hazard = simulate(n_levels, eff_first, eff_later,
                        turns_per_game=59, hazard_scale=2.0, rng=rng, sims=args.sims)
    print(f"  baseline (59 turns, hazard x1) : {base:6.2f}")
    print(f"  2x throughput (118 turns)      : {r_throughput:6.2f}   (+{r_throughput - base:.2f})")
    print(f"  2x hazard     (59 turns)       : {r_hazard:6.2f}   (+{r_hazard - base:.2f})")
    both = simulate(n_levels, eff_first, eff_later,
                    turns_per_game=118, hazard_scale=2.0, rng=rng, sims=args.sims)
    print(f"  both                           : {both:6.2f}   (+{both - base:.2f})")

    print("\n  SENSITIVITY TO THE (unmeasured) DEEP-LEVEL DIFFICULTY RAMP")
    for ramp in (0.0, 0.15, 0.35, 0.6):
        globals()["RAMP"] = ramp
        b = simulate(n_levels, eff_first, eff_later,
                     turns_per_game=59, hazard_scale=1.0, rng=random.Random(args.seed), sims=args.sims)
        t = simulate(n_levels, eff_first, eff_later,
                     turns_per_game=118, hazard_scale=1.0, rng=random.Random(args.seed), sims=args.sims)
        print(f"    ramp={ramp:<5.2f}  base(59)={b:6.2f}   2x throughput={t:6.2f}   (+{t - b:.2f})")

    print(
        "\n  READ THIS AS AN ORDERING, NOT A FORECAST. The model says depth responds\n"
        "  to BOTH turns/game and per-turn hazard roughly equally, and that both\n"
        "  dominate efficiency (V9 section 1.5: +5.94 vs +1.25). It cannot price\n"
        "  how much deeper the model actually gets -- that needs a GPU run."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

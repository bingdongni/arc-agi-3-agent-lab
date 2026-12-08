#!/usr/bin/env python3
"""Roofline for our serving shape, and what the measured 310 tok/s implies.

Decode of a dense-ish model is memory-bound: every generated token requires
reading all the weights once, no matter the batch. So

    tokens_per_second <= batch * (bandwidth_effective / weight_bytes)

This tool prints that bound for our model and hardware, compares it with the
throughput measured in the runs, and converts the gap into the thing that
actually matters -- requests per game, hence actions per game.

Every hardware number is a published spec, and the efficiency factor is the only
free parameter, so the conclusion is stated as a range rather than a point.

Usage:
    throughput_roofline.py [--batch 25] [--measured 310]
"""
from __future__ import annotations

import argparse

# Qwen3.8-27B in FP8: 27e9 parameters at 1 byte.
WEIGHT_BYTES = 27e9
# RTX PRO 6000 Blackwell: 96 GB GDDR7, published peak memory bandwidth.
PEAK_BANDWIDTH = 1.79e12          # bytes/s
# A kernel that reads weights once and is otherwise perfect rarely exceeds ~75%
# of peak; 50-75% brackets what is normally reported for decode.
EFFICIENCY = (0.50, 0.75)

# Measured aggregate throughput from the real runs (25 concurrent games).
MEASURED = {"c-conc25 / e-full @ C=25": 310.0, "b-baseline @ C=12": 208.3}

TOKENS_PER_REQUEST = 3692.0
ACTIONS_PER_REQUEST = 1.51        # P(acting) * E[actions|acting], e-full trace
COMPETITION_SECONDS = 500 * 60    # play window available to the 110-game run
N_GAMES = 110


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--measured", type=float, default=310.0)
    args = ap.parse_args()

    print("=" * 92)
    print("DECODE ROOFLINE FOR THE SERVING SHAPE")
    print("=" * 92)
    print(f"  weights                : {WEIGHT_BYTES/1e9:.0f} GB (27B params, FP8)")
    print(f"  peak bandwidth         : {PEAK_BANDWIDTH/1e12:.2f} TB/s")
    print(f"  time to read weights   : {WEIGHT_BYTES/PEAK_BANDWIDTH*1e3:.2f} ms")
    print(f"  batch                  : {args.batch} sequences")

    print(f"\n  {'efficiency':>12}{'tok/s bound':>14}{'vs measured':>14}")
    for eff in EFFICIENCY:
        bw = PEAK_BANDWIDTH * eff
        bound = args.batch * bw / WEIGHT_BYTES
        print(f"  {eff:>11.0%}{bound:>14,.0f}{bound/args.measured:>13.1f}x")
    bound_mid = args.batch * PEAK_BANDWIDTH * 0.6 / WEIGHT_BYTES
    print(f"\n  measured in the runs   : {args.measured:,.0f} tok/s "
          f"-> {args.measured/bound_mid:.0%} of a 60%-efficiency bound")

    print("\n" + "=" * 92)
    print("WHAT THE HEADROOM IS WORTH (competition: 110 games, ~8.3 h of play)")
    print("=" * 92)
    print(f"  {'assumption':<34}{'tok/s':>9}{'req/game':>10}{'act/game':>10}")
    for label, agg in (
        ("measured now", args.measured),
        ("+41.5% official sched-budget fix", args.measured * 1.415),
        ("60% of the 25-wide roofline", bound_mid),
        ("+41.5% then 60% roofline", bound_mid * 1.415),
    ):
        tokens = agg * COMPETITION_SECONDS
        req = tokens / TOKENS_PER_REQUEST / N_GAMES
        print(f"  {label:<34}{agg:>9,.0f}{req:>10.1f}{req*ACTIONS_PER_REQUEST:>10.1f}")

    print("\n  Score ceiling at a given actions/game, from the official human")
    print("  baselines (testbed/human_baseline_ceiling.py):")
    for a, ceiling in ((34, 2.32), (54, 3.87), (80, 8.70), (110, 13.59),
                       (143, 20.28)):
        print(f"    {a:>4} actions/game -> ceiling {ceiling:6.2f}")

    print("\n  READ THIS AS A BOUND, NOT A FORECAST. The bound ignores KV-cache")
    print("  reads, attention FLOPs, the SSM state, and every scheduling stall;")
    print("  real decode lands below it. It is still the right instrument, because")
    print("  the measured 310 tok/s is far enough under it that the gap cannot be")
    print("  explained by those terms alone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

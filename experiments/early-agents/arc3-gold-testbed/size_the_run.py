#!/usr/bin/env python3
"""Pick the concurrency for the competition run from measured engine facts.

Two constraints bind at the same time, and they pull in opposite directions:

  * **KV capacity** caps how many sequences can be resident, and every extra
    resident sequence makes the attention term of a decode step larger;
  * **waves** are what the capacity costs: with 110 games and only B resident,
    ceil(110/B) waves share one notebook, so each game sees runtime/waves.

So there is an optimum, and it is not "as high as possible". This tool sweeps it
using only numbers the engine itself reported:

  KV capacity         415,520 tokens      (vLLM, fp8, c-conc25)
  context per seq     2,410 -> 11,238     (from KV% x capacity / Running)
  weights             27 GB,  26-27B FP8
  bandwidth           1.79 TB/s peak, ~65% effective decode

Usage:
    size_the_run.py [--games 110] [--minutes 500]
"""
from __future__ import annotations

import argparse
import math

KV_CAPACITY_TOKENS = 415_520
KV_BYTES_PER_TOKEN = 16 * 4 * 256 * 2 * 1     # fp8, 16 full-attention layers
WEIGHT_BYTES = 27e9
BANDWIDTH = 1.79e12
EFFICIENCY = 0.65
TOKENS_PER_REQUEST = 3692.0
P_ACTING, E_ACTIONS = 0.60, 7.0               # full agent stack target
# Ceiling at a given actions/game, from the official human baselines.
CEILING = [(34, 2.32), (54, 3.87), (80, 8.70), (110, 13.59), (143, 20.28),
           (200, 32.41), (300, 49.92), (500, 71.20)]
REALISATION_AT_34, REALISATION_EXP = 0.77, -0.74


def ceiling(a: float) -> float:
    if a <= CEILING[0][0]:
        return CEILING[0][1] * a / CEILING[0][0]
    for (x0, y0), (x1, y1) in zip(CEILING, CEILING[1:]):
        if a <= x1:
            return y0 + (y1 - y0) * (a - x0) / (x1 - x0)
    return CEILING[-1][1] * a / CEILING[-1][0]


def realisation(a: float) -> float:
    return REALISATION_AT_34 * (a / 34.8) ** REALISATION_EXP


def serve(batch: int, context: int) -> float:
    """Aggregate tok/s for `batch` resident sequences at `context` tokens each."""
    step = (WEIGHT_BYTES + KV_BYTES_PER_TOKEN * batch * context) / (BANDWIDTH * EFFICIENCY)
    return batch / step


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=110)
    ap.add_argument("--minutes", type=float, default=500.0)
    ap.add_argument("--context", type=int, default=0,
                    help="context per sequence; 0 sweeps a range")
    args = ap.parse_args()
    runtime = args.minutes * 60

    print("=" * 100)
    print("SIZING THE RUN FROM MEASURED ENGINE FACTS")
    print("=" * 100)
    print(f"  KV capacity {KV_CAPACITY_TOKENS:,} tokens (fp8, vLLM-reported); "
          f"{args.games} games; {args.minutes:.0f} min")
    contexts = [args.context] if args.context else [4_000, 6_000, 8_000, 11_238]
    for ctx in contexts:
        kv_cap = KV_CAPACITY_TOKENS // ctx
        print(f"\n  --- context {ctx:,} tokens/sequence"
              f"  ->  KV allows {kv_cap} resident sequences ---")
        print(f"  {'B':>5}{'waves':>7}{'window/game':>13}{'agg tok/s':>11}"
              f"{'req/game':>10}{'act/game':>10}{'score':>8}")
        best = None
        for b in (10, 16, 22, 25, 30, 37, 45, 55, 68, 80, 110):
            if b > kv_cap:
                break
            agg = serve(b, ctx)
            waves = math.ceil(args.games / b)
            window = runtime / waves
            tokens = agg * runtime
            req = tokens / TOKENS_PER_REQUEST / args.games
            a = req * P_ACTING * E_ACTIONS
            score = ceiling(a) * realisation(a)
            print(f"  {b:>5}{waves:>7}{window/60:>12.0f}m{agg:>11,.0f}"
                  f"{req:>10.1f}{a:>10.0f}{score:>8.2f}")
            if best is None or score > best[0]:
                best = (score, b, agg, a)
        if best:
            print(f"  BEST at B={best[1]}: {best[2]:,.0f} tok/s, "
                  f"{best[3]:.0f} actions/game -> {best[0]:.2f}")

    print("\n  READING")
    print("  * Throughput rises with B (more sequences amortise the one weight")
    print("    read per step) and falls with context (the attention term grows");
    print("    with both). Waves fall with B. The optimum trades the two.")
    print("  * The KV ceiling is what forces waves at all: 110 sequences at")
    print("    11,238 tokens would need 1.24M tokens of KV and only 415,520 exist.")
    print("  * Shrinking per-sequence context therefore buys twice -- a smaller")
    print("    attention term AND a higher resident ceiling -- which is why")
    print("    bounding context (not raising concurrency) is the lever to reach.")
    print("  * Everything here is a model. It was validated to 101% / 72% against")
    print("    the run's own vLLM log on the two terms it contains, and it omits")
    print("    the SSM state, preemption and scheduling stalls, so treat the")
    print("    numbers as comparative, not absolute.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

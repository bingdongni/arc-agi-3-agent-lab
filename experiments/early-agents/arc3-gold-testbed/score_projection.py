#!/usr/bin/env python3
"""Project the competition score from the serving model, with explicit error bars.

The chain is fully measured now, so it is written down rather than estimated:

  serving model (validated to 101% / 72% against the run's own vLLM log)
      -> aggregate tok/s
      -> requests per game
      -> actions per game      (needs P(acting) and E[actions|acting] from traces)
      -> score

The last step has two instruments and they disagree at the top end, which is the
honest state of knowledge:

  * power law  0.0808 * A^0.833, fitted on three real runs at A = 34.8/58.2/150.8;
  * human-baseline ceiling, exact from the official per-level h_k, times a
    realisation factor r(A) fitted on the same three runs.

The power law extrapolates badly (it has no upper bound); the ceiling saturates.
Reporting both, and the realisation factor that is itself the dominant unknown,
is more useful than picking one and sounding precise.

Usage:
    score_projection.py [--games 110] [--minutes 500]
"""
from __future__ import annotations

import argparse

# --- serving model (testbed/serve_model.py) -------------------------------
WEIGHT_BYTES = 27e9
BANDWIDTH = 1.79e12
EFFICIENCY = 0.65
KV_BYTES_PER_TOKEN = 16 * 4 * 256 * 2 * 1     # fp8, 16 full-attention layers

# --- agent conversion (trace `counters`) ---------------------------------
TOKENS_PER_REQUEST = 3692.0
P_ACTING_NOW, E_ACTIONS_NOW = 0.375, 4.01     # e-full trace
P_ACTING_FULL, E_ACTIONS_FULL = 0.60, 7.0     # with the stack in section 12-14

# --- score instruments ----------------------------------------------------
def power_law(a: float) -> float:
    return 0.0808 * a ** 0.833


CEILING_POINTS = [(34, 2.32), (54, 3.87), (80, 8.70), (110, 13.59),
                  (143, 20.28), (200, 32.41), (300, 49.92), (500, 71.20)]


def ceiling(a: float) -> float:
    pts = CEILING_POINTS
    if a <= pts[0][0]:
        return pts[0][1] * a / pts[0][0]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if a <= x1:
            return y0 + (y1 - y0) * (a - x0) / (x1 - x0)
    return pts[-1][1] * a / pts[-1][0]


# realisation r(A) = measured score / ceiling, fitted on the three real runs:
#   A=34.8 -> 1.785 vs ceiling 2.32  -> r=0.77
#   A=58.2 -> 2.381 vs ceiling ~4.30 -> r=0.55
#   A=150.8 -> 5.260 vs ceiling 20.28 -> r=0.26
REALISATION_AT_34 = 0.77
REALISATION_EXPONENT = -0.74


def realisation(a: float) -> float:
    return REALISATION_AT_34 * (a / 34.8) ** REALISATION_EXPONENT


def tok_s(batch: int, context: int) -> float:
    step = (WEIGHT_BYTES + KV_BYTES_PER_TOKEN * batch * context) / (BANDWIDTH * EFFICIENCY)
    return batch / step


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=110)
    ap.add_argument("--minutes", type=float, default=500.0)
    ap.add_argument("--context", type=int, default=12_000)
    args = ap.parse_args()
    runtime = args.minutes * 60

    print("=" * 100)
    print("SCORE PROJECTION CHAIN")
    print("=" * 100)
    print(f"  {args.games} games, {args.minutes:.0f} min, context {args.context:,} tok/seq")
    print(f"  serving-step model: {WEIGHT_BYTES/1e9:.0f} GB weights + "
          f"{KV_BYTES_PER_TOKEN/1024:.0f} KB/tok/seq x batch x context")
    print(f"\n  {'config':<34}{'tok/s':>8}{'req/game':>10}{'act/game':>10}"
          f"{'power law':>11}{'ceiling*r':>11}")
    rows = [
        ("measured now (C=25, decay to 310)", 310.0, False),
        ("C=25, no decay (model)", tok_s(25, args.context), False),
        ("C=110 one wave (model)", tok_s(110, args.context), False),
        ("C=110 + MTP x1.3 + sched x1.2", tok_s(110, args.context) * 1.3 * 1.2, False),
    ]
    for label, agg, _ in rows:
        req = agg * runtime / TOKENS_PER_REQUEST / args.games
        a_now = req * P_ACTING_NOW * E_ACTIONS_NOW
        a_full = req * P_ACTING_FULL * E_ACTIONS_FULL
        print(f"  {label:<34}{agg:>8,.0f}{req:>10.1f}{a_now:>10.0f}"
              f"{power_law(a_now):>11.2f}{ceiling(a_now)*realisation(a_now):>11.2f}")
        print(f"  {'  + agent stack (P .60, E 7.0)':<34}{'':>8}{'':>10}{a_full:>10.0f}"
              f"{power_law(a_full):>11.2f}{ceiling(a_full)*realisation(a_full):>11.2f}")

    print("\n  two instruments, deliberately both shown:")
    print("    power law   -- fitted on 3 runs, no upper bound, extrapolates badly")
    print("    ceiling*r   -- official human baselines, times measured realisation")
    print("  they agree up to ~150 actions/game and diverge after; treat the")
    print("  ceiling model as the more trustworthy one once they split.")

    print("\n  realisation is the dominant unknown: r(A) falls 0.77 -> 0.55 -> 0.26")
    print("  over the three measured runs, i.e. extra budget buys progressively")
    print("  less. That decline is the depth problem (sections 10 and 14), not a")
    print("  serving problem, and no serving flag fixes it.")

    print("\n  CAVEATS THAT CANNOT BE REMOVED OFFLINE")
    print("   * the 110 eval games are documented as harder than the 25")
    print("     demonstration games these constants come from;")
    print("   * MTP's acceptance rate and the scheduling-budget gain are taken from")
    print("     vendor posts about other models, not measured here;")
    print("   * P(acting) and E[actions|acting] under the new agent levers are")
    print("     hypotheses until a run reports them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

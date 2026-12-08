#!/usr/bin/env python3
"""Convert a local 25-game run into an honest competition projection.

Why this exists
---------------
The local runs play the 25 *demonstration* games, which the organisers describe
as "much easier" than the eval set and explicitly NOT the eval set (Chollet:
"demonstration set, not eval set nor training set"). A competition rerun plays
110 unseen games inside the same notebook, so the per-game budget is diluted by
~110/25. That dilution -- not a distribution shift -- explains the community's
reported local->LB discounts (local 11.04 -> LB 2.71, ratio 4.07 vs 4.4).

Model (every factor measured from the event traces' `counters` record):

    generated_tokens  = agg_tok_s * runtime_s
    requests          = generated_tokens / tokens_per_request
    actions           = requests * P(acting) * E[actions | acting]
    actions_per_game  = actions / n_games
    score             = c * actions_per_game ** p

The three multiplicative levers are therefore

    1. tokens/request   (88% of generation is [THINKING])  -> scales requests
    2. P(acting)        (37-46%; the rest inspect only)    -> scales actions
    3. E[actions|acting](4.0-5.2)                          -> scales actions

2 and 3 do not cost reasoning depth, which is why they are the interesting ones.

Usage:
    competition_budget.py [--n-games 110] [--minutes 500]
"""
from __future__ import annotations

import argparse
import math

# Anchor: c-conc25 calibration, used only for the score power law.
ANCHOR_APG = [58.2, 150.8]
ANCHOR_SCORE = [2.381, 5.260]

TOKENS_PER_REQUEST = 3692.0


def fit_power_law(xs: list[float], ys: list[float]) -> tuple[float, float]:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    p = sum((x - mx) * (y - my) for x, y in zip(lx, ly)) / sum(
        (x - mx) ** 2 for x in lx
    )
    return math.exp(my - p * mx), p


def project(n_games: int, minutes: float, agg_tok_s: float, tokens_per_request: float,
            p_acting: float, acts_per_acting: float, c: float, p: float) -> dict:
    runtime_s = minutes * 60.0
    tokens = agg_tok_s * runtime_s
    requests = tokens / tokens_per_request
    actions = requests * p_acting * acts_per_acting
    apg = actions / n_games
    return {
        "runtime_s": runtime_s, "tokens": tokens, "requests": requests,
        "actions": actions, "apg": apg, "score": c * apg ** p,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-games", type=int, default=110)
    ap.add_argument("--minutes", type=float, default=500.0)
    ap.add_argument("--agg-tok-s", type=float, default=309.8)
    ap.add_argument("--tokens-per-request", type=float, default=TOKENS_PER_REQUEST)
    ap.add_argument("--p-acting", type=float, default=0.375,
                    help="fraction of LLM requests that execute >=1 action")
    ap.add_argument("--acts-per-acting", type=float, default=4.01)
    args = ap.parse_args()

    c, p = fit_power_law(ANCHOR_APG, ANCHOR_SCORE)
    print("=" * 94)
    print("COMPETITION BUDGET PROJECTION")
    print("=" * 94)
    print(f"  score power law (fit on c-conc25 + e-full): "
          f"score = {c:.4f} * actions_per_game^{p:.3f}")
    print(f"  measured tokens/request : {args.tokens_per_request:.0f}"
          f"   (thinking is 88% of it)")
    print(f"  measured P(acting)      : {args.p_acting:.3f}"
          f"   -> {1-args.p_acting:.1%} of requests inspect only")
    print(f"  measured actions/acting : {args.acts_per_acting:.2f}")

    base = project(args.n_games, args.minutes, args.agg_tok_s,
                   args.tokens_per_request, args.p_acting, args.acts_per_acting, c, p)
    print(f"\n  notebook play time {args.minutes:.0f} min, "
          f"aggregate {args.agg_tok_s:.0f} tok/s at C=25")
    print(f"  generated tokens        : {base['tokens']/1e6:.2f} M")
    print(f"  LLM requests            : {base['requests']:,.0f}")
    print(f"  requests per game       : {base['requests']/args.n_games:6.1f}")
    print(f"  actions total / per game: {base['actions']:,.0f} / {base['apg']:.1f}")
    print(f"\n  >>> PROJECTED {args.n_games}-GAME SCORE : {base['score']:6.3f}")

    demo = project(25, args.minutes, args.agg_tok_s, args.tokens_per_request,
                   args.p_acting, args.acts_per_acting, c, p)
    print(f"\n  the same budget on the 25 demonstration games would give "
          f"{demo['apg']:.0f} actions/game -> {demo['score']:.3f}")
    print("  that gap is the whole illusion; it is not a distribution shift.")

    rows = [
        ("baseline (e-full ratios)", 1.0, args.p_acting, args.acts_per_acting, 1.0),
        ("thinking capped ~1/2", 1.0 / (1 - 1846 / args.tokens_per_request),
         args.p_acting, args.acts_per_acting, 1.0),
        ("thinking capped ~1/3", 1.0 / (1 - 2461 / args.tokens_per_request),
         args.p_acting, args.acts_per_acting, 1.0),
        ("P(acting) 0.375 -> 0.60", 1.0, 0.60, args.acts_per_acting, 1.0),
        ("E[actions|acting] 4.0 -> 8.0", 1.0, args.p_acting, 8.0, 1.0),
        ("actions/acting -> batch-8 policy", 1.0, 0.55, 8.0, 1.0),
        ("throughput +50%", 1.0, args.p_acting, args.acts_per_acting, 1.5),
        ("throughput +100%", 1.0, args.p_acting, args.acts_per_acting, 2.0),
        ("ALL: think/3 + P 0.60 + E 8.0 + agg x1.5", 1.0 / (1 - 2461 / args.tokens_per_request),
         0.60, 8.0, 1.5),
    ]
    print(f"\n  {'lever':<44}{'requests/g':>12}{'acts/g':>9}{'score':>9}")
    for label, req_mult, p_act, apact, agg_mult in rows:
        r = project(args.n_games, args.minutes, args.agg_tok_s * agg_mult,
                    args.tokens_per_request / req_mult, p_act, apact, c, p)
        print(f"  {label:<44}{r['requests']/args.n_games:>12.1f}"
              f"{r['apg']:>9.1f}{r['score']:>9.3f}")

    print("\n  Levers 2 and 3 raise actions without spending reasoning depth, and")
    print("  per the scoring formula actions on levels you never complete cost")
    print("  nothing: only actions on *completed* levels are scored. Batching")
    print("  aggressively is therefore cheap on unconquered levels.")
    print("\n  READ THIS AS A CEILING: the 110 eval games are documented as harder")
    print("  than the demonstration set, so with equal budgets the real number is")
    print("  lower. Offline levels do not predict the leaderboard; submit to measure.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

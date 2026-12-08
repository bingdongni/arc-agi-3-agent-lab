#!/usr/bin/env python3
"""What score is reachable with N actions per game, given the human baselines?

The projection used so far extrapolated a 2-point power law fitted on
demonstration runs. That is weak evidence. There is a much better instrument
already on disk: the official per-level human action baselines `h_k`.

The scoring formula is

    s_k = min(115, (h_k / a_k)**2 * 100)
    score_g = min( sum_{k<=m} k*s_k / sum_{k<=L} k , (sum_{k<=m} k / sum_{k<=L} k)*100 )

so with a budget of A actions you choose how deep to go. This solves that
allocation exactly (at human parity, a_k = h_k, giving s_k = 100) and reports the
best achievable score as a function of A. That converts "we need 143 actions/game"
from an extrapolation into an arithmetic bound, and it separates two very
different problems:

  * not enough actions at all  -> raise actions per request;
  * enough actions but spent on levels never completed -> they are free in score
    terms, so the loss is purely the budget they consume.

Usage:
    human_baseline_ceiling.py <run_dir_or_benchmark.json> [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load_benchmark(path: Path) -> dict | None:
    if path.is_file() and path.name.endswith(".json"):
        return json.loads(path.read_text(encoding="utf-8"))
    for cand in (path / "benchmark.json", path / "kaggle_output" / "benchmark.json"):
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    return None


def baselines(bm: dict) -> list[tuple[str, list[int], int]]:
    """[(game, [h_1..h_L], L)] from `game_runs`."""
    out = []
    for run in bm.get("game_runs") or []:
        game = str(run.get("game_id") or run.get("name") or "?")
        base = run.get("base_actions_per_level") or run.get("human_actions_per_level")
        if not base:
            for key in ("card", "scorecard", "record", "result"):
                sub = run.get(key)
                if isinstance(sub, dict):
                    base = sub.get("base_actions_per_level")
                    if base:
                        break
        if isinstance(base, list) and base:
            hs = [int(x) for x in base if isinstance(x, (int, float)) and x > 0]
            if hs:
                out.append((game, hs, len(hs)))
    return out


def best_score(hs: list[int], budget: int) -> tuple[float, int, float]:
    """Best achievable score for one game with `budget` actions.

    Going deeper is always better when affordable (weight k grows), so the
    optimum is a prefix of levels; beyond the point where the score cap binds the
    remaining budget is simply unused.
    """
    L = len(hs)
    total_w = L * (L + 1) / 2
    best = 0.0
    best_m = 0
    spend = 0
    for m in range(1, L + 1):
        spend = sum(hs[:m])
        if spend > budget:
            break
        w = m * (m + 1) / 2
        cap = 100.0 * w / total_w
        best = cap
        best_m = m
    return best, best_m, spend


def main() -> int:
    for arg in sys.argv[1:]:
        p = Path(arg)
        bm = load_benchmark(p)
        if bm is None:
            print(f"{arg}: no benchmark.json")
            continue
        rows = baselines(bm)
        if not rows:
            print(f"{p.name}: no base_actions_per_level found; keys="
                  f"{list((bm.get('game_runs') or [{}])[0])[:12]}")
            continue
        n = len(rows)
        print("=" * 92)
        print(f"{p.name}   games with human baselines: {n}")
        print("=" * 92)
        print(f"{'game':<18}{'L':>3}{'h_k (human actions per level)'}")
        for game, hs, L in sorted(rows, key=lambda r: -r[2])[:26]:
            print(f"{game:<18}{L:>3}  {hs}")

        all_h = [h for _g, hs, _L in rows for h in hs]
        print(f"\n  human actions/level: min={min(all_h)} median="
              f"{sorted(all_h)[len(all_h)//2]} max={max(all_h)}")

        print(f"\n  {'actions/game':>13}{'mean score':>12}{'median m':>10}"
              f"{'games at max depth':>20}")
        for budget in (34, 54, 80, 110, 143, 200, 300, 500, 1000):
            scores, ms = [], []
            for _g, hs, _L in rows:
                s, m, _sp = best_score(hs, budget)
                scores.append(s)
                ms.append(m)
            full = sum(1 for _g, hs, _L in rows if best_score(hs, budget)[1] == len(hs))
            print(f"{budget:>13}{sum(scores)/n:>12.3f}"
                  f"{sorted(ms)[len(ms)//2]:>10}{full:>20}")

        print("\n  Reference measured locally: c-conc25 58.2 actions/game -> 2.381;"
              "\n  e-full 150.8 -> 5.260. Competition budget is ~34-54 actions/game.")
        print("  CAVEAT: this is the ceiling at EXACT human parity. Real play is")
        print("  at a_k >= h_k on some levels, so the achieved score is lower.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

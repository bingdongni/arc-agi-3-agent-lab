#!/usr/bin/env python3
"""How many actions per game does the gold line actually need?

Two runs give 50 (game, actions, score) points. A power law fit over that
cross-section is far better evidence than a 2-point wallclock extrapolation,
because it uses the *within-run* spread (9 to 174 actions) rather than assuming
how score scales with elapsed time.

Also reports the zero-level games, which are the population a "更多动作"策略
actually has to convert.

Usage:
    actions_to_gold.py <run_dir_or_log> [more ...]
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

GAME_RE = re.compile(
    r"^([a-z0-9]{4}-[0-9a-f]{8}):\s*score=([\d.]+),\s*levels=([\d.]+)/(\d+),\s*"
    r"actions=(\d+),\s*tokens=(\d+)"
)


def final_table(path: Path) -> list[tuple[str, float, float, int, int, int]]:
    rows, cur = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip().lstrip(",")
            if not s.startswith("{"):
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            d = str(rec.get("data", "")).strip()
            m = GAME_RE.match(d)
            if m:
                cur.append((m.group(1), float(m.group(2)), float(m.group(3)),
                            int(m.group(4)), int(m.group(5)), int(m.group(6))))
            elif cur:
                rows, cur = cur, []
    if cur:
        rows = cur
    return rows


def fit(pts: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares log-log fit -> (c, p) with score = c * actions**p."""
    pts = [(a, s) for a, s in pts if a > 0 and s > 0]
    n = len(pts)
    xs = [math.log(a) for a, _ in pts]
    ys = [math.log(s) for _, s in pts]
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    p = num / den
    c = math.exp(my - p * mx)
    return c, p


def main() -> int:
    pooled: list[tuple[float, float]] = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            cand = sorted(p.glob("*.log"))
            if not cand:
                print(f"  {p.name}: no log found")
                continue
            p = cand[0]
        rows = final_table(p)
        if not rows:
            print(f"  {p.name}: no per-game table")
            continue
        label = p.parent.name or p.name
        print(f"\n===== {label} ({len(rows)} games) =====")
        zero = [r for r in rows if r[2] == 0]
        print(f"  zero-level games: {len(zero)}/{len(rows)}  "
              f"({', '.join(r[0][:4] for r in zero)})")
        print(f"  actions: min={min(r[4] for r in rows)} "
              f"med={sorted(r[4] for r in rows)[len(rows)//2]} "
              f"max={max(r[4] for r in rows)}")
        c, pw = fit([(r[4], r[1]) for r in rows])
        print(f"  within-run fit: score = {c:.4f} * actions^{pw:.3f}")
        pooled.extend((r[4], r[1]) for r in rows)

    if len(pooled) < 6:
        return 1
    c, p = fit(pooled)
    print(f"\n===== POOLED FIT over {len(pooled)} game-points =====")
    print(f"  score = {c:.4f} * actions_per_game^{p:.3f}")
    print(f"\n  actions/game needed:")
    for target in (3.0, 5.05, 6.0, 7.0, 8.0, 10.0):
        need = (target / c) ** (1 / p)
        print(f"    score {target:>5.2f}  ->  {need:7.1f} actions/game")
    print("\n  READ THIS AS A SHAPE, NOT A FORECAST: the fit mixes runs that "
          "differ in\n  wallclock and concurrency, and score is bounded above "
          "by the level weights,\n  so the exponent flattens at the top end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

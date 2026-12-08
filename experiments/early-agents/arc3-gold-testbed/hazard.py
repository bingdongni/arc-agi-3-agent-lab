"""Empirical per-level completion hazard from req_levels.py output.

Durations are LLM requests spent on a level until it is completed (event) or
until the game's recording ends (censored). Kaplan-Meier survival and a
binned hazard are printed separately for the first level of a game and for
later levels, because the first level has to discover the mechanics while
later ones can reuse them.

Usage: bash run.sh hazard.py ../runs/req_levels_wuliao0.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
first: list[tuple[int, bool]] = []
later: list[tuple[int, bool]] = []
for g, v in data.items():
    marks, total = list(v["marks"]), int(v["requests"])
    prev = 0
    for i, m in enumerate(marks):
        (first if i == 0 else later).append((m - prev, True))
        prev = m
    tail = total - prev
    if tail > 0:
        (first if not marks else later).append((tail, False))


def km(samples: list[tuple[int, bool]], bins=(0, 10, 20, 30, 40, 50, 61)) -> None:
    n = len(samples)
    events = sum(1 for _, e in samples if e)
    print(f"  n={n} events={events} censored={n - events}")
    print(f"  {'window':>8s} {'at risk':>8s} {'events':>7s} {'hazard/req':>11s}  S(end)")
    surv = 1.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        at_risk = [d for d, e in samples if d > lo]
        ev = [d for d, e in samples if e and lo < d <= hi]
        # exposure: requests spent inside the window by those at risk
        exposure = sum(min(d, hi) - lo for d in at_risk)
        h = len(ev) / exposure if exposure else float("nan")
        surv *= (1 - h) ** (hi - lo) if exposure else 1.0
        print(f"  {lo:>3d}-{hi:<4d} {len(at_risk):>8d} {len(ev):>7d} {h:>11.4f}  {surv:.3f}")


print("first level of a game:")
km(first)
print("later levels:")
km(later)

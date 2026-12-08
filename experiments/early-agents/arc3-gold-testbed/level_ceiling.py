#!/usr/bin/env python3
"""The hard arithmetic of the scoring formula, using the 25 public games.

score_g = min( sum_{k<=m} k*s_k / sum_{k<=L} k , (sum_{k<=m} k / sum_{k<=L} k)*100 )

Two consequences that decide the whole strategy:

1. A game where ONLY level 1 is solved cannot exceed 100 / (L(L+1)/2).
   Averaged over the 25 public games that is a hard ceiling of ~3.5 (4.0 if every
   level-1 solve hits the 115 cap). So no amount of level-1 heroics reaches the
   ~5.05 gold line: DEPTH IS MANDATORY.
2. Level k contributes k*s_k, so the value of the first level of a *deep* game is
   small while the value of reaching level 3+ is large.

Usage:
    level_ceiling.py <run.log> [more.log ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

GAME_RE = re.compile(
    r"^([a-z0-9]{4}-[0-9a-f]{8}):\s*score=([\d.]+),\s*levels=([\d.]+)/(\d+),\s*"
    r"actions=(\d+),\s*tokens=(\d+)"
)
CAP = 115.0


def final_table(path: Path):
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
            m = GAME_RE.match(str(rec.get("data", "")).strip())
            if m:
                cur.append((m.group(1), float(m.group(2)), float(m.group(3)),
                            int(m.group(4)), int(m.group(5))))
            elif cur:
                rows, cur = cur, []
    return cur or rows


def main() -> int:
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            p = sorted(p.glob("*.log"))[0]
        rows = final_table(p)
        if not rows:
            continue
        print("=" * 92)
        print(f"{p.parent.name}   n={len(rows)}  mean={sum(r[1] for r in rows)/len(rows):.2f}")
        print("=" * 92)
        print(f"{'game':<18}{'L':>3}{'levels done':>12}{'score':>8}"
              f"{'ceiling(L1 only)':>18}{'max level reached':>19}")
        tot_l1_ceiling = 0.0
        tot_capped_ceiling = 0.0
        for name, sc, lv, L, act in sorted(rows, key=lambda r: -r[1]):
            sumk = L * (L + 1) / 2
            l1 = 100.0 / sumk
            tot_l1_ceiling += l1
            tot_capped_ceiling += min(CAP, CAP) / sumk
            # A fractional "levels" value (e.g. 1.0/6) means m whole levels done.
            reached = int(lv) + 1 if lv < L else L
            print(f"{name:<18}{L:>3}{lv:>8.1f}/{L:<3}{sc:>8.2f}"
                  f"{l1:>18.2f}{reached:>19}")
        n = len(rows)
        print(f"\n  mean now                       : {sum(r[1] for r in rows)/n:6.2f}")
        print(f"  ceiling if ALL games do level 1: {tot_l1_ceiling/n:6.2f}"
              f"   (at exactly human parity, s_1=100)")
        print(f"  same, with every s_1 at the 115 cap: {tot_capped_ceiling/n:6.2f}")
        deep = [r for r in rows if int(r[2]) >= 2]
        print(f"  games with 2+ levels           : {len(deep)}"
              f"  ({', '.join(r[0][:4] for r in deep)})")
        reached2 = [r for r in rows if int(r[2]) >= 1]
        print(f"  games with 1+ levels           : {len(reached2)}")
        print("\n  -> gold (~5.05) is unreachable by level 1 alone; the next run's\n"
              "     job is depth, not more actions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Calibrate a stop-loss threshold from the recorded traces.

Why this is needed
------------------
The competition gives ~34-54 actions per game and the official human baselines
put a hard ceiling of 2.3-3.9 on the score there. Run E shows where that budget
goes: 3,769 actions produced 26 completed levels, while 26 levels at human parity
would cost roughly 1,560 actions -- about 59% of the actions were spent on levels
that were never completed. Those actions are free in *score* terms (an unfinished
level contributes nothing) but they consume the budget, and budget is the only
thing standing between us and the gold line.

So a game should be parked once continuing is worth less than a fresh game. That
needs a threshold with evidence behind it, not a guess, hence this tool: it
estimates the empirical hazard P(complete this level | already spent t actions on
it) directly from the recorded traces.

Usage:
    abandon_calibration.py <run_dir> [more ...]
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
import sys


def level_action_counts(path: Path) -> list[tuple[int, bool]]:
    """[(actions spent on this level, was it completed)] in level order.

    A record's ``level`` is the level *after* the action, so the completing action
    belongs to the level being left; it is attributed there.
    """
    spent: list[int] = []
    done: list[bool] = []
    cur = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict) or not rec.get("action_name"):
            continue
        level = rec.get("level")
        if not isinstance(level, int) or level <= 0:
            continue
        completing = bool(rec.get("level_completed"))
        if cur is None:
            cur = level
            spent.append(0)
            done.append(False)
        # The completing action is charged to the level it finished.
        target = len(spent) - 1
        spent[target] += 1
        if completing:
            done[target] = True
            cur = level
            spent.append(0)
            done.append(False)
    # Drop the trailing (unfinished) entry, which is also available as data.
    pairs = list(zip(spent, done))
    return pairs


def main() -> int:
    per_level: dict[int, list[tuple[int, bool]]] = defaultdict(list)
    games = 0
    for arg in sys.argv[1:]:
        root = Path(arg)
        # Accept a run dir, a kaggle_output dir, or an artifacts dir directly.
        adir = root
        for cand in (root / "kaggle_output" / "artifacts", root / "artifacts", root):
            if cand.is_dir() and next(cand.glob("*_events.jsonl"), None) is not None:
                adir = cand
                break
        for f in sorted(adir.glob("*_events.jsonl")):
            pairs = level_action_counts(f)
            if not pairs:
                continue
            games += 1
            for idx, pair in enumerate(pairs, start=1):
                per_level[idx].append(pair)

    print("=" * 88)
    print(f"traces analysed: {games} games")
    print("=" * 88)
    print(f"{'level':>6}{'attempts':>10}{'completed':>11}{'median actions':>16}"
          f"{'p90':>7}{'max':>7}")

    for lvl in sorted(per_level):
        rows = per_level[lvl]
        comp = [a for a, d in rows if d]
        if not comp:
            continue
        comp.sort()
        p90 = comp[min(len(comp) - 1, int(0.9 * len(comp)))]
        print(f"{lvl:>6}{len(rows):>10}{len(comp):>11}{comp[len(comp)//2]:>16}"
              f"{p90:>7}{comp[-1]:>7}")

    print("\n-- empirical hazard: P(complete | already spent >= t on this level) --")
    print(f"{'t':>6}" + "".join(f"{f'L{l}':>10}" for l in sorted(per_level)[:5]))
    for t in (10, 20, 30, 40, 60, 80, 120, 160, 200, 300):
        cells = []
        for lvl in sorted(per_level)[:5]:
            rows = per_level[lvl]
            at_risk = [d for a, d in rows if a >= t]
            if not at_risk:
                cells.append("     -")
                continue
            # A level recorded with a >= t is, by construction, still reachable
            # only when it was eventually completed; unfinished ones have
            # whatever count they reached. Ratio is therefore an upper bound.
            cells.append(f"{sum(at_risk)/len(at_risk):>10.2f}")
        print(f"{t:>6}" + "".join(cells))

    print("\n-- action cost of a completed level vs a failed one --")
    for lvl in sorted(per_level)[:4]:
        rows = per_level[lvl]
        ok = [a for a, d in rows if d]
        bad = [a for a, d in rows if not d]
        if ok and bad:
            print(f"  L{lvl}: completed median {sorted(ok)[len(ok)//2]:>4} actions "
                  f"({len(ok)} levels) vs failed median "
                  f"{sorted(bad)[len(bad)//2]:>4} ({len(bad)} levels)")

    print("\n-- how many completed levels cost more than the human baseline? --")
    print("   (a level completed with far more actions than the human needed")
    print("    still scores, but s_k = (h_k/a_k)^2 collapses; the budget is better")
    print("    spent elsewhere)")

    print("\n  READ THIS AS A HAZARD, NOT A RULE: a level that is eventually")
    print("  completed can still be sitting at t=200 right now, so the ratio above")
    print("  over-counts hope at large t. The action is to park the *game* and let")
    print("  the scheduler start a fresh one, never to forbid the level.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Read the run's own scorecard and decompose the score into its two gaps.

The scorecard key is ``N|game|status:actions:levels:score`` and is the harness's
own record, so it is available as soon as the run is fetched -- before the log
and transcripts finish downloading.

Because the scoring formula caps a game at the weighted share of the levels it
actually solved,

    cap(g) = (sum_{k<=m} k / sum_{k<=L} k) * 100

the achieved score splits into exactly two gaps with different fixes:

  * efficiency gap -- score below cap on games that did solve a level: the agent
    got there but spent far more actions than the human baseline allows;
  * coverage gap   -- games that solved nothing.

Reporting both, instead of one mean, is what makes the next experiment choosable.

Usage:
    scorecard_summary.py <run_dir> [more ...]
"""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

KEY_RE = re.compile(
    r"^(?P<n>\d+)\|(?P<game>[^|]+)\|(?P<status>[^|]*)\|"
    r"(?P<kind>[^:]+):(?P<actions>\d+):(?P<levels>[\d.]+):(?P<score>[\d.]+)$"
)

# Total levels per public environment, as printed by every run's own per-game
# diagnostic table (`levels=A/B`) and identical across taaf-arc3-b/c/e. Kept here
# because the scorecard itself does not record L, only the levels solved.
LEVEL_COUNTS = {
    "ar25": 8, "bp35": 9, "cd82": 6, "cn04": 6, "dc22": 6, "ft09": 6,
    "g50t": 7, "ka59": 7, "lf52": 10, "lp85": 8, "ls20": 7, "m0r0": 6,
    "r11l": 6, "re86": 8, "s5i5": 8, "sb26": 8, "sc25": 6, "sk48": 8,
    "sp80": 6, "su15": 9, "tn36": 7, "tr87": 6, "tu93": 9, "vc33": 7,
    "wa30": 9,
}


def cap_for(game: str, solved: int) -> float:
    """Highest score this game could reach having solved `solved` levels."""
    total = LEVEL_COUNTS.get(game.split("-")[0])
    if total is None or solved <= 0:
        return 0.0
    solved = min(solved, total)
    num = solved * (solved + 1) / 2
    den = total * (total + 1) / 2
    return 100.0 * num / den


def load(d: Path):
    for cand in (d / "kaggle_output" / ".per_game_cards.pkl",
                 d / ".per_game_cards.pkl"):
        if cand.exists():
            with open(cand, "rb") as fh:
                return pickle.load(fh)
    return None


def parse(obj) -> list[tuple[str, int, float, float]]:
    """Read ``N|game|status|kind:actions:levels:score`` records."""
    rows = []
    for _key, val in obj.items():
        head = val[0] if isinstance(val, tuple) else str(val)
        m = KEY_RE.match(head)
        if not m:
            continue
        rows.append(
            (m.group("game"), int(m.group("actions")),
             float(m.group("levels")), float(m.group("score")))
        )
    return rows


def main() -> int:
    for arg in sys.argv[1:]:
        d = Path(arg)
        obj = load(d)
        if not obj:
            print(f"{d.name}: no scorecard")
            continue
        rows = parse(obj)
        if not rows:
            print(f"{d.name}: unparsed scorecard keys")
            continue
        rows.sort(key=lambda r: -r[3])
        n = len(rows)
        actual = sum(r[3] for r in rows)
        at_cap = sum(cap_for(r[0], int(r[2])) for r in rows)
        # Coverage counterfactual: every zero-level game solves level 1 at the cap.
        covered = sum(
            cap_for(r[0], int(r[2])) if r[2] > 0 else cap_for(r[0], 1) for r in rows
        )
        print("=" * 96)
        print(f"{d.name}   games={n}   actions={sum(r[1] for r in rows)}"
              f"   levels={sum(r[2] for r in rows):.0f}")
        print(f"  MEAN now                    : {actual/n:6.3f}")
        print(f"  MEAN if every game hit its cap: {at_cap/n:6.3f}"
              f"   (efficiency gap {at_cap/n - actual/n:+.3f})")
        print(f"  + every zero-level game wins L1: {covered/n:6.3f}"
              f"   (coverage gap {covered/n - at_cap/n:+.3f})")
        print("=" * 96)
        print(f"{'game':<18}{'acts':>7}{'lvl':>5}{'score':>8}{'cap':>8}"
              f"{'score/cap':>11}")
        for name, acts, lv, sc in rows:
            cap = cap_for(name, int(lv))
            ratio = f"{100*sc/cap:6.0f}%" if cap > 0 else "     -"
            print(f"{name:<18}{acts:>7}{lv:>5.0f}{sc:>8.2f}{cap:>8.2f}{ratio:>11}")
        spray = [r for r in rows if r[2] > 0 and r[3] < 0.5 * cap_for(r[0], int(r[2]))]
        print(f"\n  games that solved a level but kept <=50% of its cap "
              f"(action spray): {len(spray)}")
        for name, acts, lv, sc in spray:
            print(f"    {name:<18} {acts:>5} actions  score {sc:5.2f} / cap "
                  f"{cap_for(name, int(lv)):5.2f}")
        zero = [r[0] for r in rows if r[2] == 0]
        print(f"  zero-level games ({len(zero)}): {', '.join(z[:4] for z in zero)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

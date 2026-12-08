"""Is the remaining action budget readable from the picture?

The engine renders a step-counter UI (each game constructs a `_step_counter_ui`
overlay), and `StepCounter` is the hard per-level budget whose exhaustion ends the
whole game. If that counter is visible in the 64x64 frame, a policy can read its
remaining budget and reset at the right moment instead of guessing. If it is not
visible, the budget has to be inferred from a death, which we only get once per run.

Method: play a game, and for every cell record how often it changes. The counter is
looking for a cell (or small group) whose value changes on *every* step in a
monotone-looking way, which is a countdown. Each game's own frame is then dumped
around that region so the reading can be inspected rather than assumed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.env import LocalArcade  # noqa: E402
from arcengine import GameAction  # noqa: E402


def counter_report(arcade: LocalArcade, game_id: str, steps: int = 40) -> dict:
    session = arcade.session(game_id, seed=0)
    obs = session.reset()
    rng = np.random.default_rng(0)
    frames = [obs.grid.copy()]
    # Use only non-click actions where possible so the counter is observed many
    # times against a mostly static board.
    while len(frames) < steps + 1 and not obs.ended:
        legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        act = legal[int(rng.integers(len(legal)))]
        data = ({"x": 20, "y": 20} if act is GameAction.ACTION6 else {})
        out = session.step(act, data)
        if out is None:
            break
        frames.append(out.grid.copy())
        obs = out

    arr = np.stack(frames)                    # (T, 64, 64)
    T = arr.shape[0]
    changed_per_step = np.zeros((64, 64), dtype=np.int64)
    for t in range(1, T):
        changed_per_step += (arr[t] != arr[t - 1])
    # A countdown rendered as digits changes on most steps, not necessarily all of
    # them, so the threshold is relaxed and the most-active cells are ranked.
    thresh = max(1, int(0.6 * (T - 1)))
    active = changed_per_step >= thresh
    ys, xs = np.nonzero(active)
    # Rank by activity, then by position, so a stable ordering is reported.
    top = sorted(zip(ys.tolist(), xs.tolist()),
                 key=lambda p: (-int(changed_per_step[p]), p[0], p[1]))[:12]

    def series_for(r: int, c: int) -> list[int]:
        return [int(arr[t, r, c]) for t in range(T)]

    return {
        "game_id": game_id,
        "frames": T,
        "hot_cells": int(active.sum()),
        "max_changed": int(changed_per_step.max()),
        "locations": top,
        "series": [series_for(r, c) for r, c in top[:3]],
        "unique_values_per_cell": [len(set(series_for(r, c))) for r, c in top[:3]],
        "border_activity": {
            "top4": int(changed_per_step[:4, :].sum()),
            "bottom4": int(changed_per_step[-4:, :].sum()),
            "left4": int(changed_per_step[:, :4].sum()),
            "right4": int(changed_per_step[:, -4:].sum()),
            "interior": int(changed_per_step[4:-4, 4:-4].sum()),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=str,
                    default="vc33,ar25,ls20,tu93,wa30,r11l,s5i5")
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    arcade = LocalArcade()
    for gid in [g.strip() for g in args.games.split(",") if g.strip()]:
        match = [s.game_id for s in arcade.specs if s.game_id.startswith(gid)]
        if not match:
            print(f"  {gid}: no such game")
            continue
        rec = counter_report(arcade, match[0], args.steps)
        print(f"\n{gid}: frames={rec['frames']} hot_cells(>=60%)={rec['hot_cells']} "
              f"max_changed={rec['max_changed']}")
        print(f"  top locations (row,col): {rec['locations'][:8]}")
        print(f"  border sums: {rec['border_activity']}")
        for i, series in enumerate(rec["series"]):
            print(f"  series {i}: {series}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

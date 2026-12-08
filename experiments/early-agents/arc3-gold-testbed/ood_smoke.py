"""Smoke-test the NVIDIA Game-Creator generated games under the local arc_agi SDK.

For every game directory: make the env, reset, play a handful of random valid
actions, and report levels / actions / frame shape. Exit non-zero if any game
fails to load or step.

Usage: bash run.sh ood_smoke.py [ENV_DIR]
"""
from __future__ import annotations

import random
import sys
import time
import traceback
from pathlib import Path

ENV_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/e/Kaggle/arc3-gold/ood/games")

import arc_agi  # noqa: E402
from arcengine import GameAction  # noqa: E402


def _grid(frame):
    layers = getattr(frame, "frame", None)
    if layers is None or len(layers) == 0:
        return None
    return [list(map(int, row)) for row in layers[-1]]


def main() -> int:
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE, environments_dir=str(ENV_DIR))
    infos = list(arcade.available_environments)
    print(f"{len(infos)} environments in {ENV_DIR}")
    failures = 0
    for info in sorted(infos, key=lambda e: e.game_id):
        gid = info.game_id
        t0 = time.perf_counter()
        try:
            env = arcade.make(gid, seed=0)
            frame = env.reset()
            grid = _grid(frame)
            shape = (len(grid), len(grid[0])) if grid else None
            avail = list(getattr(frame, "available_actions", []) or [])
            levels = getattr(env, "number_of_levels", None) or getattr(frame, "win_levels", None)
            rng = random.Random(0)
            changed = 0
            last = grid
            for _ in range(12):
                choices = [a for a in avail if a != GameAction.RESET.value] if avail else [GameAction.ACTION1.value]
                a = rng.choice(choices)
                action = GameAction.from_id(a) if hasattr(GameAction, "from_id") else GameAction(a)
                if action == GameAction.ACTION6:
                    frame = env.step(action, data={"x": rng.randrange(64), "y": rng.randrange(64)})
                else:
                    frame = env.step(action)
                g = _grid(frame)
                if g != last:
                    changed += 1
                last = g
                if str(getattr(frame, "state", "")).endswith(("WIN", "GAME_OVER")):
                    break
            print(
                f"  {gid:18s} ok  shape={shape} levels={levels} baseline={info.baseline_actions if hasattr(info, 'baseline_actions') else '?'} "
                f"avail={avail} changed={changed}/12 {time.perf_counter() - t0:.1f}s"
            )
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"  {gid:18s} FAILED")
            traceback.print_exc(limit=3)
    print(f"failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

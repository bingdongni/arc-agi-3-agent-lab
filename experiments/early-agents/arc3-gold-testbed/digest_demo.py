"""Render the observation digest on real 64x64 boards from the local OOD games.

Plays a scripted batch (repeated moves) on a few games and prints the digest
block, its size in characters and the render time, so the prompt cost of the
digest can be judged on realistic boards.

Usage: bash run.sh digest_demo.py [ENV_DIR] [N_GAMES]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ENV_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/e/Kaggle/arc3-gold/ood/games")
N_GAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 3

import arc_agi  # noqa: E402
from arcengine import GameAction  # noqa: E402

from inference.agent.observation_digest import render_digest  # noqa: E402

SCRIPT = ["ACTION2"] * 6 + ["ACTION3"] * 5 + ["ACTION1"] * 2


def _grid(frame):
    layers = getattr(frame, "frame", None)
    if layers is None or len(layers) == 0:
        return None
    return [list(map(int, row)) for row in layers[-1]]


def main() -> None:
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE, environments_dir=str(ENV_DIR))
    infos = sorted(arcade.available_environments, key=lambda e: e.game_id)[:N_GAMES]
    for info in infos:
        env = arcade.make(info.game_id, seed=0)
        frame = env.reset()
        avail = set(getattr(frame, "available_actions", []) or [])
        frames = [_grid(frame)]
        actions: list[str] = []
        for name in SCRIPT:
            action = GameAction[name]
            if avail and action.value not in avail:
                continue
            frame = env.step(action)
            frames.append(_grid(frame))
            actions.append({"ACTION1": "UP", "ACTION2": "DOWN", "ACTION3": "LEFT", "ACTION4": "RIGHT"}[name])
        t0 = time.perf_counter()
        block = render_digest(current_grid=frames[-1], batch_frames=frames, batch_actions=actions)
        dt = time.perf_counter() - t0
        print(f"=== {info.game_id}: {len(actions)} actions, digest {len(block)} chars, {dt * 1000:.0f} ms")
        print(block)
        print()


if __name__ == "__main__":
    main()

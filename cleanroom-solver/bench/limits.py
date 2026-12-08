"""How many actions does each game allow before it ends on its own?

Measured need: on vc33 a random walk stopped at exactly 50 actions and on ar25 at
about 100, which is far below the sum of the human baselines. If the engine imposes
its own action ceiling, that ceiling — not our choice — bounds every policy, and
the action-cost analysis is wrong without it.

This probe plays until the engine ends the game and reports the terminating state
alongside the human baseline, so the ceiling can be compared against 5x human.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.env import LocalArcade  # noqa: E402
from arcengine import GameAction  # noqa: E402


def play_until_end(arcade: LocalArcade, game_id: str, seed: int, cap: int = 20000):
    session = arcade.session(game_id, seed=seed)
    obs = session.reset()
    rng = np.random.default_rng(seed)
    steps = 0
    levels_seen = 0
    while steps < cap and not obs.ended:
        legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        act = legal[int(rng.integers(len(legal)))]
        data = ({"x": int(rng.integers(64)), "y": int(rng.integers(64))}
                if act is GameAction.ACTION6 else {})
        out = session.step(act, data)
        steps += 1
        if out is None:
            break
        levels_seen = max(levels_seen, out.levels_completed)
        obs = out
    return {
        "steps": steps,
        "state": str(obs.state),
        "levels_completed": obs.levels_completed,
        "levels_seen": levels_seen,
        "ended": bool(obs.ended),
    }


def main() -> int:
    arcade = LocalArcade()
    print(f"{'game':<7}{'n':>3}{'sum h':>8}{'5x sum h':>10}"
          f"{'steps':>8}{'ended':>7}{'state':>14}{'lvl':>5}")
    print("-" * 62)
    for spec in arcade.specs:
        rec = play_until_end(arcade, spec.game_id, seed=0)
        total_h = sum(spec.baseline_actions)
        print(f"{spec.game_id.split('-')[0]:<7}{spec.n_levels:>3}{total_h:>8}"
              f"{5 * total_h:>10}{rec['steps']:>8}{str(rec['ended']):>7}"
              f"{rec['state']:>14}{rec['levels_completed']:>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

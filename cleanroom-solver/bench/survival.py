"""Survival: the metric that turned out to matter more than exploration breadth.

`bench/limits.py` showed every game ends in GAME_OVER after only 31-200 random
actions, against human baselines of 208-1843. So death is caused by a fatal move,
not by a step budget being spent. Any policy that cannot avoid fatal moves is
capped long before it can reach deep levels, no matter how good its exploration is.

Three questions are measured here:

1. **Is RESET usable?** If it is, trial-and-error with rewind becomes possible and
   the whole cost model changes, because a failed probe can be undone. The engine
   does not advertise RESET in `available_actions`, so this is tested directly
   rather than inferred from that list.
2. **What is the survival distribution** for random play over seeds, per game, so a
   later policy has a number to beat.
3. **Does changing the board predict dying?** If actions that change the frame are
   the risky ones, a conservative policy could survive longer — and if not, that
   hypothesis is dead and must not be built on.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.env import LocalArcade  # noqa: E402
from arc3.state import exact_key  # noqa: E402
from arcengine import GameAction, GameState  # noqa: E402


def probe_reset(arcade: LocalArcade, game_id: str) -> dict:
    """Does the engine accept RESET, and what does it do to the level counter?"""
    session = arcade.session(game_id, seed=0)
    obs = session.reset()
    before_levels = obs.levels_completed
    before_hash = exact_key(obs.grid)
    try:
        out = session.step(GameAction.RESET, {})
    except Exception as exc:  # noqa: BLE001 - the answer is the exception itself
        return {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
    if out is None:
        return {"accepted": True, "returned": None}
    return {
        "accepted": True,
        "returned": "FrameDataRaw",
        "state": str(out.state),
        "level_delta": out.levels_completed - before_levels,
        "board_back_to_start": exact_key(out.grid) == before_hash,
        "actions_counted": session.actions_spent,
        "legal_now": out.available_actions,
    }


def play_random(arcade: LocalArcade, game_id: str, seed: int, cap: int) -> dict:
    session = arcade.session(game_id, seed=seed)
    obs = session.reset()
    rng = np.random.default_rng(seed)
    changed = 0
    steps = 0
    history: list[tuple[str, bool]] = []   # (action name, changed the board)
    prev = obs.grid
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
        did = not np.array_equal(prev, out.grid)
        changed += int(did)
        history.append((act.name + (f"{data}" if data else ""), did))
        prev = out.grid
        obs = out
    return {
        "steps": steps,
        "ended": bool(obs.ended),
        "state": str(obs.state),
        "levels": obs.levels_completed,
        "changed_ratio": changed / max(1, steps),
        "last_action": history[-1][0] if history else "",
        "last_action_changed": history[-1][1] if history else False,
    }


def play_change_seeking(arcade: LocalArcade, game_id: str, seed: int, cap: int) -> dict:
    """A crude conservative policy: only repeat actions that have already once
    changed the board, on the theory that moves which do nothing are safer but
    also progressless, while known-changing moves are already validated as
    non-fatal. Used only to test whether 'changed the board' predicts danger."""
    session = arcade.session(game_id, seed=seed)
    obs = session.reset()
    rng = np.random.default_rng(seed)
    known_good: list[tuple[GameAction, dict]] = []
    prev = obs.grid
    steps = 0
    while steps < cap and not obs.ended:
        legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        if known_good and rng.random() < 0.7:
            act, data = known_good[int(rng.integers(len(known_good)))]
            if act not in legal:
                known_good = []
                continue
        else:
            act = legal[int(rng.integers(len(legal)))]
            data = ({"x": int(rng.integers(64)), "y": int(rng.integers(64))}
                    if act is GameAction.ACTION6 else {})
        out = session.step(act, data)
        steps += 1
        if out is None:
            break
        if not np.array_equal(prev, out.grid):
            known_good.append((act, dict(data)))
        prev = out.grid
        obs = out
    return {"steps": steps, "ended": bool(obs.ended), "levels": obs.levels_completed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--games", type=str, default="")
    args = ap.parse_args()

    arcade = LocalArcade()
    specs = arcade.specs
    if args.games:
        want = {g.strip() for g in args.games.split(",") if g.strip()}
        specs = [s for s in specs if s.game_id.split("-")[0] in want]

    print("== RESET usability ==")
    for spec in specs[:6]:
        r = probe_reset(arcade, spec.game_id)
        print(f"  {spec.game_id.split('-')[0]:<6} {r}")

    print(f"\n== survival over {args.seeds} seeds (cap {args.cap}) ==")
    print(f"{'game':<7}{'h_sum':>7}{'rand med':>10}{'rand max':>10}"
          f"{'rand lv':>8}{'chg?':>6}{'cgr med':>9}{'cgr max':>9}")
    print("-" * 66)
    for spec in specs:
        rs = [play_random(arcade, spec.game_id, s, args.cap) for s in range(args.seeds)]
        cs = [play_change_seeking(arcade, spec.game_id, s, args.cap)
              for s in range(args.seeds)]
        steps = [r["steps"] for r in rs]
        csteps = [c["steps"] for c in cs]
        changed = [r["changed_ratio"] for r in rs]
        print(f"{spec.game_id.split('-')[0]:<7}{sum(spec.baseline_actions):>7}"
              f"{st.median(steps):>10.0f}{max(steps):>10}"
              f"{sum(r['levels'] for r in rs):>8}"
              f"{max(csteps) > max(steps):>6}"
              f"{st.median(csteps):>9.0f}{max(csteps):>9}")
    print("\n  'chg?' = did change-seeking survive longer than random on the max seed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

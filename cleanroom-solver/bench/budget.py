"""The per-level action budget, and whether RESET restores it.

Two facts were found in the game sources:

* every level carries a `StepCounter` in its data, and
* `step()` calls `self.lose()` once `self._action_count >= self._max_actions`,
  which sets GameState.GAME_OVER and therefore ends the **whole game**, not just
  the level.

So the binding constraint is not "avoid a fatal move" but "finish each level inside
its own budget". Random play spends the budget and loses the game, which is exactly
what `bench/limits.py` measured (vc33 50 steps, sp80 23-42, ft09 443-532).

The decisive open question is whether `RESET` restores `_action_count`. If it does,
exploration can be rewindable and the budget stops being a wall; if it does not,
every probe is permanent and the policy must be budget-conservative. The engine's
`handle_reset` calls `level_reset()` under `ONLY_RESET_LEVELS`, so this is settled by
measurement rather than by reading further.

This probe answers both: it tabulates `StepCounter` per level for all 25 games, and
it plays past the budget with a reset in the middle to see whether the game
survives.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.env import LocalArcade  # noqa: E402
from arcengine import GameAction, GameState  # noqa: E402

ENV_ROOT = Path("e:/Kaggle/arc-prize-2026-arc-agi-3/environment_files")


def load_levels(game_id: str):
    """Import a game's module and return its module-level `levels` list."""
    game = game_id.split("-")[0]
    hash_part = game_id.split("-")[1]
    path = ENV_ROOT / game / hash_part / f"{game}.py"
    spec = importlib.util.spec_from_file_location(f"_probe_{game}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, "levels", None), getattr(module, "win_levels", None)


def budget_table(arcade: LocalArcade) -> list[dict]:
    rows = []
    for spec in arcade.specs:
        levels, _ = load_levels(spec.game_id)
        counters = []
        if levels:
            for level in levels:
                value = None
                try:
                    value = level.get_data("StepCounter")
                except Exception:  # noqa: BLE001 - absence is the answer
                    value = None
                counters.append(int(value) if value is not None else None)
        rows.append({
            "game_id": spec.game_id,
            "n_levels": spec.n_levels,
            "baseline": list(spec.baseline_actions),
            "step_counters": counters,
        })
    return rows


def reset_restores_budget(arcade: LocalArcade, game_id: str, warmup: int = 40) -> dict:
    """Play `warmup` actions, reset, then keep playing past the original budget.

    If the game survives past `warmup + warmup` total actions the counter was rolled
    back by the reset. If it dies at the same total as an uninterrupted run, the
    counter is cumulative and resets cost budget.
    """
    # Reference: how far an uninterrupted random walk gets.
    session = arcade.session(game_id, seed=0)
    obs = session.reset()
    rng = np.random.default_rng(0)
    plain_steps = 0
    while not obs.ended and plain_steps < 5000:
        legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        act = legal[int(rng.integers(len(legal)))]
        data = ({"x": int(rng.integers(64)), "y": int(rng.integers(64))}
                if act is GameAction.ACTION6 else {})
        out = session.step(act, data)
        plain_steps += 1
        if out is None:
            break
        obs = out
    plain_state = str(obs.state)

    # With a reset in the middle, same random stream.
    session2 = arcade.session(game_id, seed=0)
    obs = session2.reset()
    rng = np.random.default_rng(0)
    steps = 0
    while steps < warmup and not obs.ended:
        legal = [a for a in obs.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        act = legal[int(rng.integers(len(legal)))]
        data = ({"x": int(rng.integers(64)), "y": int(rng.integers(64))}
                if act is GameAction.ACTION6 else {})
        out = session2.step(act, data)
        steps += 1
        if out is None:
            break
        obs = out
    mid_state = str(obs.state)
    mid_levels = obs.levels_completed
    out = session2.step(GameAction.RESET, {})
    steps += 1
    if out is None:
        return {"game_id": game_id, "plain_steps": plain_steps,
                "plain_state": plain_state, "reset_killed_it": True}
    after_reset_state = str(out.state)
    # Keep walking; if the counter was restored we should get well past plain_steps.
    extra = 0
    while not obs.ended and extra < 5000:
        legal = [a for a in out.legal_actions if a is not GameAction.RESET]
        if not legal:
            break
        act = legal[int(rng.integers(len(legal)))]
        data = ({"x": int(rng.integers(64)), "y": int(rng.integers(64))}
                if act is GameAction.ACTION6 else {})
        out = session2.step(act, data)
        extra += 1
        steps += 1
        if out is None:
            break
    return {
        "game_id": game_id,
        "plain_steps": plain_steps,
        "plain_state": plain_state,
        "warmup_state_before_reset": mid_state,
        "levels_at_reset": mid_levels,
        "state_after_reset": after_reset_state,
        "total_steps_with_reset": steps,
        "survived_past_plain": steps > plain_steps,
        "final_state": str(out.state) if out is not None else "None",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=str, default="")
    ap.add_argument("--reset-probe", type=str,
                    default="vc33,sp80,r11l,tu93,s5i5")
    args = ap.parse_args()

    arcade = LocalArcade()
    rows = budget_table(arcade)
    if args.games:
        want = {g.strip() for g in args.games.split(",") if g.strip()}
        rows = [r for r in rows if r["game_id"].split("-")[0] in want]

    print("== per-level StepCounter vs human baseline ==")
    print(f"{'game':<7}{'n':>3}  {'step_counter':<34}{'human':<34}{'ratio'}")
    print("-" * 100)
    for r in rows:
        sc = r["step_counters"]
        base = r["baseline"]
        ratios = []
        for s, b in zip(sc, base):
            ratios.append(f"{s / b:.2f}" if (s and b) else "-")
        sc_txt = ",".join("?" if v is None else str(v) for v in sc)
        print(f"{r['game_id'].split('-')[0]:<7}{r['n_levels']:>3}  "
              f"{sc_txt:<34}{','.join(str(b) for b in base):<34}{','.join(ratios)}")

    if args.reset_probe:
        print("\n== does RESET restore the budget? ==")
        for gid in [g.strip() for g in args.reset_probe.split(",") if g.strip()]:
            match = [r["game_id"] for r in rows if r["game_id"].startswith(gid)]
            if not match:
                match = [s.game_id for s in arcade.specs if s.game_id.startswith(gid)]
            if not match:
                print(f"  {gid}: no such game")
                continue
            rec = reset_restores_budget(arcade, match[0])
            print(f"  {gid:<6} plain={rec.get('plain_steps')} "
                  f"({rec.get('plain_state','?').split('.')[-1]})  "
                  f"with_reset={rec.get('total_steps_with_reset')}  "
                  f"survived_past_plain={rec.get('survived_past_plain')}  "
                  f"final={str(rec.get('final_state','?')).split('.')[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

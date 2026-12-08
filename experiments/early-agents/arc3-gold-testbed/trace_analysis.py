#!/usr/bin/env python3
"""Analyse TAAF per-game event traces without the kernel log.

The traces are the raw per-step record, so they answer the questions that decide
the next experiment -- under the *competition* budget, which is what matters:

  * actions per request  (the batch size the agent actually issued, i.e. the one
    lever that raises actions per game without costing reasoning quality)
  * spray rate           (fraction of actions that changed nothing -- wasted
    budget, and the direct measure of the efficiency gap)
  * actions per level    (depth cost, comparable to the human baseline)
  * the host counters    (whether the goal re-derivation protocol and the
    Governor actually fired)

Usage:
    trace_analysis.py <run_dir_or_artifacts_dir> [--per-game]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path


def load(path: Path) -> tuple[list[dict], list[dict]]:
    steps: list[dict] = []
    summaries: list[dict] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("action_name") or rec.get("action_display"):
                steps.append(rec)
            if any(k in rec for k in ("counters", "governor_enabled", "levels")):
                summaries.append(rec)
    return steps, summaries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--per-game", action="store_true")
    args = ap.parse_args()

    root = Path(args.run)
    adir = root / "artifacts" if (root / "artifacts").is_dir() else root
    files = sorted(adir.glob("*_events.jsonl"))
    if not files:
        print(f"no traces under {adir}")
        return 1
    print(f"traces: {len(files)}")

    all_batches: list[int] = []
    all_changed: list[bool] = []
    all_levels: Counter[int] = Counter()
    total_actions = 0
    counters: Counter[str] = Counter()
    per_game: list[tuple] = []

    for f in files:
        steps, summaries = load(f)
        game = f.name.split("-")[0]
        batches, changed = [], []
        max_level = 0
        for s in steps:
            name = str(s.get("action_name") or s.get("action_display") or "").upper()
            if name in ("", "RESET"):
                continue
            bs = s.get("batch_size")
            if isinstance(bs, int) and bs > 0:
                batches.append(bs)
            if "board_changed" in s:
                changed.append(bool(s["board_changed"]))
            lv = s.get("level")
            if isinstance(lv, int):
                max_level = max(max_level, lv)
        for s in summaries:
            c = s.get("counters")
            if isinstance(c, dict):
                counters.update({k: int(v) for k, v in c.items()
                                 if isinstance(v, (int, float))})
        total_actions += len(batches)
        all_batches.extend(batches)
        all_changed.extend(changed)
        all_levels[max_level] += 1
        per_game.append((
            game, sum(batches), max_level,
            st.mean(batches) if batches else 0.0,
            1 - (sum(changed) / len(changed)) if changed else 0.0,
        ))

    print(f"\n{'game':<8}{'actions':>9}{'max lvl':>9}{'actions/req':>13}"
          f"{'spray rate':>12}")
    for game, acts, lv, b, spray in sorted(per_game, key=lambda r: -r[1]):
        print(f"{game:<8}{acts:>9}{lv:>9}{b:>13.2f}{spray:>11.0%}")

    print("\n===== AGGREGATE (all games) =====")
    print(f"  actions total                : {total_actions}")
    print(f"  actions per request (mean)   : {st.mean(all_batches):.2f}"
          if all_batches else "  n/a")
    if all_batches:
        print(f"  actions per request (median) : {st.median(all_batches):.1f}")
        print(f"  batch-size distribution      : "
              f"{dict(sorted(Counter(all_batches).items())[:12])}")
    if all_changed:
        noop = sum(1 for c in all_changed if not c)
        print(f"  actions that changed nothing : {noop}/{len(all_changed)}"
              f"  ({noop/len(all_changed):.1%}) -- wasted budget")
    print(f"  max-level distribution       : "
          f"{dict(sorted(all_levels.items()))}")

    if counters:
        print("\n===== HOST COUNTERS (summed over games) =====")
        for k in sorted(counters, key=lambda k: -counters[k])[:28]:
            print(f"  {k:<32} {counters[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

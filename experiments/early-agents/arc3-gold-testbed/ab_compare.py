"""Settle an A/B: two runs, same games, said plainly.

The score is two multiplied things, and a single number hides which one moved:

    score = min( weighted mean efficiency , completion ceiling )      per game
    efficiency  s_k = min(1.15, h_k / a_k) ** 2                       per level
    ceiling        = (SUM_{l<=k} w_l) / (SUM_{l<=n} w_l) * 100        w_l = l

so "arm B scored higher" has two very different readings -- B solved more levels,
or B solved the same levels more cheaply -- and they call for opposite next
steps. This prints both, per game, for two runs.

The engine's scorecard already carries `level_actions` and
`level_baseline_actions`, i.e. the agent's cost and the human's per level, which
arc3-gold's run reports never read. Getting them out is what makes an A/B
decidable at all.

Usage:
    ab_compare.py RUN_A RUN_B [--game ft09] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

# ``N|game|status|kind:actions:levels:score``
SUMMARY_RE = re.compile(
    r"^\d+\|(?P<game>[^|]+)\|(?P<status>[^|]*)\|(?P<kind>[^:]+):"
    r"(?P<actions>\d+):(?P<levels>\d+):(?P<score>[\d.]+)$"
)


def load_cards(run: Path) -> dict:
    for cand in (run / "kaggle_output" / ".per_game_cards.pkl",
                 run / ".per_game_cards.pkl"):
        if cand.exists():
            return pickle.load(open(cand, "rb"))
    raise SystemExit(f"no .per_game_cards.pkl under {run}")


def game_id(key: str) -> str:
    return str(key).split("-")[0]


def read_row(value) -> dict:
    """Summary line plus, when present, the engine's per-level arrays."""
    out: dict = {"summary": None, "level_actions": [], "level_baseline": [],
                 "level_scores": []}
    parts = value if isinstance(value, (tuple, list)) else (value,)
    for item in parts:
        if not isinstance(item, str):
            continue
        m = SUMMARY_RE.match(item.strip())
        if m:
            out["summary"] = m.groupdict()
    obj = value[0] if isinstance(value, (tuple, list)) and value else value
    for field in ("level_actions", "level_baseline_actions", "level_scores"):
        got = getattr(obj, field, None)
        if got:
            out[field.replace("level_baseline_actions", "level_baseline")] = list(got)
    return out


def actions_per_level_from_events(run: Path, gid: str) -> dict[int, int]:
    """Per-level action counts from the run's own event sidecar.

    The scorecard summary line carries totals only, and the per-game card holds
    an image rather than a table, so the engine's own arrays are not always
    reachable after the fact. The event log is: every action record carries the
    level it happened on. Counting there makes the efficiency axis computable
    for any run that shipped its artifacts.
    """
    counts: dict[int, int] = {}
    art = run / "kaggle_output" / "artifacts"
    if not art.is_dir():
        return counts
    for path in art.glob(f"{gid}-*_events.jsonl"):
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"action_num"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("action_num") is None:
                    continue
                lvl = rec.get("level")
                if isinstance(lvl, (int, float)):
                    key = int(lvl)
                    counts[key] = counts.get(key, 0) + 1
    return counts


def baselines(path: Path | None = None) -> dict[str, list[int]]:
    """The engine's real per-level human baselines, for efficiency ratios."""
    env_dir = Path("/mnt/e/Kaggle/arc-prize-2026-arc-agi-3/environment_files")
    if not env_dir.is_dir():
        return {}
    out: dict[str, list[int]] = {}
    for d in sorted(env_dir.iterdir()):
        if not d.is_dir():
            continue
        for meta in list(d.rglob("*.json"))[:6]:
            try:
                obj = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:                                     # noqa: BLE001
                continue
            ba = obj.get("baseline_actions") if isinstance(obj, dict) else None
            if isinstance(ba, list) and ba:
                out[d.name] = [int(x) for x in ba]
                break
    return out


def ceiling(completed: int, total: int) -> float:
    if completed <= 0 or total <= 0:
        return 0.0
    return 100.0 * sum(range(1, min(completed, total) + 1)) / sum(range(1, total + 1))


def describe(label: str, cards: dict, run: Path) -> dict:
    rows = {game_id(k): read_row(v) for k, v in cards.items()}
    scored = [r for r in rows.values() if r["summary"]]
    total = len(scored)
    score = sum(float(r["summary"]["score"]) for r in scored) / max(1, total)
    levels = sum(int(r["summary"]["levels"]) for r in scored)

    # The engine's real per-level human baselines also give each game's level
    # count, which is what the completion ceiling divides by. The scorecard alone
    # cannot supply it (its per-level arrays are not always recoverable), so the
    # ceiling is computed against the environment metadata.
    base = baselines()
    ceil = sum(
        ceiling(int(r["summary"]["levels"]), len(base.get(g, [])) or 0)
        for g, r in rows.items() if r["summary"]
    )

    # Efficiency: actions actually spent on each COMPLETED level, against the
    # engine's real per-level human baseline. Only completed levels count -- an
    # unfinished level scores 0 whatever it cost.
    ratios: list[float] = []
    per_game_ratio: dict[str, float] = {}
    for g, r in rows.items():
        if not r["summary"]:
            continue
        done = int(r["summary"]["levels"])
        if done <= 0:
            continue
        bl = r["level_baseline"] or base.get(g)
        acts = r["level_actions"]
        if not acts:
            ev = actions_per_level_from_events(run, g)
            acts = [ev.get(i, 0) for i in range(done)] if ev else []
        if not bl or len(bl) < done or len(acts) < done:
            continue
        costs = [acts[i] / bl[i] for i in range(done) if bl[i] and acts[i]]
        if costs:
            ratios.extend(costs)
            per_game_ratio[g] = round(sum(costs) / len(costs), 3)

    return {
        "label": label,
        "games": total,
        "mean_score": round(score, 4),
        "levels": levels,
        "games_with_levels": sum(1 for r in scored if int(r["summary"]["levels"]) > 0),
        "ceiling_sum_if_perfect": round(ceil / max(1, total), 4),
        "efficiency_ratio_median": (
            round(sorted(ratios)[len(ratios) // 2], 3) if ratios else None
        ),
        "efficiency_ratio_n": len(ratios),
        "per_game_ratio": per_game_ratio,
        "rows": {
            g: {"levels": int(r["summary"]["levels"]),
                "score": round(float(r["summary"]["score"]), 4),
                "actions": int(r["summary"]["actions"])}
            for g, r in rows.items() if r["summary"]
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    dir_a, dir_b = Path(args.run_a), Path(args.run_b)
    a = describe(dir_a.name, load_cards(dir_a), dir_a)
    b = describe(dir_b.name, load_cards(dir_b), dir_b)

    print("=" * 92)
    print("A/B COMPARISON  (same public games; official aggregation)")
    print("=" * 92)
    print(f"{'metric':<34}{'A: ' + a['label'][:22]:<26}{'B: ' + b['label'][:22]:<26}")
    print("-" * 92)
    keys = [
        ("mean score (official)", "mean_score"),
        ("levels completed (total)", "levels"),
        ("games with >=1 level", "games_with_levels"),
        ("mean ceiling if perfect", "ceiling_sum_if_perfect"),
        ("median actions / human on scoring levels", "efficiency_ratio_median"),
    ]
    for label, key in keys:
        va, vb = a[key], b[key]
        print(f"{label:<34}{str(va):<26}{str(vb):<26}")

    print("-" * 92)
    print(f"{'per game':<10}{'A lvl':>7}{'B lvl':>7}{'A score':>10}{'B score':>10}"
          f"{'A act':>9}{'B act':>9}   delta")
    for g in sorted(set(a["rows"]) | set(b["rows"])):
        ra = a["rows"].get(g, {})
        rb = b["rows"].get(g, {})
        dl = rb.get("levels", 0) - ra.get("levels", 0)
        ds = rb.get("score", 0.0) - ra.get("score", 0.0)
        mark = ""
        if dl > 0:
            mark = "B deeper"
        elif dl < 0:
            mark = "A deeper"
        elif abs(ds) > 0.01:
            mark = "B cheaper" if ds > 0 else "A cheaper"
        print(f"{g:<10}{ra.get('levels', 0):>7}{rb.get('levels', 0):>7}"
              f"{ra.get('score', 0.0):>10.3f}{rb.get('score', 0.0):>10.3f}"
              f"{ra.get('actions', 0):>9}{rb.get('actions', 0):>9}   {mark}")

    print("=" * 92)
    d_depth = b["levels"] - a["levels"]
    d_score = b["mean_score"] - a["mean_score"]
    print(f"B - A :  levels {d_depth:+d}   mean score {d_score:+.4f}")
    if abs(d_score) < 1e-9 and d_depth == 0:
        print("VERDICT: indistinguishable on this sample -- the arms are not separated.")
    elif d_depth > 0 and d_score > 0:
        print("VERDICT: B wins on BOTH axes (deeper and higher) -- adopt it.")
    elif d_depth < 0 and d_score < 0:
        print("VERDICT: A wins on both axes -- keep A.")
    elif d_score > 0 > d_depth:
        print("VERDICT: B is cheaper per level but shallower. Cost is the "
              "harness-controllable half, depth the model-limited half; check "
              "whether B traded depth for cost deliberately.")
    else:
        print("VERDICT: A is deeper but B is cheaper. Compare the ceilings: if "
              "either arm is below its ceiling, efficiency is the live gap.")

    if args.json:
        Path(args.json).write_text(json.dumps({"a": a, "b": b}, indent=2), encoding="utf-8")
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

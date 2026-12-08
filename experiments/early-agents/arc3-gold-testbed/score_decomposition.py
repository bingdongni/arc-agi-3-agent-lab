"""Decompose a replay/run's score into "depth loss" vs "efficiency loss".

Why this exists
---------------
The official score is

    level_score s_k = min(115, (h_k / a_k)^2 * 100)      # h_k human baseline
    game  = min( sum_k k*s_k / sum_{k<=L} k ,  (sum_{k<=m} k / sum_{k<=L} k) * 100 )
    total = mean over games

so a game's score can only be lost in two places:

    depth_loss      = 100 - cap        # levels never completed, at perfect play
    efficiency_loss = cap  - achieved  # actions overspent on the levels you did clear
    cap             = 100 * (m(m+1)/2) / (L(L+1)/2)

Those two have completely different fixes, so reporting them as one number (the
mean) hides the decision. This script reports them separately, plus:
  * per completed level, the action ratio a_k / h_k (1.0 == human);
  * "achieved / cap" -- how much of the achievable-at-perfect-efficiency you got.

Usage:
    python score_decomposition.py RUNDIR [RUNDIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _levels(run: dict) -> tuple[int, list[int], list[int], int]:
    n = int(run.get("number_of_levels") or 0)
    base = list(run.get("base_actions_per_level") or [])
    acts = list(run.get("actions_per_level") or [])
    done = int(run.get("levels_completed") or 0)
    return n, base, acts, done


def decomposition(run: dict) -> dict | None:
    n, base, acts, done = _levels(run)
    if n <= 0 or len(base) < n:
        return None
    total_w = n * (n + 1) // 2
    done_w = done * (done + 1) // 2
    cap = 100.0 * done_w / total_w

    ratios: list[float] = []
    level_scores: list[float] = []
    for k in range(done):
        a = acts[k] if k < len(acts) else 0
        h = base[k]
        if a <= 0:
            level_scores.append(0.0)
            continue
        ratios.append(a / h if h else float("inf"))
        level_scores.append(min(115.0, (h / a) ** 2 * 100))

    achieved = float(run.get("final_score") or 0.0)
    return {
        "game_id": run.get("game_id", "?"),
        "state": run.get("state", "?"),
        "n_levels": n,
        "completed": done,
        "cap": cap,
        "achieved": achieved,
        "eff_realization": (achieved / cap) if cap > 0 else 0.0,
        "depth_loss": 100.0 - cap,
        "efficiency_loss": cap - achieved,
        "action_ratios": ratios,
        "level_scores": level_scores,
        "wallclock_s": float(run.get("final_wallclock_seconds") or 0.0),
    }


def _fmt_ratios(ratios: list[float]) -> str:
    if not ratios:
        return "-"
    return " ".join(f"{r:.2f}" for r in ratios)


def find_benchmark(path: Path) -> Path | None:
    """Locate a run's `benchmark.json`.

    It lands in `kaggle_output/` next to the kernel log, not in the run
    directory root -- which is why pointing this tool at a run reported "no
    benchmark.json" for runs that had carried the real human baselines all
    along. Accepts a run directory, a `kaggle_output` directory, or a log file.
    """
    if path.is_dir():
        bases = [path, path / "kaggle_output"]
    else:
        bases = [path.parent, path.parent.parent]
    for base in bases:
        for candidate in (base / "benchmark.json", base / "kaggle_output" / "benchmark.json"):
            if candidate.exists():
                return candidate
    return None


def _label(bench: Path) -> str:
    return bench.parent.parent.name if bench.parent.name == "kaggle_output" else bench.parent.name


def report(run_dir: Path) -> dict | None:
    bench = find_benchmark(run_dir)
    if bench is None:
        print(f"[skip] {run_dir}: no benchmark.json")
        return None
    data = json.loads(bench.read_text(encoding="utf-8"))
    runs = data.get("game_runs") or []
    rows = [d for r in runs if (d := decomposition(r)) is not None]
    if not rows:
        print(f"[skip] {run_dir}: nothing decomposable")
        return None

    print("=" * 108)
    print(f"RUN {_label(bench)}   games={len(rows)}   ({bench})")
    print("-" * 108)
    header = f"{'game':<18}{'state':<10}{'lv':>6}{'cap':>8}{'got':>8}{'got/cap':>9}{'depthL':>9}{'effL':>8}  a_k/h_k"
    print(header)
    for r in sorted(rows, key=lambda x: -x["achieved"]):
        print(
            f"{r['game_id']:<18}{r['state']:<10}"
            f"{str(r['completed']) + '/' + str(r['n_levels']):>6}"
            f"{r['cap']:>8.2f}{r['achieved']:>8.2f}{r['eff_realization'] * 100:>8.1f}%"
            f"{r['depth_loss']:>9.1f}{r['efficiency_loss']:>8.2f}  {_fmt_ratios(r['action_ratios'])}"
        )

    n = len(rows)
    mean_got = sum(r["achieved"] for r in rows) / n
    mean_cap = sum(r["cap"] for r in rows) / n
    mean_depth = sum(r["depth_loss"] for r in rows) / n
    mean_eff_loss = sum(r["efficiency_loss"] for r in rows) / n
    print("-" * 108)
    print(f"MEAN score                 = {mean_got:6.2f}   (= summary.txt mean)")
    print(f"MEAN cap (perfect play now)= {mean_cap:6.2f}   -> realized {mean_got / mean_cap * 100:.1f}% of it")
    print(f"MEAN depth loss (100-cap)  = {mean_depth:6.2f}   <- levels never reached")
    print(f"MEAN efficiency loss       = {mean_eff_loss:6.2f}   <- actions overspent on reached levels")
    print(f"for reference: 100 - mean_cap = {100 - mean_cap:.2f}, of which achieved {mean_got:.2f}")

    # Counterfactuals: which single fix buys the most mean score?
    print("\nCOUNTERFACTUALS (mean over the same games)")
    print(f"  A) perfect efficiency, same levels : {mean_cap:6.2f}  (+{mean_cap - mean_got:.2f})")
    extra = 0.0
    for r in rows:
        if r["completed"] < r["n_levels"]:
            total_w = r["n_levels"] * (r["n_levels"] + 1) // 2
            new_done = r["completed"] + 1
            new_cap = 100.0 * (new_done * (new_done + 1) // 2) / total_w
            eff = r["eff_realization"] if r["eff_realization"] > 0 else 0.0
            extra += new_cap * min(1.0, eff)
    extra_mean = extra / n
    print(f"  B) +1 level deeper, same efficiency: {extra_mean:6.2f}  (+{extra_mean - mean_got:.2f})")

    wall = sum(r["wallclock_s"] for r in rows)
    gave_up = sum(1 for r in rows if r["state"] == "gave_up")
    won = sum(1 for r in rows if r["state"] == "win")
    print(
        f"\n  wallclock total {wall / 3600:.2f} h over {n} games ({wall / n:.0f} s/game); "
        f"gave_up={gave_up} won={won}"
    )
    return {
        "run": _label(bench),
        "mean_achieved": mean_got,
        "mean_cap": mean_cap,
        "mean_depth_loss": mean_depth,
        "mean_efficiency_loss": mean_eff_loss,
    }


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    summary = []
    for arg in argv[1:]:
        s = report(Path(arg))
        if s:
            summary.append(s)
    if len(summary) > 1:
        print("\n" + "=" * 108)
        print("SUMMARY")
        print(f"{'run':<26}{'mean':>9}{'cap':>9}{'realized':>10}{'depthL':>9}{'effL':>8}")
        for s in summary:
            print(
                f"{s['run']:<26}{s['mean_achieved']:>9.2f}{s['mean_cap']:>9.2f}"
                f"{s['mean_achieved'] / s['mean_cap'] * 100:>9.1f}%"
                f"{s['mean_depth_loss']:>9.2f}{s['mean_efficiency_loss']:>8.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

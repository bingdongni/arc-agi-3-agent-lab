"""Data-grounded counterfactual: uniform per-game request allocation vs the
budget scheduler policy, replayed over the recorded level-vs-request curves.

Input: a replay run dir (needs artifacts/*_events.jsonl with the final
epistemic_governor event, which carries per-level request counts). The
recorded curve of every game is used as-is (scheduling was shown to be
outcome-preserving by the replay fidelity check), and a game can never be
granted more requests than were recorded for it, so no extrapolation is
involved: this is a lower bound on the scheduler's gain.

Usage: bash run.sh sched_counterfactual.py ../runs/replay25_shadow2 [--tau 40] [--base 12] [--chunk 6]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_curves(run_dir: Path) -> dict[str, tuple[list[int], int, int]]:
    """game -> (cumulative requests at each level completion, total requests, total levels)."""
    out: dict[str, tuple[list[int], int, int]] = {}
    finished: dict[str, int] = {}
    log = run_dir.with_suffix(".log")
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("[finished] "):
                parts = line.split()
                gid = parts[1]
                lv = next((p for p in parts if p.startswith("level=")), "level=0/0")
                finished[gid] = int(lv.split("/")[1])
    for path in sorted((run_dir / "artifacts").glob("*_events.jsonl")):
        gid = path.name.split("_p0")[0]
        last = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"epistemic_governor"' in line:
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    continue
        if last is None:
            continue
        levels = last.get("levels", {})
        completed = int(last["counters"].get("levels_completed", 0))
        cum, marks = 0, []
        ordered = sorted(levels.items(), key=lambda kv: int(kv[0]))
        for i, (_, s) in enumerate(ordered):
            cum += int(s["requests"])
            if i < completed:
                marks.append(cum)
        total_req = int(last["counters"].get("requests", cum)) or cum
        out[gid] = (marks, max(total_req, cum), finished.get(gid, 0))
    return out


def levels_at(marks: list[int], budget: int) -> int:
    return sum(1 for m in marks if m <= budget)


def score_weight(k: int, n: int) -> float:
    # ARC-AGI-3 per-level weight: level k weighs k / sum(1..n)  (n unknown -> k/21)
    return k / (n * (n + 1) / 2.0) if n > 0 else k / 21.0


def uniform(curves, total_budget: int) -> tuple[int, float]:
    per = total_budget // len(curves)
    lv = wt = 0.0
    for marks, rec, n in curves.values():
        b = min(per, rec)
        k = levels_at(marks, b)
        lv += k
        wt += sum(score_weight(j, n) for j in range(1, k + 1))
    return int(lv), wt


def staleness_factor(stale: int, *, tau: float | None = None, hazard: float | None = None, prior: float = 0.85) -> float:
    """Discount for requests spent on the current level without completing it.

    tau      -> legacy exp(-stale/tau)
    hazard   -> P(level still solvable | no completion after `stale` requests) under a
                mixture model: solvable levels complete with constant hazard, a
                (1-prior) fraction never completes. Flat for ~log(prior/(1-prior))/hazard
                requests, then logistic decay with scale 1/hazard.
    """
    if hazard is not None:
        odds = (prior / (1.0 - prior)) * math.exp(-hazard * stale)
        return odds / (1.0 + odds)
    if tau is not None:
        return math.exp(-stale / tau)
    return 1.0


def scheduler(
    curves, total_budget: int, *, base: int, chunk: int, tau: float | None, hazard: float | None = None, prior: float = 0.85
) -> tuple[int, float, dict[str, int]]:
    alloc = {g: 0 for g in curves}
    remaining = total_budget
    # phase 1: base grant to everyone (in order), never beyond the recorded curve
    for g, (marks, rec, n) in curves.items():
        give = min(base, rec, remaining)
        alloc[g] += give
        remaining -= give
    # phase 2: chunks by expected marginal score (same rule as HarnessSolver._session_priority)
    while remaining > 0:
        best, best_key = None, None
        for g, (marks, rec, n) in curves.items():
            if alloc[g] >= rec:
                continue  # parked forever: no recorded data beyond this point
            done = levels_at(marks, alloc[g])
            if n and done >= n:
                continue
            nxt = done + 1
            weight = score_weight(nxt, n)
            last_mark = max([m for m in marks if m <= alloc[g]], default=0)
            stale = alloc[g] - last_mark
            key = (weight * staleness_factor(stale, tau=tau, hazard=hazard, prior=prior), -alloc[g])
            if best_key is None or key > best_key:
                best, best_key = g, key
        if best is None:
            break
        give = min(chunk, curves[best][1] - alloc[best], remaining)
        alloc[best] += give
        remaining -= give
    lv = wt = 0.0
    for g, (marks, rec, n) in curves.items():
        k = levels_at(marks, alloc[g])
        lv += k
        wt += sum(score_weight(j, n) for j in range(1, k + 1))
    return int(lv), wt, alloc


def load_curves_json(path: Path) -> dict[str, tuple[list[int], int, int]]:
    """Curves from req_levels.py output (LLM-request resolution)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {g: (list(v["marks"]), int(v["requests"]), int(v.get("total_levels") or 0)) for g, v in data.items()}


def oracle(curves, total_budget: int) -> tuple[int, float]:
    """Hindsight-optimal allocation (knapsack over per-game level prefixes): upper bound."""
    games = list(curves.values())
    best: dict[int, tuple[float, int]] = {0: (0.0, 0)}
    for marks, rec, n in games:
        options = [(0, 0.0, 0)]
        for k, m in enumerate(marks, start=1):
            options.append((m, sum(score_weight(j, n) for j in range(1, k + 1)), k))
        nxt: dict[int, tuple[float, int]] = {}
        for spent, (w, lv) in best.items():
            for cost, gain, k in options:
                s = spent + cost
                if s > total_budget:
                    continue
                cand = (w + gain, lv + k)
                if s not in nxt or cand > nxt[s]:
                    nxt[s] = cand
        best = nxt
    w, lv = max(best.values())
    return lv, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="replay run dir (governor events) or req_levels.py JSON")
    ap.add_argument("--tau", type=float, default=40.0)
    ap.add_argument("--base", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=6)
    args = ap.parse_args()
    src = Path(args.source)
    curves = load_curves_json(src) if src.suffix == ".json" else load_curves(src)
    n_games = len(curves)
    print(f"games={n_games}  recorded requests/game={sum(c[1] for c in curves.values()) / n_games:.1f}")
    for g, (marks, rec, n) in sorted(curves.items()):
        print(f"  {g}: levels_at_req={marks} recorded={rec} total_levels={n}")
    print()
    print(
        f"{'req/game':>8s} {'uniform lv':>10s} {'sched lv':>9s} {'oracle lv':>9s} "
        f"{'uniform wt':>10s} {'sched wt':>9s} {'oracle wt':>9s}  sched gain  oracle gain"
    )
    for per in (20, 25, 30, 35, 40, 43, 45, 50, 55, 60):
        B = per * n_games
        ul, uw = uniform(curves, B)
        sl, sw, _ = scheduler(curves, B, base=args.base, chunk=args.chunk, tau=args.tau)
        ol, ow = oracle(curves, B)
        print(
            f"{per:>8d} {ul:>10d} {sl:>9d} {ol:>9d} {uw:>10.3f} {sw:>9.3f} {ow:>9.3f}  "
            f"{100.0 * (sw - uw) / max(uw, 1e-9):+9.1f}%  {100.0 * (ow - uw) / max(uw, 1e-9):+9.1f}%"
        )
    print()
    for per in (30, 43):
        B = per * n_games
        print(f"\n--- {per} req/game: uniform={uniform(curves, B)[1]:.3f} oracle={oracle(curves, B)[1]:.3f}")
        print("tau sweep (legacy exp(-stale/tau)):")
        for tau in (10, 20, 40, 60, 100, None):
            sl, sw, _ = scheduler(curves, B, base=args.base, chunk=args.chunk, tau=tau)
            print(f"  tau={str(tau):<6s} levels={sl} weight={sw:.3f}")
        print("mixture-hazard sweep (weight x P(solvable | stale)):")
        for hz in (0.02, 0.03, 0.05):
            for prior in (0.7, 0.85, 0.95):
                sl, sw, _ = scheduler(curves, B, base=args.base, chunk=args.chunk, tau=None, hazard=hz, prior=prior)
                print(f"  hazard={hz:<5g} prior={prior:<5g} levels={sl} weight={sw:.3f}")
        print("base sweep (hazard=0.03 prior=0.85):")
        for base in (6, 8, 10, 12, 15, 20, 25):
            sl, sw, _ = scheduler(curves, B, base=base, chunk=args.chunk, tau=None, hazard=0.03, prior=0.85)
            print(f"  base={base:<3d} levels={sl} weight={sw:.3f}")
        print("chunk sweep (hazard=0.03 prior=0.85 base=12):")
        for chunk in (3, 6, 10, 15):
            sl, sw, _ = scheduler(curves, B, base=12, chunk=chunk, tau=None, hazard=0.03, prior=0.85)
            print(f"  chunk={chunk:<3d} levels={sl} weight={sw:.3f}")


if __name__ == "__main__":
    main()

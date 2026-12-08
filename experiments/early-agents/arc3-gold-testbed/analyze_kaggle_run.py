"""Summarise a downloaded Kaggle run: plumbing evidence + score + throughput.

Usage:
    python analyze_kaggle_run.py RUN_DIR

RUN_DIR is what `kaggle kernels output ... -p DIR` produced. The function is
deliberately tolerant: a smoke run may only have stdout.log and run_profile.json,
while a full run also has benchmark.json and per-game artifacts.

Reports, in the order the V9 plan needs them:
  1. plumbing  - GPU assert / MODEL AUDIT / CAPACITY PLAN / RUN PROFILE lines
  2. score     - per-game cap, achieved, realized%, depth/efficiency split
  3. throughput- requests, wall clock, turns/game, and seconds/turn
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_decomposition import decomposition  # noqa: E402

FIN_RE = re.compile(
    r"\[finished\] (\S+) state=(\w+) level=(\d+)/(\d+) score=([\d.]+) actions=(\d+)"
)
TOKENS_RE = re.compile(r"tokens=(\d+) requests=(\d+) grants=(\d+)")


def _all_text(root: Path) -> str:
    chunks = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".log", ".txt", ".json", ".jsonl"}:
            if path.stat().st_size > 60_000_000:
                continue
            try:
                chunks.append(path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    return "\n".join(chunks)


def plumbing(root: Path) -> None:
    blob = _all_text(root)
    print("=" * 100)
    print("1. PLUMBING")
    for label, pat in (
        ("CUDA GPU check", r"CUDA GPU check passed[^\n]*"),
        ("MODEL AUDIT", r"MODEL AUDIT[^\n]*"),
        ("CAPACITY PLAN", r"CAPACITY PLAN \{.*?\}\s*$"),
        ("RUN PROFILE", r"RUN PROFILE \{.*?\}\s*$"),
        ("vLLM ready", r"vLLM server ready[^\n]*"),
        ("smoke limiter", r"\[smoke\][^\n]*"),
    ):
        hits = re.findall(pat, blob, flags=re.M | re.S)
        print(f"  {label:<16}: {hits[-1][:220] if hits else 'NOT FOUND'}")
    profile = root.rglob("run_profile.json")
    for path in profile:
        print(f"  run_profile.json at {path}")
        break


def score(root: Path) -> None:
    benches = list(root.rglob("benchmark.json"))
    print("\n2. SCORE")
    if not benches:
        print("  no benchmark.json in this output")
        return
    data = json.loads(benches[0].read_text(encoding="utf-8"))
    rows = [d for r in (data.get("game_runs") or []) if (d := decomposition(r)) is not None]
    if not rows:
        print("  benchmark.json had no decomposable runs")
        return
    n = len(rows)
    got = sum(r["achieved"] for r in rows) / n
    cap = sum(r["cap"] for r in rows) / n
    eff = sum(r["efficiency_loss"] for r in rows) / n
    print(f"  games={n}  mean_score={got:.2f}  mean_cap={cap:.2f}  realized={got / cap * 100:.1f}%")
    print(f"  mean depth loss={100 - cap:.2f}   mean efficiency loss={eff:.2f}")
    print(f"  levels completed total={sum(r['completed'] for r in rows)}"
          f"  games with >=1 level={sum(1 for r in rows if r['completed'])}")
    for r in sorted(rows, key=lambda x: -x["achieved"])[:8]:
        ratios = " ".join(f"{v:.2f}" for v in r["action_ratios"])
        print(f"    {r['game_id']:<18} {r['completed']}/{r['n_levels']}  "
              f"score={r['achieved']:6.2f} cap={r['cap']:6.2f}  a/h: {ratios}")


def throughput(root: Path) -> None:
    blob = _all_text(root)
    print("\n3. THROUGHPUT")
    fin = FIN_RE.findall(blob)
    tok = TOKENS_RE.findall(blob)
    if fin:
        actions = [int(a) for *_x, a in [(m[0], m[1], m[2], m[3], m[4], m[5]) for m in fin]]
        print(f"  finished lines={len(fin)}  total actions={sum(actions)}")
        for gid, state, lvl, total, sc, act in fin[:12]:
            print(f"    {gid:<18} {state:<9} {lvl}/{total} score={sc} actions={act}")
    else:
        print("  no '[finished]' lines yet (run may still be in progress)")
    if tok:
        requests = sum(int(r) for _t, r, _g in tok)
        tokens = sum(int(t) for t, _r, _g in tok)
        print(f"  sessions={len(tok)}  requests={requests}  per-game={requests / len(tok):.1f}"
              f"  tokens={tokens}")
    else:
        print("  no solver_note tokens/requests lines yet")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    root = Path(sys.argv[1])
    if not root.exists():
        print(f"missing {root}")
        return 2
    plumbing(root)
    score(root)
    throughput(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

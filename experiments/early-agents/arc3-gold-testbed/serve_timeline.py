#!/usr/bin/env python3
"""Extract the serving timeline from a run's vLLM log.

Why this exists
---------------
The projections all used a single throughput number (310 tok/s), but the engine's
own log shows it is not a constant: in c-conc25 it starts near 800 tok/s and
decays to ~310, while `GPU KV cache usage` climbs from 14% to 64% and the prefix
cache hit rate falls from 40% to 15%. That decay is the single largest
unexplained factor in the whole budget model, and it is a serving property, not a
model property -- i.e. quality-neutral if it can be fixed.

It also gives the concurrency ceiling: KV usage at N sequences bounds how many
sequences fit, which is what decides how many waves the competition's 110 games
need.

Usage:
    serve_timeline.py <run_dir_or_vllm_log> [...]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

LINE = re.compile(
    r"Avg prompt throughput:\s*(?P<prompt>[\d.]+) tokens/s,\s*"
    r"Avg generation throughput:\s*(?P<gen>[\d.]+) tokens/s,\s*"
    r"Running:\s*(?P<run>\d+) reqs,\s*"
    r"Waiting:\s*(?P<wait>\d+) reqs,\s*"
    r"GPU KV cache usage:\s*(?P<kv>[\d.]+)%,\s*"
    r"Prefix cache hit rate:\s*(?P<hit>[\d.]+)%"
)
TS = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")


def find_log(root: Path) -> Path | None:
    for cand in (root / "vllm-openai-server.log",
                 root / "kaggle_output" / "vllm-openai-server.log"):
        if cand.exists():
            return cand
    return None


def main() -> int:
    for arg in sys.argv[1:]:
        root = Path(arg)
        log = find_log(root) if root.is_dir() else (root if root.exists() else None)
        if log is None:
            print(f"{arg}: no vllm-openai-server.log")
            continue
        rows = []
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = LINE.search(line)
            if not m:
                continue
            t = TS.search(line)
            rows.append((
                t.group(1) if t else "?",
                float(m.group("gen")), int(m.group("run")),
                int(m.group("wait")), float(m.group("kv")), float(m.group("hit")),
            ))
        if not rows:
            print(f"{log.name}: no throughput samples")
            continue

        print("=" * 96)
        print(f"{log.name}   samples={len(rows)}")
        print("=" * 96)
        print(f"{'time':<17}{'gen tok/s':>11}{'running':>9}{'waiting':>9}"
              f"{'KV %':>8}{'prefix hit %':>14}")
        step = max(1, len(rows) // 18)
        for r in rows[::step]:
            print(f"{r[0]:<17}{r[1]:>11.0f}{r[2]:>9}{r[3]:>9}{r[4]:>8.1f}{r[5]:>14.1f}")
        print(f"{rows[-1][0]:<17}{rows[-1][1]:>11.0f}{rows[-1][2]:>9}"
              f"{rows[-1][3]:>9}{rows[-1][4]:>8.1f}{rows[-1][5]:>14.1f}")

        # The decay is the headline: compare the first and last thirds, ignoring
        # the warm-up samples where nothing is generating yet.
        active = [r for r in rows if r[1] > 50]
        if len(active) >= 6:
            k = len(active) // 3
            early = sum(r[1] for r in active[:k]) / k
            late = sum(r[1] for r in active[-k:]) / k
            kv_e = sum(r[4] for r in active[:k]) / k
            kv_l = sum(r[4] for r in active[-k:]) / k
            hit_e = sum(r[5] for r in active[:k]) / k
            hit_l = sum(r[5] for r in active[-k:]) / k
            print(f"\n  first third : gen {early:6.0f} tok/s   KV {kv_e:5.1f}%"
                  f"   prefix hit {hit_e:5.1f}%")
            print(f"  last third  : gen {late:6.0f} tok/s   KV {kv_l:5.1f}%"
                  f"   prefix hit {hit_l:5.1f}%")
            print(f"  DECAY       : {late/early:5.2f}x")
            print(f"\n  if the early rate held for the whole run, the same wall clock")
            print(f"  would generate {early/late:.2f}x more tokens, i.e."
                  f" {early/late:.2f}x the requests and actions.")

        runs = [r[2] for r in rows]
        kvs = [r[4] for r in rows]
        print(f"\n  running reqs: median {sorted(runs)[len(runs)//2]}"
              f"  max {max(runs)}")
        print(f"  KV usage    : median {sorted(kvs)[len(kvs)//2]:.1f}%"
              f"  max {max(kvs):.1f}%   -> concurrency ceiling "
              f"~{int(max(runs) * 100 / max(1.0, max(kvs)))} sequences")
        print(f"  waiting reqs: max {max(r[3] for r in rows)}"
              "   (>0 means the engine was queueing, not batching)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Aggregate Governor shadow statistics from a replay run directory.

Usage: bash run.sh shadow_stats.py RUNDIR [RECORDED_LOG]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

run_dir = Path(sys.argv[1])
recorded_log = Path(sys.argv[2]) if len(sys.argv) > 2 else None

_FIN = re.compile(r"\[finished\] (\S+) state=(\w+) level=(\d+)/(\d+) score=([\d.]+) actions=(\d+)")


def finished_lines(text: str) -> dict[str, dict]:
    out = {}
    for m in _FIN.finditer(text):
        out[m.group(1)] = {"state": m.group(2), "level": int(m.group(3)), "levels": int(m.group(4)), "score": float(m.group(5)), "actions": int(m.group(6))}
    return out


recorded = finished_lines(recorded_log.read_text(encoding="utf-8", errors="replace")) if recorded_log and recorded_log.exists() else {}
replayed = finished_lines((run_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")) if (run_dir / "stdout.log").exists() else {}
report = json.loads((run_dir / "replay_report.json").read_text()) if (run_dir / "replay_report.json").exists() else {"games": {}}

total = Counter()
events_total = Counter()
rows = []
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
    counters = last.get("counters", {})
    total.update(counters)
    events_total.update(last.get("event_counts", {}))
    rec = recorded.get(gid, {})
    rep = replayed.get(gid, {})
    rg = report["games"].get(gid, {})
    rows.append(
        (
            gid,
            counters.get("requests", 0),
            counters.get("requests_without_action", 0),
            counters.get("noact_streak_ge3", 0),
            counters.get("noact_streak_ge6", 0),
            counters.get("noact_streak_ge10", 0),
            counters.get("actions", 0),
            counters.get("board_revisits", 0),
            counters.get("blind_directives", 0),
            counters.get("consolidation_prompts", 0),
            counters.get("workspace_defs_absorbed", 0),
            f"{rec.get('level', '?')}/{rep.get('level', '?')}",
            f"{rec.get('score', float('nan')):.2f}/{rep.get('score', float('nan')):.2f}",
            rg.get("mismatches", "?"),
            rg.get("responses_replayed", "?"),
        )
    )

hdr = ("game", "req", "noact", "s>=3", "s>=6", "s>=10", "acts", "revisit", "blind", "consol", "wsdefs", "lvl rec/rep", "score rec/rep", "mism", "resp")
print(" ".join(f"{h:>13s}" for h in hdr))
for r in rows:
    print(" ".join(f"{str(v):>13s}" for v in r))
print("\nTOTAL counters:", json.dumps(dict(sorted(total.items())), indent=1))
print("TOTAL shadow events:", json.dumps(dict(sorted(events_total.items())), indent=1))
if recorded and replayed:
    common = [g for g in recorded if g in replayed]
    print(f"\nmean score recorded={sum(recorded[g]['score'] for g in common)/len(common):.2f} replayed={sum(replayed[g]['score'] for g in common)/len(common):.2f} over {len(common)} games")

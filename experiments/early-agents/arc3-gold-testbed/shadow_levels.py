"""Per-level governor stats + level transition events for a replay run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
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
    parts = []
    for lvl, s in sorted(levels.items(), key=lambda kv: int(kv[0])):
        parts.append(f"L{lvl}: acts={s['actions']} req={s['requests']} boards={s['distinct_boards']} clicks={s['clicked_cells']} nochange={s['no_change_actions']}")
    print(f"{gid}: transitions={last['counters'].get('level_transitions', 0)} completed={last['counters'].get('levels_completed', 0)}")
    for p in parts:
        print("   ", p)

"""Print the top-level shape of a replay_report.json and the per-game rows."""
from __future__ import annotations

import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
for k, v in d.items():
    if isinstance(v, (list, dict)):
        print(f"{k}: {type(v).__name__}[{len(v)}]")
    else:
        print(f"{k}: {v}")
games = d.get("games") or d.get("results") or []
if isinstance(games, dict):
    games = list(games.values())
for g in games[:3]:
    print(json.dumps(g, indent=1)[:1200])

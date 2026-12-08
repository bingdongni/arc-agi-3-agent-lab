"""Print the first recorded-vs-live tool result mismatch for games in a replay run.

Usage: bash run.sh show_mismatch.py RUN [game_id ...]
"""
import json
import sys
from pathlib import Path

run = sys.argv[1]
d = json.load(open(Path("/mnt/e/Kaggle/arc3-gold/runs") / run / "replay_report.json", encoding="utf-8"))["games"]
games = sys.argv[2:] or list(d)[:3]
for g in games:
    fm = d[g].get("first_mismatch")
    if not fm:
        print("==", g, "no mismatch")
        continue
    print("==", g, "response", fm["response_index"], "turn", fm["turn_index"])
    print("REC :", fm["recorded"][:700])
    print("LIVE:", fm["live"][:700])
    print()

"""Side-by-side replay fidelity per game for two replay runs.

Usage: bash run.sh compare_reports.py runA runB
"""
import json
import sys
from pathlib import Path

root = Path("/mnt/e/Kaggle/arc3-gold/runs")
a, b = sys.argv[1], sys.argv[2]
ra = json.load(open(root / a / "replay_report.json", encoding="utf-8"))["games"]
rb = json.load(open(root / b / "replay_report.json", encoding="utf-8"))["games"]


def fin(run):
    out = {}
    for line in (root / f"{run}.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[finished] "):
            parts = line.split()
            gid = parts[1]
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p and not p.startswith("note"))
            out[gid] = kv
    return out


fa, fb = fin(a), fin(b)
print(f"{'game':16s} {'A rep/mis':>10s} {'B rep/mis':>10s} {'A lvl':>7s} {'B lvl':>7s}  first mismatch (B)")
for gid in sorted(ra):
    ga, gb = ra[gid], rb.get(gid, {})
    la, lb = fa.get(gid, {}).get("level", "?"), fb.get(gid, {}).get("level", "?")
    fm = gb.get("first_mismatch") or {}
    fm_txt = f"resp#{fm.get('response_index')} turn{fm.get('turn_index')}" if fm else ""
    flag = " <==" if la != lb else ""
    print(
        f"{gid:16s} {ga['responses_replayed']:>4d}/{ga['mismatches']:<4d} {gb.get('responses_replayed', 0):>4d}/{gb.get('mismatches', 0):<4d} "
        f"{la:>7s} {lb:>7s}  {fm_txt}{flag}"
    )

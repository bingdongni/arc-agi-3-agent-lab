"""Trace the level values a transcript exposes, in order, collapsed into runs."""
from __future__ import annotations

import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
pat = re.compile(r"(?:^level: (\d+)$)|(?:You are (?:now )?on level (\d+))|(?:current level[^0-9]{0,20}(\d+))|(?:\"level\": (\d+))", re.M)
seq = []
for m in pat.finditer(text):
    val = next(g for g in m.groups() if g is not None)
    seq.append((int(val), m.group(0)[:40]))
runs = []
for val, src in seq:
    if runs and runs[-1][0] == val:
        runs[-1][1] += 1
    else:
        runs.append([val, 1, src])
for val, n, src in runs:
    print(f"level {val} x{n}   (first via: {src!r})")

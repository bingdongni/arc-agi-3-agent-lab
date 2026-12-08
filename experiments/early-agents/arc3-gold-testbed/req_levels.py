"""Per-game LLM-request index at each level completion, from recorded transcripts.

Reads the public-notebook transcripts (one file per game), counts MODEL RESPONSE
META sections (= LLM requests) and tracks the level value exposed by the tool
results / user prompts. Writes JSON: {game: {"marks": [req_at_level_1, ...],
"requests": total, "total_levels": N}} for sched_counterfactual.py.

Usage: bash run.sh req_levels.py TRANSCRIPT_DIR OUT_JSON [RUN_LOG_FOR_TOTAL_LEVELS]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SECTION = re.compile(r"^\[([A-Z][A-Za-z /_:-]+)\]\s*$", re.M)
LEVEL = re.compile(r"(?:Current state: step \d+, level (\d+))|(?:'level': (\d+))|(?:\"level\": (\d+))", re.M)

tdir, out = Path(sys.argv[1]), Path(sys.argv[2])
totals: dict[str, int] = {}
if len(sys.argv) > 3:
    for line in Path(sys.argv[3]).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[finished] "):
            parts = line.split()
            lv = next((p for p in parts if p.startswith("level=")), "level=0/0")
            totals[parts[1]] = int(lv.split("/")[1])

result: dict[str, dict] = {}
sample_headers: set[str] = set()
for path in sorted(tdir.glob("*_p0.txt")):
    gid = path.name.split("_p0")[0]
    text = path.read_text(encoding="utf-8", errors="replace")
    pos = [(m.start(), m.group(1).strip()) for m in SECTION.finditer(text)]
    sample_headers.update(h for _, h in pos[:40])
    requests = 0
    level = None
    marks: list[int] = []
    for i, (start, header) in enumerate(pos):
        end = pos[i + 1][0] if i + 1 < len(pos) else len(text)
        body = text[start:end]
        if header.startswith("MODEL RESPONSE META"):
            requests += 1
            continue
        for m in LEVEL.finditer(body):
            val = int(next(g for g in m.groups() if g is not None))
            if level is None:
                level = val
            elif val > level:
                for _ in range(val - level):
                    marks.append(requests)
                level = val
    result[gid] = {"marks": marks, "requests": requests, "total_levels": totals.get(gid, 0), "final_level": level}
    print(f"{gid}: requests={requests} level_marks={marks} final_level={level} total_levels={totals.get(gid, 0)}")
out.write_text(json.dumps(result, indent=1), encoding="utf-8")
print("headers seen:", sorted(sample_headers)[:20])

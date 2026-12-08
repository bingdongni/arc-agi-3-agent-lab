"""Sanity-check the transcript parser on the public run."""
from __future__ import annotations

import sys
from pathlib import Path

from replay import parse_transcript

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/e/Kaggle/.research/public_nb_2026-09-09/out_wuliao0/transcripts")
total_resp = total_calls = total_results = 0
for path in sorted(root.glob("*_p0.txt")):
    responses = parse_transcript(path)
    calls = sum(len(r.tool_codes) for r in responses)
    results = sum(len(r.tool_results) for r in responses)
    empty_codes = sum(1 for r in responses for c in r.tool_codes if not c.strip())
    no_tool = sum(1 for r in responses if not r.tool_codes)
    total_resp += len(responses)
    total_calls += calls
    total_results += results
    print(f"{path.stem:22s} responses={len(responses):3d} tool_calls={calls:3d} results={results:3d} no_tool={no_tool:2d} empty_code={empty_codes}")
print("TOTAL responses", total_resp, "tool_calls", total_calls, "results", total_results)

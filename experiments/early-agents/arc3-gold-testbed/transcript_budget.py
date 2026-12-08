#!/usr/bin/env python3
"""Where did the generation budget actually go?

The b-baseline run spent 86% of all generated tokens on [THINKING] and only 509
tokens per request on the tool call that changes the world. That ratio is the
single most decision-relevant number in the project, so it gets its own tool.

It also reports whether the prompt side grows with request index, because that
is the difference between "context policy is failing" (fixable) and "decode is
the ceiling" (not fixable by context policy).

Usage:
    transcript_budget.py <transcripts_dir>
"""
from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

MARKER = re.compile(r"^\[([A-Z][A-Z _]{2,30})\]\s*$", re.M)
CH_PER_TOK = 3.6
TRACKED = ("SYSTEM PROMPT", "USER PROMPT", "ANALYZER STATUS", "THINKING",
           "ASSISTANT", "MODEL RESPONSE META")


def main() -> int:
    root = Path(sys.argv[1])
    files = sorted(root.glob("*.txt"))
    if not files:
        print(f"no transcripts under {root}")
        return 1
    print(f"transcripts: {len(files)}")

    agg: dict[str, list[int]] = {}
    by_index: dict[str, dict[int, list[int]]] = {}
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        ms = list(MARKER.finditer(text))
        per: dict[str, list[int]] = {}
        for i, m in enumerate(ms):
            end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
            name = m.group(1).strip()
            per.setdefault(name, []).append(len(text[m.end():end]))
        for k, v in per.items():
            agg.setdefault(k, []).extend(v)
            d = by_index.setdefault(k, {})
            for idx, size in enumerate(v):
                d.setdefault(idx, []).append(size)

    print(f"\n{'block':<20}{'n':>6}{'median chars':>14}{'mean ~tokens':>14}")
    for k in sorted(agg, key=lambda k: -st.mean(agg[k])):
        v = agg[k]
        print(f"{k:<20}{len(v):>6}{int(st.median(v)):>14,}"
              f"{int(st.mean(v)/CH_PER_TOK):>14,}")

    gen = [k for k in ("THINKING", "ASSISTANT", "MODEL RESPONSE META") if k in agg]
    tot = sum(sum(agg[k]) for k in gen)
    print("\n-- share of generated text --")
    for k in gen:
        print(f"   {k:<22}{sum(agg[k]):>12,} chars  "
              f"{100*sum(agg[k])/max(1,tot):5.1f}%")

    th, an = agg.get("THINKING"), agg.get("ASSISTANT")
    if th and an:
        n = len(th)
        per_req = (sum(th) + sum(an)) / n / CH_PER_TOK
        think = sum(th) / n / CH_PER_TOK
        ans = sum(an) / n / CH_PER_TOK
        print(f"\n-- per-request generation --")
        print(f"   thinking  {think:>8,.0f} tok  ({100*think/per_req:4.1f}%)")
        print(f"   tool call {ans:>8,.0f} tok  ({100*ans/per_req:4.1f}%)")
        print(f"   TOTAL     {per_req:>8,.0f} tok/request")
        print(f"\n   requests in transcripts: {n}")
        print("   same wallclock, thinking capped at:")
        for cap in (2000, 1500, 1000, 600, 300):
            ratio = per_req / (cap + ans)
            print(f"     {cap:>5} tok -> {ratio:5.2f}x the requests"
                  f"   ({ans + cap:>6,.0f} tok/request)")

    print("\n-- prompt growth (decides whether context policy is the ceiling) --")
    for k in ("SYSTEM PROMPT", "USER PROMPT", "THINKING", "ASSISTANT"):
        d = by_index.get(k)
        if not d or len(d) < 6:
            continue
        idxs = sorted(d)
        q = max(1, len(idxs) // 5)
        early = st.mean([st.mean(d[i]) for i in idxs[:q]])
        late = st.mean([st.mean(d[i]) for i in idxs[-q:]])
        print(f"   {k:<16}{int(early):>9,} -> {int(late):>9,} chars  "
              f"(x{late/max(1,early):.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

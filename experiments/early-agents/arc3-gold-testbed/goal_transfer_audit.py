#!/usr/bin/env python3
"""Audit cross-level goal transfer across every game that solved level 1.

Hypothesis under test: the wall at level 2 is not budget and not throughput, it
is that the agent adopts the level-1 goal as the level-2 goal and then spends
all its turns pursuing it.

This is deliberately a *cheap* audit: it reads the transcripts and reports the
level-1 goal sentence next to the first sentence the agent writes after the
level transition, so the overlap (or its absence) is visible rather than scored
by a proxy metric.

Usage:
    goal_transfer_audit.py <transcripts_dir>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

MARKER = re.compile(r"^\[([A-Z][A-Z _]{2,30})\]\s*$", re.M)
GOAL_SENT = re.compile(
    r"[^.\n]{0,130}(?:goal|objective|target)[^.\n]{0,170}\.", re.I)
NEW_LEVEL = re.compile(r"progressed to a new level|level changed|NEW level", re.I)


def sections(text: str) -> list[tuple[str, str]]:
    ms = list(MARKER.finditer(text))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append((m.group(1).strip(), text[m.end():end]))
    return out


def main() -> int:
    root = Path(sys.argv[1])
    rows = []
    for f in sorted(root.glob("*.txt")):
        text = f.read_text(encoding="utf-8", errors="replace")
        secs = sections(text)
        trans = None
        for i, (name, body) in enumerate(secs):
            if name == "USER PROMPT" and NEW_LEVEL.search(body):
                trans = i
                break
        if trans is None:
            rows.append((f.name.split("-")[0], "NO-TRANSITION", [], []))
            continue

        before = [s for s in secs[:trans] if s[0] == "THINKING"]
        after = [s for s in secs[trans:] if s[0] == "THINKING"]
        g_before = []
        for _n, b in before:
            g_before.extend(GOAL_SENT.findall(b))
        g_after = []
        for _n, b in after[:4]:
            g_after.extend(GOAL_SENT.findall(b))
        rows.append((f.name.split("-")[0], f"transition@sec{trans}",
                     g_before[-2:], g_after[:2]))

    print(f"{'game':<8}{'transition':<20}")
    for game, how, gb, ga in rows:
        print("=" * 94)
        print(f"{game:<8}{how}")
        print("  LEVEL-1 goal statements the agent committed to:")
        for s in gb or ["(none found)"]:
            print(f"    - {' '.join(s.split())[:200]}")
        print("  AFTER the transition, goal statements it uses:")
        for s in ga or ["(none found)"]:
            print(f"    - {' '.join(s.split())[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

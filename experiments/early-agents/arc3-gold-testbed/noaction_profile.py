"""Classify the python tool calls that do NOT execute an action.

For each transcript, every `[TOOL CALL]`-like python code block is inspected;
blocks that never call `action(` are bucketed by what they do (print grid,
diff, object segmentation, colour histogram, workspace helper defs, ...).
The goal: find inspection work the host could pre-render into the prompt so
the model stops spending a whole LLM request on it.

Usage: bash run.sh noaction_profile.py TRANSCRIPT_DIR
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

SECTION = re.compile(r"^\[([A-Z][A-Z /_:-]+)\]\s*$", re.M)
CODE_FENCE = re.compile(r"<parameter=code>\n?(.*?)</parameter>", re.S)

BUCKETS = [
    ("action", re.compile(r"\baction\s*\(")),
    ("define_helper", re.compile(r"^\s*(def|class)\s+\w+", re.M)),
    ("diff_frames", re.compile(r"diff|changed|!=\s*prev|prev\b|before\b|history\[-2\]", re.I)),
    ("segment_objects", re.compile(r"component|flood|bfs|dfs|label\(|objects?\b|blob|region", re.I)),
    ("count_colors", re.compile(r"Counter|unique|bincount|histogram|count\(", re.I)),
    ("print_grid", re.compile(r"print\s*\(.*(grid|frame|board|rows?)", re.I)),
    ("crop_or_slice", re.compile(r"\[\s*\d+\s*:\s*\d+\s*\]|crop|slice|window", re.I)),
    ("history_inspect", re.compile(r"history|get_history|transitions?", re.I)),
    ("valid_actions", re.compile(r"valid_actions|available_actions", re.I)),
    ("other", re.compile(r".", re.S)),
]


def sections(text: str):
    marks = list(SECTION.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        yield m.group(1), text[m.end() : end]


def classify(code: str) -> str:
    for name, pat in BUCKETS:
        if pat.search(code):
            return name
    return "other"


def main() -> None:
    d = Path(sys.argv[1])
    files = sorted(d.glob("*_p0.txt")) or sorted(d.glob("*.txt"))
    buckets: Counter[str] = Counter()
    per_game_noaction: list[int] = []
    per_game_total: list[int] = []
    sample: dict[str, list[str]] = {}
    section_names: Counter[str] = Counter()
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        n_total = n_noact = 0
        for name, body in sections(text):
            section_names[name] += 1
            if "TOOL" not in name and "ASSISTANT" not in name and "CALL" not in name:
                continue
            for code in CODE_FENCE.findall(body):
                n_total += 1
                b = classify(code)
                buckets[b] += 1
                if b != "action":
                    n_noact += 1
                    sample.setdefault(b, [])
                    if len(sample[b]) < 3:
                        sample[b].append(code.strip()[:300])
        per_game_total.append(n_total)
        per_game_noaction.append(n_noact)
    print(f"{len(files)} transcripts; sections seen: {dict(section_names.most_common(12))}")
    tot = sum(per_game_total)
    print(f"python tool calls: {tot}  no-action: {sum(per_game_noaction)} ({100.0 * sum(per_game_noaction) / max(1, tot):.0f}%)")
    for b, n in buckets.most_common():
        print(f"  {b:18s} {n:5d}  {100.0 * n / max(1, tot):5.1f}%")
    for b, codes in sample.items():
        print(f"\n--- sample: {b} ---")
        for c in codes:
            print("  | " + c.replace("\n", "\n  | "))


if __name__ == "__main__":
    main()

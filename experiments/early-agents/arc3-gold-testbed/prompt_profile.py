"""Profile prompt composition in a transcript directory.

For each transcript: size of the system prompt, number of LLM requests,
mean size of user prompts, tool results and assistant reasoning/content,
plus tokens reported in [ANALYZER STATUS] lines if present.
Sizes are in characters (tokens ~ chars/3.6 for this mixed text).
"""
from __future__ import annotations

import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SECTION = re.compile(r"^\[([A-Z][A-Z /_-]+)\]\s*$", re.M)


def sections(text: str):
    marks = list(SECTION.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        yield m.group(1), text[m.end():end]


def profile(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    sizes: dict[str, list[int]] = defaultdict(list)
    for name, body in sections(text):
        sizes[name].append(len(body))
    tokens = [int(x) for x in re.findall(r"total tokens[^0-9]*([0-9]+)", text)]
    prompt_tokens = [int(x) for x in re.findall(r"prompt_tokens[\"']?[:=]\s*([0-9]+)", text)]
    return {"file": path.name, "sizes": sizes, "tokens": tokens[-1] if tokens else None, "prompt_tokens": prompt_tokens}


def main():
    d = Path(sys.argv[1])
    files = sorted(d.glob("*_p0.txt"))
    agg: dict[str, list[int]] = defaultdict(list)
    counts: dict[str, list[int]] = defaultdict(list)
    for f in files:
        p = profile(f)
        for k, v in p["sizes"].items():
            agg[k].extend(v)
            counts[k].append(len(v))
    print(f"{len(files)} transcripts")
    for k in sorted(agg, key=lambda k: -sum(agg[k])):
        v = agg[k]
        print(f"{k:28s} n/game={statistics.mean(counts[k]):6.1f}  mean_chars={statistics.mean(v):8.0f}  total_chars/game={sum(v)/len(files):10.0f}")
    # first-request composition for one file
    f = files[0]
    text = f.read_text(encoding="utf-8", errors="replace")
    secs = list(sections(text))
    print("\nfirst 12 sections of", f.name)
    for name, body in secs[:12]:
        print(f"  {name:26s} {len(body):7d} chars")


if __name__ == "__main__":
    main()

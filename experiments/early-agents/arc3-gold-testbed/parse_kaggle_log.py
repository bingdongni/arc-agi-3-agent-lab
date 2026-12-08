"""Extract interesting lines from a downloaded Kaggle kernel log.

The log is a stream of JSON objects with an escaped `data` field. Reading it as
plain text is unreadable, and grepping it with shell quoting is painful, so this
decodes the stream and filters on substrings.

Usage:
    python parse_kaggle_log.py LOG [PATTERN,PATTERN,...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_PATTERNS = [
    "MODEL AUDIT OK",
    "CAPACITY PLAN {",
    "CUDA GPU check passed",
    "[smoke]",
    "[schedule] scheduler exit",
    "[finished]",
    "note=",
]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    patterns = sys.argv[2].split(",") if len(sys.argv) > 2 else DEFAULT_PATTERNS
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = []
    for chunk in re.findall(r'"data":"(.*?)"\}', raw):
        try:
            lines.append(json.loads('"' + chunk + '"'))
        except Exception:  # noqa: BLE001
            lines.append(chunk)
    seen = set()
    for line in lines:
        line = line.rstrip()
        if not line or line in seen:
            continue
        if any(pat in line for pat in patterns):
            seen.add(line)
            print(line[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

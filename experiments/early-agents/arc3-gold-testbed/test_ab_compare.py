"""Tests for the A/B comparator, plus a smoke test against real runs.

Why this tool exists. The score is a completion ceiling multiplied by an
efficiency term, and a single number cannot say which moved:

    ceiling    = (SUM_{l<=k} w_l) / (SUM_{l<=n} w_l) * 100      w_l = l
    s_l        = min(1.15, h_l / a_l) ** 2

"arm B scored higher" therefore has two opposite readings -- B went deeper, or B
was cheaper -- and they call for different next steps. Without the split, an A/B
is uninterpretable, which is why the tool is tested rather than trusted.

Run with:
    bash _wsl_test.sh test_ab_compare.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_compare import SUMMARY_RE, ceiling          # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def test_ceiling_matches_the_official_formula() -> None:
    """ceiling = (sum of weights of solved levels) / (sum over all levels)."""
    check("6 levels, 4 solved -> 10/21", abs(ceiling(4, 6) - 100 * 10 / 21) < 1e-9,
          f"{ceiling(4, 6):.4f}")
    check("8 levels, 2 solved -> 3/36", abs(ceiling(2, 8) - 100 * 3 / 36) < 1e-9)
    check("nothing solved -> 0", ceiling(0, 6) == 0.0)
    check("all solved -> 100", abs(ceiling(6, 6) - 100.0) < 1e-9)
    check("more solved than exist is clamped", abs(ceiling(9, 6) - 100.0) < 1e-9)
    check("unknown level count -> 0, not a crash", ceiling(3, 0) == 0.0)


def test_scorecard_summary_parses() -> None:
    m = SUMMARY_RE.match("2|ft09-0d8bbf25|done|cancelled:73:4:47.61904761904762")
    check("summary regex matches a real line", m is not None)
    if m:
        check("game id captured", m.group("game") == "ft09-0d8bbf25")
        check("levels captured", m.group("levels") == "4")
        check("score captured", m.group("score").startswith("47.619"))
    check(
        "a malformed line is rejected rather than half-parsed",
        SUMMARY_RE.match("garbage") is None,
    )


def test_cli_runs_on_real_runs() -> None:
    """End-to-end: two runs in, a verdict out. Skips if the runs are absent."""
    runs = Path("/mnt/e/Kaggle/arc3-gold/runs")
    a, b = runs / "taaf-arc3-e-full", runs / "taaf-arc3-c-conc25"
    if not (a / "kaggle_output" / ".per_game_cards.pkl").exists() or not (
        b / "kaggle_output" / ".per_game_cards.pkl"
    ).exists():
        print("    (skipped: run artifacts not present)")
        return
    out = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "ab_compare.py"),
         str(a), str(b)],
        capture_output=True, text=True, timeout=300,
    )
    text = out.stdout
    check("exits cleanly", out.returncode == 0, out.stderr[-300:])
    check("prints a verdict", "VERDICT:" in text)
    check("reports depth", "levels completed (total)" in text)
    check("reports efficiency", "actions / human" in text)


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n--- {name} ---")
            fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): " + ", ".join(FAILURES))
        return 1
    print("all A/B comparator assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

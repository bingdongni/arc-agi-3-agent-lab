"""R1 throughput + P-layer utilization analyzer.

Run against a downloaded R1 output directory (e.g. kernel_logs_r1/) and compare
with the v20 baseline summary. Metrics:
  - per-game and total: actions, generated tokens, token/action, position
    of the run in wallclock (drift), generated_tokens/sec
  - P-layer usage: count of p_layer_hint occurrences and plan_known_transitions
    / get_symbolic_hint tool calls in transcripts + whether transitions were
    recorded (transitions_recorded > 0) in the p_layer_hint payloads.

Usage:
    python analyze_r1.py <r1_output_dir> [--v20-summary kernel_logs_v20/summary.txt]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

_PHINT_RE = re.compile(r'"p_layer_hint"\s*:\s*\{')
_TRANS_RE = re.compile(r'"transitions_recorded"\s*:\s*(\d+)')
# Actual LLM tool *invocations*: JSON tool_call name fields, distinct from the
# tool descriptions that appear in every system prompt.
_CALL_GETSYM_RE = re.compile(r'"name"\s*:\s*"get_symbolic_hint"')
_CALL_PLAN_RE = re.compile(r'"name"\s*:\s*"plan_known_transitions"')


def _load_json_safe(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return {"__error__": f"{type(exc).__name__}: {exc}"}


def analyze_benchmark(root: Path) -> None:
    bench = _load_json_safe(root / "benchmark.json")
    if "__error__" in bench or not isinstance(bench.get("game_runs"), list):
        print(f"[benchmark] skipped: {bench.get('__error__')}")
        return
    runs = bench["game_runs"]
    tot_actions = 0
    tot_tokens = 0
    tot_uncached = 0
    print("[benchmark] per-game throughput")
    print(f"{'game':<20} {'act':>5} {'tok':>10} {'tok/act':>8} {'tok/s':>8} {'wt_s':>8} {'score':>6}")
    for r in runs:
        h = r.get("history", [])
        acts = len(h)
        gen = sum(a.get("generated_tokens", 0) for a in h)
        unc = sum(a.get("uncached_input_tokens", 0) for a in h)
        wt = r.get("final_wallclock_seconds") or 0.0
        score = r.get("final_score")
        tok_s = (gen / wt) if wt else 0.0
        tok_act = (gen / acts) if acts else 0.0
        tot_actions += acts
        tot_tokens += gen
        tot_uncached += unc
        print(f"{str(r.get('game_id')):<20} {acts:>5} {gen:>10} {tok_act:>8.0f} {tok_s:>8.1f} {wt:>8.1f} {str(score):>6}")
    wall = bench.get("end_time", "") or bench.get("start_time", "")
    print(f"[benchmark] TOTAL actions={tot_actions} tokens={tot_tokens} uncached_in={tot_uncached}")
    print(f"[benchmark] avg token/action={tot_tokens / max(tot_actions, 1):.0f}")
    print(f"[benchmark] window(utc)={bench.get('start_time')} -> {bench.get('end_time')}")


def analyze_p_layer(root: Path) -> None:
    """Scan transcripts/prompts for p_layer_hint occupancy and tool calls."""
    trans_records: list[int] = []
    hint_mentions = 0
    getsym_calls = 0
    plan_calls = 0
    files = list((root / "transcripts").glob("*.txt")) if (root / "transcripts").exists() else []
    files += list((root / "prompts").glob("*.log")) if (root / "prompts").exists() else []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hint_mentions += len(_PHINT_RE.findall(text))
        getsym_calls += len(_CALL_GETSYM_RE.findall(text))
        plan_calls += len(_CALL_PLAN_RE.findall(text))
        for m in _TRANS_RE.finditer(text):
            try:
                trans_records.append(int(m.group(1)))
            except ValueError:
                pass
    print(f"[p_layer] files_scanned={len(files)} hint_mentions={hint_mentions} "
          f"get_symbolic_hint_calls={getsym_calls} plan_known_transitions_calls={plan_calls}")
    if trans_records:
        nz = sum(1 for v in trans_records if v > 0)
        print(f"[p_layer] transitions_recorded samples={len(trans_records)} nonzero={nz} "
              f"max={max(trans_records)} mean={sum(trans_records) / len(trans_records):.1f}")
    else:
        print("[p_layer] no transitions_recorded payloads parsed (P-layer may be inert or logs not captured)")


def compare_v20(root: Path, v20_summary: Path | None) -> None:
    print("\n[v20 comparison]")
    if not v20_summary or not v20_summary.is_file():
        print("  v20 summary not provided; skipping comparison.")
        return
    lines = v20_summary.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in lines:
        if ln.startswith(("total actions", "total tokens", "generated tokens/sec", "mean score")):
            print("  v20:", ln.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--v20-summary", type=Path, default=Path("kernel_logs_v20/summary.txt"))
    args = ap.parse_args()
    analyze_benchmark(args.root)
    analyze_p_layer(args.root)
    compare_v20(args.root, args.v20_summary)


if __name__ == "__main__":
    main()
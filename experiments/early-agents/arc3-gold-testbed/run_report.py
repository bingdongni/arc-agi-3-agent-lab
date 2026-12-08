#!/usr/bin/env python3
"""One-command report for a finished run's kernel log.

Every GPU hour is scarce, so each run has to be read the same way. The numbers
that decide the next experiment are all in the log but scattered across
individual JSON events:

* the score progression and final per-game table,
* the scheduler's own request/grant accounting (the real throughput ceiling),
* the timeout actuals, which are the difference between "slow" and "broken".

Usage:
    run_report.py <kernel.log> [more.log ...]
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

GAME_RE = re.compile(
    r"^([a-z0-9]{4}-[0-9a-f]{8}):\s*score=([\d.]+),\s*levels=([\d.]+)/(\d+),\s*"
    r"actions=(\d+),\s*tokens=(\d+)"
)


def load_events(path: Path) -> list[tuple[float, str, str]]:
    events: list[tuple[float, str, str]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip().lstrip(",")
            if not s.startswith("{"):
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            t = rec.get("time")
            if isinstance(t, (int, float)):
                events.append((float(t), str(rec.get("stream_name", "?")),
                               str(rec.get("data", ""))))
    return events


def efficiency_section(path: Path) -> dict:
    """Official score split into depth loss vs efficiency loss, from the run's own
    ``benchmark.json``.

    This is the accounting that decides the next experiment, and it was missing
    from the one-command report. The official per-level score is

        s_k = min(115, (h_k / a_k)**2 * 100)

    i.e. *squared* in the action ratio, so a level that takes twice the human
    baseline scores a quarter. Two very different fixes hide inside the single
    mean: levels never reached (depth) and actions overspent on the levels that
    were reached (efficiency). The human baselines `h_k` are carried in the run's
    own benchmark, so nothing has to be assumed.
    """
    print("\n-- official score & action efficiency (the squared term) --")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import score_decomposition as sd
    except Exception as exc:  # noqa: BLE001 -- the report must not die on this
        print(f"   (score_decomposition unavailable: {exc})")
        return {}
    bench = sd.find_benchmark(path)
    if bench is None:
        print(f"   no benchmark.json near {path} -- cannot price the actions")
        return {}
    try:
        data = json.loads(bench.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"   {bench}: unreadable ({exc})")
        return {}
    rows = [d for r in (data.get("game_runs") or []) if (d := sd.decomposition(r)) is not None]
    if not rows:
        print(f"   {bench}: no game carried human baselines")
        return {}

    n = len(rows)
    mean_got = sum(r["achieved"] for r in rows) / n
    mean_cap = sum(r["cap"] for r in rows) / n
    depth = sum(r["depth_loss"] for r in rows) / n
    eff = sum(r["efficiency_loss"] for r in rows) / n
    ratios = [x for r in rows for x in r["action_ratios"]]

    print(f"   baselines : {bench}")
    print(f"   levels    : {sum(r['completed'] for r in rows)} completed"
          f" / {sum(r['n_levels'] for r in rows)} available"
          f"   games that cleared >=1 : {sum(1 for r in rows if r['completed'] > 0)}/{n}")
    print(f"   MEAN official score     = {mean_got:6.2f}")
    print(f"   MEAN cap (perfect play) = {mean_cap:6.2f}"
          f"   realized {mean_got / max(mean_cap, 1e-9) * 100:.1f}% of it")
    print(f"   depth loss  (100 - cap) = {depth:6.2f}   <- levels never reached")
    print(f"   efficiency loss         = {eff:6.2f}   <- actions overspent on reached levels")
    if ratios:
        print(f"   a_k/h_k on completed levels: median {st.median(ratios):.2f}"
              f"  worst {max(ratios):.2f}  best {min(ratios):.2f}   (1.00 == human parity)")
        print("   score 50 needs a_k <= 1.40x human;  score 5 needs a_k <= 4.4x human")
    # The two fixes are not interchangeable, so report what each one buys. On the
    # measured runs the split is lopsided -- efficiency is already near human
    # parity on the levels that do get cleared, and almost all of the missing
    # score is levels that were never reached -- but that has to be re-measured
    # per run rather than assumed, which is why both numbers are printed.
    deeper = 0.0
    for r in rows:
        if r["completed"] < r["n_levels"]:
            total_w = r["n_levels"] * (r["n_levels"] + 1) / 2
            new_done = r["completed"] + 1
            new_cap = 100.0 * (new_done * (new_done + 1) / 2) / total_w
            deeper += new_cap * min(1.0, r["eff_realization"])
    deeper_mean = deeper / n
    print(f"   IF perfect efficiency, same levels   : {mean_cap:6.2f}"
          f"  (+{mean_cap - mean_got:.2f})")
    print(f"   IF one level deeper, same efficiency : {deeper_mean:6.2f}"
          f"  (+{deeper_mean - mean_got:.2f})")
    return {
        "official_mean_score": mean_got,
        "official_mean_cap": mean_cap,
        "depth_loss": depth,
        "efficiency_loss": eff,
        "baseline_median_ratio": st.median(ratios) if ratios else None,
    }


def report(path: Path) -> dict:
    print("=" * 92)
    print(f"RUN REPORT  {path.name}")
    print("=" * 92)
    ev = load_events(path)
    if not ev:
        print("  (no parsable events)")
        return {}
    print(f"events={len(ev)}  span={ev[0][0]:.0f}s..{ev[-1][0]:.0f}s")

    scores = [(t, d.strip()) for t, _s, d in ev if "mean score" in d]
    print("\n-- score progression --")
    for t, d in scores:
        print(f"   t={t:7.0f}s  {d}")

    # Per-game tables: the last one is the truth.
    blocks: list[tuple[float, list]] = []
    cur, cur_t = [], None
    for t, _s, d in ev:
        m = GAME_RE.match(d.strip())
        if m:
            cur_t = t if cur_t is None else cur_t
            cur.append((m.group(1), float(m.group(2)), float(m.group(3)),
                        int(m.group(4)), int(m.group(5)), int(m.group(6))))
        elif cur:
            blocks.append((cur_t, cur))
            cur, cur_t = [], None
    if cur:
        blocks.append((cur_t, cur))

    out: dict = {}
    if blocks:
        ft, final = blocks[-1]
        print(f"\n-- FINAL PER-GAME TABLE (t={ft:.0f}s, n={len(final)}) --")
        print(f"{'game':<18}{'score':>8}{'levels':>10}{'actions':>9}{'tokens':>11}{'tok/act':>9}")
        for name, sc, lv, n, a, tk in sorted(final, key=lambda r: -r[1]):
            print(f"{name:<18}{sc:>8.2f}{lv:>10.1f}/{n:<3}{a:>9}{tk:>11}"
                  f"{tk/max(1,a):>9.0f}")
        mean = st.mean(r[1] for r in final)
        tot_a = sum(r[4] for r in final)
        tot_t = sum(r[5] for r in final)
        print(f"{'MEAN/TOTAL':<18}{mean:>8.2f}{'':>10}{tot_a:>9}{tot_t:>11}"
              f"{tot_t/max(1,tot_a):>9.0f}")
        out.update(mean_score=mean, total_actions=tot_a, total_tokens=tot_t,
                   games=len(final),
                   levels=sum(r[2] for r in final))
        print(f"\n  levels completed   : {out['levels']}")
        print(f"  actions/game       : {tot_a/len(final):.1f}")
        print(f"  tok/action         : {tot_t/max(1,tot_a):.0f}")

    print("\n-- scheduler accounting (the real ceiling) --")
    for t, _s, d in ev:
        if "[schedule]" in d and ("status" in d or "exit" in d or "budget mode" in d):
            print(f"   t={t:7.0f}s  {d.strip()[:175]}")

    reqs = [int(m.group(1)) for _t, _s, d in ev
            if (m := re.search(r"requests_done=(\d+)", d))]
    if len(reqs) >= 2:
        span = next(t for t, _s, d in ev if f"requests_done={reqs[-1]}" in d)
        print(f"\n  requests completed : {reqs[-1]} in {span:.0f}s "
              f"= {reqs[-1]/span:.4f}/s")
    if reqs and out.get("total_actions"):
        conv = out["total_actions"] / max(1, reqs[-1])
        print(f"  actions/request    : {conv:.2f}"
              "   <- conversion rate; below 1.0 means most turns produced nothing")
        out["actions_per_request"] = conv

    out.update(efficiency_section(path))

    print("\n-- throughput --")
    for t, _s, d in ev:
        if "generated tokens/sec" in d or "total wallclock" in d:
            print(f"   t={t:7.0f}s  {d.strip()}")

    print("\n-- output-cap truncation --")
    truncs = [d.strip() for _t, _s, d in ev if "OUTPUT CAP IS TRUNCATING" in d]
    if truncs:
        print(f"   !! the output cap cut replies off before the model could act"
              f"  ({len(truncs)} warning(s))")
        print(f"   {truncs[0][:220]}")
    else:
        print("   none reported by the agent (see replies_truncated in its status block)")

    print("\n-- timeouts --")
    tos = [d.strip() for _t, _s, d in ev if "timed out" in d or "(timeout)" in d]
    print(f"   count={len(tos)}")
    for d in tos[:12]:
        print(f"     {d[:150]}")

    print("\n-- capacity plan --")
    for _t, _s, d in ev:
        if d.strip().startswith("CAPACITY PLAN {"):
            print(f"   {d.strip()[:400]}")
            break

    print("\n-- run profile --")
    for _t, _s, d in ev:
        if d.strip().startswith("RUN PROFILE {"):
            try:
                prof = json.loads(d.strip()[len("RUN PROFILE "):])
                for k in ("reasoning_effort", "vllm_extra_args", "vllm_profile",
                          "context_policy", "temperature", "enable_thinking",
                          "served_model_name", "kaggle_gpu_type", "seed_mode"):
                    print(f"   {k:<20} {prof.get(k)}")
            except json.JSONDecodeError:
                print(f"   {d.strip()[:300]}")
            break

    print("\n-- distinct stderr (deduped) --")
    errs: Counter[str] = Counter()
    for _t, s, d in ev:
        if s == "stderr" and d.strip() and "Warning" not in d:
            errs[re.sub(r"\d+\.\d+", "N", d.strip())[:130]] += 1
    for msg, n in errs.most_common(12):
        print(f"   x{n:<5} {msg}")
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        report(Path(arg))

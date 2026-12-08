"""Summarise one or more ARC-AGI-3 harness runs (benchmark.json [+ serve.log]) and compare them.

Usage:  python analyze_run.py <dir_or_benchmark.json> [more ...]
Each argument may be a directory that contains benchmark.json (searched recursively) and optionally serve.log.
Prints, per run: score, levels, tokens, harness-side tok/s, score-vs-time curve, long-think time share,
per-game table; and from serve.log: decode throughput & speculative accept length when #running-req >= 8.
"""
import glob, json, os, re, sys, datetime as dt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def find(path, name):
    if os.path.isfile(path) and os.path.basename(path) == name:
        return path
    hits = glob.glob(os.path.join(path, "**", name), recursive=True)
    return hits[0] if hits else None


def game_score(L, h, done):
    W = L * (L + 1) / 2
    tot = capw = 0.0
    for k, a in done:
        s = min(115.0, 100.0 * (h[k - 1] / a) ** 2) if a > 0 else 0.0
        tot += k * s; capw += k
    return min(tot / W, 100.0 * capw / W)


def parse_serve_log(p):
    thr, acc, run, use = [], [], [], []
    rx_thr = re.compile(r"gen throughput \(token/s\):\s*([\d.]+)")
    rx_acc = re.compile(r"accept len:\s*([\d.]+)")
    rx_run = re.compile(r"#running-req:\s*(\d+)")
    rx_use = re.compile(r"(?:full )?token usage:\s*([\d.]+)")
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Decode batch" not in line: continue
            m = rx_thr.search(line)
            if not m: continue
            thr.append(float(m.group(1)))
            a = rx_acc.search(line); r = rx_run.search(line); u = rx_use.search(line)
            acc.append(float(a.group(1)) if a else np.nan)
            run.append(int(r.group(1)) if r else -1)
            use.append(float(u.group(1)) if u else np.nan)
    return np.array(thr), np.array(acc), np.array(run), np.array(use)


def analyse(arg):
    bp = find(arg, "benchmark.json")
    if not bp:
        print(f"[{arg}] benchmark.json not found"); return None
    d = json.load(open(bp, encoding="utf-8"))
    t0 = dt.datetime.fromisoformat(d["start_time"]); t1 = dt.datetime.fromisoformat(d["end_time"])
    dur = (t1 - t0).total_seconds()
    games = d["game_runs"]
    rows = []; toks_all = []; gap_all = []; gen_all = []
    levels = 0; nlev = 0
    T = max(g["final_wallclock_seconds"] for g in games)
    for g in games:
        L = g["number_of_levels"]; h = g["base_actions_per_level"]; apl = g["actions_per_level"]; H = g["history"]
        cum = np.cumsum(apl); comp = []
        for k in range(1, g["levels_completed"] + 1):
            idx = int(cum[k - 1]) - 1
            comp.append((k, apl[k - 1], H[idx]["wallclock_seconds"] if 0 <= idx < len(H) else None))
        toks = sum(x.get("generated_tokens", 0) for x in H)
        prev = 0.0
        for x in H:
            gap_all.append(x["wallclock_seconds"] - prev); prev = x["wallclock_seconds"]; gen_all.append(x.get("generated_tokens", 0))
        rows.append((g["game_id"][:4], L, g["levels_completed"], g["state"], g["final_score"], len(H), toks, comp, h))
        levels += g["levels_completed"]; nlev += L; toks_all.append(toks)
    scores = [r[4] for r in rows]
    tot_tok = sum(toks_all)
    gen = np.array(gen_all); gap = np.array(gap_all)
    print(f"\n===== {arg}")
    # active window = from the earliest first action (server ready) to the last game end; excludes the ~9-11 min model load
    def _first_model_action(g):
        for x in g["history"]:
            if x.get("generated_tokens", 0) > 0:
                return x["wallclock_seconds"]
        return float("inf")
    first_act = min((_first_model_action(g) for g in games), default=0.0)
    if not np.isfinite(first_act): first_act = 0.0
    active = max(1.0, T - first_act)
    print(f"games {len(games)}  duration {dur:.0f}s  mean score {np.mean(scores):.3f}  levels {levels}/{nlev}  "
          f"total gen tokens {tot_tok}  harness tok/s {tot_tok/dur:.0f}  ACTIVE-window tok/s {tot_tok/active:.0f} (window {active:.0f}s)  "
          f"tokens/game {tot_tok/len(games):.0f}  tokens/action {tot_tok/max(1,len(gen)):.0f}  levels per Mtok {1e6*levels/max(1,tot_tok):.1f}")
    # score vs time curve
    ts = np.linspace(0, T, 11)
    cur = []
    for t in ts:
        cur.append(np.mean([game_score(L, h, [(k, a) for k, a, tt in comp if tt is not None and tt <= t]) for _, L, _, _, _, _, _, comp, h in rows]))
    print("score(t) at 0..100% of budget:", " ".join(f"{c:5.1f}" for c in cur))
    for C in (4096, 8192, 12288):
        big = gen >= C
        print(f"actions with gen>={C}: {100*big.mean():4.1f}% of actions, {100*gap[big].sum()/max(1e-9,gap.sum()):4.1f}% of action-gap time")
    if len(sys.argv) <= 3:   # per-game table only for small comparisons
        print(f"{'game':5}{'L':>3}{'done':>5} {'state':8}{'score':>7}{'acts':>6}{'tokens':>9}")
        for r in sorted(rows, key=lambda r: -r[4]):
            print(f"{r[0]:5}{r[1]:>3}{r[2]:>5} {r[3]:8}{r[4]:>7.2f}{r[5]:>6}{r[6]:>9}")
    sl = find(os.path.dirname(bp) if os.path.isfile(arg) else arg, "serve.log")
    if sl:
        thr, acc, run, use = parse_serve_log(sl)
        if len(thr):
            m = run >= 8
            print(f"serve.log decode batches: {len(thr)} ; with >=8 running: {m.sum()}")
            if m.sum():
                print(f"  gen throughput (>=8 running): mean {thr[m].mean():.0f} median {np.median(thr[m]):.0f} p90 {np.percentile(thr[m],90):.0f} tok/s ; "
                      f"accept len mean {np.nanmean(acc[m]):.2f} ; kv token usage max {np.nanmax(use):.2f}")
    return dict(path=arg, score=float(np.mean(scores)), levels=levels, toks=tot_tok, dur=dur, tps=tot_tok / active)


if __name__ == "__main__":
    res = [analyse(a) for a in sys.argv[1:]]
    res = [r for r in res if r]
    if len(res) > 1:
        print("\n===== comparison")
        base = res[0]
        for r in res:
            nm = os.path.basename(r['path'].rstrip('/' + chr(92)))
            print(f"{nm:28s} score {r['score']:6.2f}  levels {r['levels']:4d}  harness tok/s {r['tps']:6.0f} ({100*(r['tps']/base['tps']-1):+5.1f}%)  "
                  f"levels/Mtok {1e6*r['levels']/max(1,r['toks']):5.1f}")

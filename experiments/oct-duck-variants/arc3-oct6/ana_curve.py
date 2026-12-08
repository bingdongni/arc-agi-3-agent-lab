import json, glob, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
fn = glob.glob(r"E:/Kaggle/arc3-oct6/out/base/**/benchmark.json", recursive=True)[0]
d = json.load(open(fn, encoding="utf-8"))
games = d["game_runs"]

def game_score(L, h, a_done):
    # a_done: list of (level_index_1based, actions) for completed levels
    W = L * (L + 1) / 2
    tot = 0.0; capw = 0
    for k, a in a_done:
        s = min(115.0, 100.0 * (h[k-1] / a) ** 2) if a > 0 else 0.0
        tot += k * s; capw += k
    return min(tot / W, 100.0 * capw / W)

# reconstruct completion time of each level
recs = []
mismatch = 0
for g in games:
    L = g["number_of_levels"]; h = g["base_actions_per_level"]; apl = g["actions_per_level"]; H = g["history"]
    cum = np.cumsum(apl)
    comp = []
    for k in range(1, L + 1):
        a = apl[k-1]
        if k <= g["levels_completed"]:
            idx = int(cum[k-1]) - 1
            t = H[idx]["wallclock_seconds"] if 0 <= idx < len(H) else None
            comp.append((k, a, t))
    fs = game_score(L, h, [(k, a) for k, a, t in comp])
    if abs(fs - g["final_score"]) > 0.5: mismatch += 1
    recs.append((g["game_id"][:4], L, h, comp, g["final_score"], fs))
print("games", len(recs), "score mismatches>0.5:", mismatch)
T = 7256.0
ts = np.linspace(0, T, 25)
curve = []
for t in ts:
    tot = 0.0
    for gid, L, h, comp, fsc, fs in recs:
        done = [(k, a) for k, a, tt in comp if tt is not None and tt <= t]
        tot += game_score(L, h, done)
    curve.append(tot / len(recs))
for t, c in zip(ts, curve):
    print(f"t={t:6.0f}s ({100*t/T:5.1f}%)  mean score {c:6.2f}")
# marginal: score gain in last 20% / 10%
def at(frac): 
    t = frac * T; return np.interp(t, ts, curve)
print("S(50%%)=%.2f S(70%%)=%.2f S(80%%)=%.2f S(90%%)=%.2f S(100%%)=%.2f" % (at(.5), at(.7), at(.8), at(.9), at(1.0)))
print("slope last 10%%: %.2f pts per 10%% time ; last 20%%: %.2f per 10%%" % ((at(1.0)-at(.9)), (at(1.0)-at(.8))/2))
# level completions over time
alltimes = sorted([tt for _, _, _, comp, _, _ in recs for k, a, tt in comp if tt is not None])
print("level completion times (s) quantiles:", np.percentile(alltimes, [10, 25, 50, 75, 90, 100]).round(0))
by_level = {}
for gid, L, h, comp, fsc, fs in recs:
    for k, a, tt in comp:
        by_level.setdefault(k, []).append(tt)
for k in sorted(by_level): print(f" level {k}: n={len(by_level[k])} median completion t={np.median(by_level[k]):.0f}s max={max(by_level[k]):.0f}")

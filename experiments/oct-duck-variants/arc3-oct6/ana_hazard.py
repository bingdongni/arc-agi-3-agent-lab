import json, glob, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
fn = glob.glob(r"E:/Kaggle/arc3-oct6/out/base/**/benchmark.json", recursive=True)[0]
d = json.load(open(fn, encoding="utf-8"))
obs = []   # (level, tokens_spent, completed(bool), actions, game)
for g in d["game_runs"]:
    H = g["history"]; apl = g["actions_per_level"]; L = g["number_of_levels"]; done = g["levels_completed"]
    cum = np.cumsum(apl); start = 0
    for k in range(1, L + 1):
        n = apl[k-1]
        if k <= done:
            seg = H[start:start+n]; toks = sum(x.get("generated_tokens", 0) for x in seg)
            obs.append((k, toks, True, n, g["game_id"][:4])); start += n
        else:
            seg = H[start:]; toks = sum(x.get("generated_tokens", 0) for x in seg)
            obs.append((k, toks, False, len(seg), g["game_id"][:4]))   # in progress at end, censored
            break
obs = [o for o in obs]
print("level-attempts:", len(obs), " completed:", sum(o[2] for o in obs), " censored:", sum(not o[2] for o in obs))
def km(sub, grid):
    t = np.array([o[1] for o in sub], float); e = np.array([o[2] for o in sub], bool)
    S = []; 
    order = np.argsort(t); t = t[order]; e = e[order]
    n = len(t); s = 1.0; res = {}
    uniq = np.unique(t[e])
    cur = 1.0; ui = 0; out = []
    for x in grid:
        s = 1.0
        for u in uniq:
            if u > x: break
            at_risk = (t >= u).sum(); d_ = ((t == u) & e).sum()
            s *= (1 - d_ / max(at_risk, 1))
        out.append(s)
    return np.array(out)
grid = [0, 5000, 10000, 20000, 40000, 60000, 80000, 100000, 150000, 200000, 300000]
for name, sub in (("level 1", [o for o in obs if o[0] == 1]), ("levels>=2", [o for o in obs if o[0] >= 2]), ("all levels", obs)):
    S = km(sub, grid)
    ts = [o[1] for o in sub if o[2]]
    print(f"\n{name}: n={len(sub)} completed={len(ts)}  median tokens (completed)={np.median(ts):.0f}  mean={np.mean(ts):.0f}")
    print("  token x      :", " ".join(f"{x//1000:>6}k" for x in grid))
    print("  S(x) KM      :", " ".join(f"{s:7.3f}" for s in S))
    # conditional completion prob in next 40k tokens given survival to x
    c = []
    for i, x in enumerate(grid):
        j = np.searchsorted(grid, x + 40000)
        if j < len(grid) and S[i] > 0: c.append(1 - S[j] / S[i])
        else: c.append(float("nan"))
    print("  P(done in next 40k | alive at x):", " ".join(f"{v:6.3f}" for v in c))
# restart analysis: expected levels completed vs cutoff using renewal-reward under independence assumption (rough)
sub = [o for o in obs if o[0] >= 2]
print("\nHazard summary levels>=2 (counts by token-spent bucket):")
buckets = [(0, 20000), (20000, 50000), (50000, 100000), (100000, 200000), (200000, 10**9)]
for lo, hi in buckets:
    atrisk = [o for o in sub if o[1] >= lo]
    ev = [o for o in sub if o[2] and lo <= o[1] < hi]
    exposure = sum(min(o[1], hi) - lo for o in atrisk)
    print(f"  tokens {lo//1000:>4}k-{(hi//1000 if hi<10**9 else 'inf'):>4}k: at risk {len(atrisk):3d}  completions {len(ev):3d}  hazard per 10k tokens = {10000*len(ev)/max(exposure,1):.4f}")

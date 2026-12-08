import json, glob, sys, numpy as np, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
fn = glob.glob(r"E:/Kaggle/arc3-oct6/out/base/**/benchmark.json", recursive=True)[0]
d = json.load(open(fn, encoding="utf-8"))
rows = []   # per action: game, idx, level, gen, gap_s, completes_level, actions_since_level_start, level_done_flag
for g in d["game_runs"]:
    H = g["history"]; apl = g["actions_per_level"]; L = g["number_of_levels"]; done = g["levels_completed"]
    cum = np.cumsum(apl)
    prev_t = 0.0
    lvl = 1; start_idx = 0
    comp_idx = set(int(cum[k-1]) - 1 for k in range(1, done + 1))
    level_of = []
    li = 1
    for i in range(len(H)):
        level_of.append(li)
        if i in comp_idx: li += 1
    for i, x in enumerate(H):
        t = x["wallclock_seconds"]; gap = t - prev_t; prev_t = t
        rows.append(dict(game=g["game_id"][:4], i=i, level=level_of[i], gen=x.get("generated_tokens", 0), gap=gap,
                         comp=(i in comp_idx), level_done=(level_of[i] <= done), nl=L, state=g["state"]))
print("actions", len(rows))
gens = np.array([r["gen"] for r in rows]); gaps = np.array([r["gap"] for r in rows]); comp = np.array([r["comp"] for r in rows])
tot_gap = gaps.sum()
bins = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 10**9)]
print(f"{'gen bucket':>14}{'n':>6}{'%acts':>7}{'%time':>7}{'%tokens':>8}{'P(complete)':>12}  {'P(level eventually done)':>26}")
for lo, hi in bins:
    m = (gens >= lo) & (gens < hi)
    ld = np.array([r["level_done"] for r in rows])
    print(f"{lo:>6}-{hi if hi<10**9 else 'inf':>7}{m.sum():>6}{100*m.mean():>7.1f}{100*gaps[m].sum()/tot_gap:>7.1f}{100*gens[m].sum()/gens.sum():>8.1f}{comp[m].mean():>12.3f}  {ld[m].mean():>26.3f}")
# next-k completion after a long action
print("\nP(level completes within next k actions | this action's gen bucket)")
by_game = collections.defaultdict(list)
for r in rows: by_game[r["game"]].append(r)
for k in (1, 3, 10):
    out = []
    for lo, hi in bins:
        hit = n = 0
        for gname, rs in by_game.items():
            for j, r in enumerate(rs):
                if lo <= r["gen"] < hi:
                    n += 1
                    if any(rs[jj]["comp"] for jj in range(j, min(j + k, len(rs)))): hit += 1
        out.append(f"{hit/max(n,1):.3f}")
    print(f" k={k:>2}: " + "  ".join(out))
# is a long action more likely on levels that were never completed (stuck)?
stuck = np.array([not r["level_done"] for r in rows])
print("\nshare of actions on levels never completed:", stuck.mean().round(3))
for lo, hi in bins:
    m = (gens >= lo) & (gens < hi)
    print(f"  gen {lo:>6}-{hi if hi<10**9 else 'inf':>7}: share on never-completed levels = {stuck[m].mean():.3f}  (time {gaps[m & stuck].sum():.0f}s of {gaps[m].sum():.0f}s)")
# counterfactual: cap per-action generation at C tokens; time saved on stuck vs on completed levels
for C in (3072, 4096, 6144, 8192, 12288):
    over = np.clip(gens - C, 0, None)
    # time per token approx = gap / gen for those actions
    t_per_tok = np.where(gens > 0, gaps / np.maximum(gens, 1), 0)
    saved = (over * t_per_tok)
    print(f"cap {C:>6}: saved time {saved.sum():8.0f}s = {100*saved.sum()/tot_gap:5.1f}% of action-gap time ; of which on never-completed levels {100*saved[stuck].sum()/saved.sum():5.1f}% ; acts affected {100*(gens>C).mean():.1f}%")

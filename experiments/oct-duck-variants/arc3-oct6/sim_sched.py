import numpy as np, heapq, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
rng = np.random.default_rng(1)
# empirical KM survival (levels>=2) from base run: tokens -> S
xs = np.array([0, 5e3, 1e4, 2e4, 4e4, 6e4, 8e4, 1e5, 1.5e5, 2e5])
Sv = np.array([1.0, .92, .829, .61, .387, .246, .176, .161, .143, .143])  # tail beyond 150k: 14.3% never (censored)
def sample_T(n, never_frac=None):
    u = rng.random(n)           # survival prob target
    T = np.empty(n)
    for i, p in enumerate(u):
        if p < Sv[-1]: T[i] = np.inf
        else:
            # invert piecewise-linear S
            j = np.searchsorted(-Sv, -p)
            j = min(max(j, 1), len(xs)-1)
            x0, x1, s0, s1 = xs[j-1], xs[j], Sv[j-1], Sv[j]
            T[i] = x0 + (s0 - p) / max(s0 - s1, 1e-9) * (x1 - x0)
    return T
G = 110; L = 7; W = L*(L+1)/2
def run(policy, per_game_budget=175_000, chunk=5_000, game_corr=0.0, seed=0):
    global rng
    rng = np.random.default_rng(seed)
    # per game difficulty multiplier (lognormal) to induce correlation across levels
    mult = np.exp(rng.normal(0, game_corr, G)) if game_corr > 0 else np.ones(G)
    req = np.array([[sample_T(1)[0] * mult[g] for _ in range(L)] for g in range(G)])
    level = np.zeros(G, int); age = np.zeros(G); done_tokens = 0.0
    B = per_game_budget * G
    spent = 0.0
    gspent = np.zeros(G)
    while spent < B:
        # choose game to advance by chunk tokens
        if policy == "equal":          # round robin: each game gets same tokens (stuck games keep burning)
            cand = np.where(level < L)[0]
            if len(cand) == 0: break
            g = cand[np.argmin(gspent[cand])]
        elif policy == "age":          # advance game whose current level has least accumulated tokens
            cand = np.where(level < L)[0]
            if len(cand) == 0: break
            # weight by level value k (later levels worth more) : priority = age / (k+1)^beta -> smaller first
            g = cand[np.argmin(age[cand])]
        elif policy == "age_value":
            cand = np.where(level < L)[0]
            if len(cand) == 0: break
            g = cand[np.argmin(age[cand] / (level[cand] + 1.0))]
        elif policy == "gittins":      # estimate hazard from KM: choose max h(age)*value
            cand = np.where(level < L)[0]
            if len(cand) == 0: break
            haz = np.interp(age[cand], [0, 2e4, 5e4, 1e5, 2e5], [0.235, 0.232, 0.145, 0.0625, 0.03])
            g = cand[np.argmax(haz * (level[cand] + 1.0))]
        step = min(chunk, B - spent)
        spent += step; gspent[g] += step
        age[g] += step
        while level[g] < L and age[g] >= req[g][level[g]]:
            age[g] -= req[g][level[g]]; level[g] += 1
    # score (assume efficient play: each completed level scores 100)
    score = np.zeros(G)
    for g in range(G):
        k = np.arange(1, level[g] + 1); score[g] = 100 * k.sum() / W
    return score.mean(), level.mean()
for corr in (0.0, 0.5, 1.0):
    print(f"--- game-difficulty correlation sigma={corr}")
    for pol in ("equal", "age", "age_value", "gittins"):
        r = [run(pol, game_corr=corr, seed=s) for s in range(6)]
        print(f"  {pol:10s} mean score {np.mean([x[0] for x in r]):6.2f}  mean levels {np.mean([x[1] for x in r]):5.2f}")

import numpy as np, pandas as pd, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
rng = np.random.default_rng(0)
df = pd.read_csv(r"E:/Kaggle/_lb/20261006/x/arc-prize-2026-arc-agi-3-publicleaderboard-2026-10-05T18_11_30.csv")
df = df[df.Rank > 0].copy()
df["Score"] = pd.to_numeric(df.Score, errors="coerce")
S = df.Score.values; K = df.SubmissionCount.values.astype(int)
N = len(df); SD = 3.9
print("teams", N, "median subs", np.median(K), "mean subs", K.mean())
thr = [10, 15, 20, 24, 26, 28, 30, 32, 34, 36, 38, 45]
obs = np.array([(S >= t).sum() for t in thr])
print("observed counts >=t:", dict(zip(thr, obs)))

# mixture model for true mean mu: fraction f0 at ~0-ish (non-participants), plus lognormal-ish body.
def simulate(params, nrep=3, private=False, rho=0.25, keepbest=2):
    p_active, m1, s1, m2, s2, w2 = params
    out = []
    for _ in range(nrep):
        active = rng.random(N) < p_active
        mu = np.where(rng.random(N) < w2, rng.normal(m2, s2, N), rng.normal(m1, s1, N))
        mu = np.clip(mu, 0, 60) * active
        # public: max over K draws ; private: best of top-2 by public among draws with corr rho between public/private noise
        pub_max = np.empty(N); priv = np.empty(N)
        for i in range(N):
            k = K[i]
            z_pub = rng.normal(0, 1, k)
            z_priv = rho * z_pub + np.sqrt(1 - rho**2) * rng.normal(0, 1, k)
            pubs = mu[i] + SD * z_pub * (mu[i] > 0)
            prvs = mu[i] + SD * z_priv * (mu[i] > 0)
            idx = np.argsort(-pubs)[:keepbest]
            pub_max[i] = pubs.max(); priv[i] = prvs[idx].max()
        out.append((np.sort(pub_max)[::-1], np.sort(priv)[::-1]))
    return out

def fitscore(params):
    outs = simulate(params, nrep=2)
    cnt = np.mean([[ (o[0] >= t).sum() for t in thr] for o in outs], axis=0)
    return np.sum((np.log1p(cnt) - np.log1p(obs)) ** 2)

# crude random search
best = None
for it in range(250):
    p = [rng.uniform(0.6, 1.0), rng.uniform(5, 26), rng.uniform(3, 10), rng.uniform(24, 34), rng.uniform(1, 5), rng.uniform(0.05, 0.6)]
    sc = fitscore(p)
    if best is None or sc < best[0]: best = (sc, p)
print("best fit score", best[0], "params", np.round(best[1], 2))
p = best[1]
# refine
for it in range(120):
    q = [min(max(a + rng.normal(0, s), lo), hi) for a, s, lo, hi in zip(p, [0.04, 1.0, 0.6, 0.8, 0.3, 0.04], [0.5, 3, 1, 20, 0.5, 0.01], [1.0, 30, 12, 40, 6, 0.8])]
    sc = fitscore(q)
    if sc < best[0]: best = (sc, q); p = q
print("refined", best[0], np.round(best[1], 2))
outs = simulate(best[1], nrep=30)
cnt = np.mean([[(o[0] >= t).sum() for t in thr] for o in outs], axis=0)
print("simulated public counts:", dict(zip(thr, np.round(cnt, 1))))
r17_pub = [o[0][16] for o in outs]; r17_priv = [o[1][16] for o in outs]
r20_priv = [o[1][19] for o in outs]; r10_priv = [o[1][9] for o in outs]
print("rank17 public line: mean %.2f sd %.2f" % (np.mean(r17_pub), np.std(r17_pub)))
print("rank17 PRIVATE gold line: mean %.2f sd %.2f  (rank10 %.2f, rank20 %.2f)" % (np.mean(r17_priv), np.std(r17_priv), np.mean(r10_priv), np.mean(r20_priv)))
np.save("sim_params.npy", np.array(best[1]))

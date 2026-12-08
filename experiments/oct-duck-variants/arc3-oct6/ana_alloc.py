import json, glob, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
fn = glob.glob(r"E:/Kaggle/arc3-oct6/out/base/**/benchmark.json", recursive=True)[0]
d = json.load(open(fn, encoding="utf-8"))
# token-age of every token spent within a level: bucket totals
edges = [0, 10000, 20000, 40000, 60000, 100000, 150000, 10**9]
tok_in = np.zeros(len(edges) - 1); comp_in = np.zeros(len(edges) - 1)
total = 0
level_rows = []
for g in d["game_runs"]:
    H = g["history"]; apl = g["actions_per_level"]; L = g["number_of_levels"]; done = g["levels_completed"]
    start = 0
    for k in range(1, L + 1):
        n = apl[k-1] if k <= done else len(H) - start
        if n <= 0: break
        seg = H[start:start+n]
        age = 0
        for x in seg:
            t = x.get("generated_tokens", 0)
            # distribute t tokens across age buckets (attribute whole action to the bucket containing mid-age)
            mid = age + t / 2
            b = np.searchsorted(edges, mid, side="right") - 1
            tok_in[b] += t; total += t; age += t
        level_rows.append((g["game_id"][:4], k, age, k <= done))
        start += n
        if k > done: break
print("total tokens", total)
for i in range(len(edges) - 1):
    print(f"  level-age {edges[i]//1000:>4}k-{(edges[i+1]//1000 if edges[i+1]<10**9 else 'inf'):>4}k : {100*tok_in[i]/total:5.1f}% of all tokens")
print(f"tokens at level-age >=60k: {100*tok_in[4:].sum()/total:.1f}% ; >=100k: {100*tok_in[5:].sum()/total:.1f}%")
# value of reallocation under simple model: completions per 10k tokens by age bucket (levels>=2)
h = {0:0.235,1:0.232,2:0.145,3:0.0625}
print()
# per-level token spend vs outcome
rows = sorted(level_rows, key=lambda r: -r[2])[:20]
print("top-20 most expensive level-attempts (tokens):")
for r in rows: print(f"   {r[0]} L{r[1]}: {r[2]:7d} tokens  completed={r[3]}")
unc = [r for r in level_rows if not r[3]]
print("\nfinal in-progress (never-completed) levels:", len(unc), " tokens in them:", sum(r[2] for r in unc), f"= {100*sum(r[2] for r in unc)/total:.1f}% of all tokens")

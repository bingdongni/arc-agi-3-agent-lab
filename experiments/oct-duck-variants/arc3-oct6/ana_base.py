import json, glob, sys, datetime as dt
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
fn = glob.glob(r"E:/Kaggle/arc3-oct6/out/base/**/benchmark.json", recursive=True)[0]
d = json.load(open(fn, encoding="utf-8"))
t0 = dt.datetime.fromisoformat(d["start_time"]); t1 = dt.datetime.fromisoformat(d["end_time"])
dur = (t1 - t0).total_seconds()
print(f"run duration {dur:.0f}s  games {len(d['game_runs'])}")
rows = []
tot_tok = 0
for g in d["game_runs"]:
    h = g["history"]
    toks = sum(x.get("generated_tokens", 0) for x in h)
    tot_tok += toks
    n = g["number_of_levels"]
    rows.append((g["game_id"][:4], n, g["levels_completed"], g["state"], g["final_score"], len(h), toks, g["final_wallclock_seconds"]))
rows.sort(key=lambda r: -r[4])
print(f"{'game':5}{'L':>3}{'done':>5} {'state':8}{'score':>7}{'acts':>6}{'gen_tok':>9}{'wall_s':>8}")
for r in rows: print(f"{r[0]:5}{r[1]:>3}{r[2]:>5} {r[3]:8}{r[4]:>7.2f}{r[5]:>6}{r[6]:>9}{r[7]:>8.0f}")
sc = [r[4] for r in rows]
print(f"mean score {sum(sc)/len(sc):.3f}  total gen tokens {tot_tok}  avg gen tok/s over run {tot_tok/dur:.0f}  tokens/game {tot_tok/len(rows):.0f}")
print("levels done total", sum(r[2] for r in rows), "of", sum(r[1] for r in rows))

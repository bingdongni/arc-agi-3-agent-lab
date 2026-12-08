import json, sys, types
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def run(name, true_submission):
    nb = json.load(open(rf"E:/Kaggle/arc3-oct6/variants/{name}/{name}.ipynb", encoding="utf-8"))
    src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "demo_excluded_games" in "".join(c["source"]) and "bm.solver" in "".join(c["source"]))
    ns = types.SimpleNamespace
    g = dict(bm=ns(solver=ns(), n_passes=None, game_weights=None), TRUE_SUBMISSION=true_submission, USE_PRIORITY_SCHEDULING=True,
             target=ns(max_runtime_s=32400.0))
    exec(compile(src, f"<{name}:cell16>", "exec"), g)
    s = g["bm"].solver
    return dict(concurrency=s.concurrency, max_runtime_s_per_game=s.max_runtime_s_per_game, n_passes=g["bm"].n_passes,
                save_request_logs=s.save_request_logs, excluded=len(g["demo_excluded_games"]))

base = "arc3-ctl"
for name in ("arc3-ctl", "arc3-k3", "arc3-k5", "arc3-em", "arc3-k3em"):
    a = run(name, False); b = run(name, True)
    print(f"{name:10s} demo: {a}")
    print(f"{'':10s} COMP: {b}")
    assert b == dict(concurrency=120, max_runtime_s_per_game=532 * 60, n_passes=1, save_request_logs=False, excluded=0), "competition config changed!"
    assert a["concurrency"] == 10 and a["excluded"] == 15 and a["n_passes"] == 1
print("OK: competition config identical to Franzen's (120 sessions, 532 min per game, 1 pass, no request logs) in every variant")

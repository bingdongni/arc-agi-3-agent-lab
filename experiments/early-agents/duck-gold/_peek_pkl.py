import pickle
from pathlib import Path

stage = Path(r"E:\Kaggle\duck-gold\gold-baseline-dataset\stage")
for name in ["deploy_target.pkl", "benchmark_initial.pkl"]:
    p = stage / name
    if not p.exists():
        print(f"{name}: MISSING")
        continue
    with open(p, "rb") as f:
        obj = pickle.load(f)
    print(f"=== {name} ({type(obj).__name__}) ===")
    if name.startswith("deploy"):
        print("  max_runtime_s:", getattr(obj, "max_runtime_s", None))
        print("  actual_run_as_submission:", getattr(obj, "actual_run_as_submission", None))
        print("  is_competition_rerun:", getattr(obj, "is_competition_rerun", None))
    else:
        print("  job_dir:", getattr(obj, "job_dir", None))
        print("  label:", getattr(obj, "label", None))
        games = getattr(obj, "games", None)
        print("  n_games:", len(games) if games is not None else None)
        if games:
            g0 = games[0]
            print("  game0 type:", type(g0).__name__)
            print("  game0 repr:", repr(g0)[:200])
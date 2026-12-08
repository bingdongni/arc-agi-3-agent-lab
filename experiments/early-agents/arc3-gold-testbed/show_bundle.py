"""Print the scheduling-relevant fields of the bundled deploy_target.pkl / benchmark_initial.pkl."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/e/Kaggle/arc3-gold")
target = pickle.load(open(root / "deploy_target.pkl", "rb"))
print("deploy_target:", type(target).__name__)
for k in sorted(vars(target)):
    v = getattr(target, k)
    if isinstance(v, (int, float, str, bool, type(None))):
        print(f"  {k} = {v!r}"[:200])
bm = pickle.load(open(root / "benchmark_initial.pkl", "rb"))
print("benchmark:", type(bm).__name__, "label=", getattr(bm, "label", None), "n_passes=", getattr(bm, "n_passes", None), "games=", len(getattr(bm, "games", [])))
s = bm.solver
print("solver:", type(s).__name__)
for k in sorted(vars(s)):
    v = getattr(s, k)
    if isinstance(v, (int, float, str, bool, type(None))):
        print(f"  {k} = {v!r}"[:200])
gc = getattr(s, "governor_config", None)
if gc is not None:
    print("governor_config:", gc)

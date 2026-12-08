"""Debug CGIT flow in the rehearsal harness: is the tracker created, fed, and read?"""
import sys, os, types, threading, tempfile
from pathlib import Path

os.environ["ARC_GOLD_CGIT_ENABLE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bundle" / "src" / "tufa-arc-agi-framework" / "src"))
sys.path.insert(0, str(ROOT / "bundle" / "src" / "ARC3-Inference"))

from inference.framework import solver as S
from inference.framework.cgit import CrossGameInsightTracker

# 1. does _setup create the tracker?
solver = S.HarnessSolver()
solver._setup()
print("tracker created:", solver._cgit_tracker is not None)
assert solver._cgit_tracker is not None

# 2. feed a transition and finalize, then read priors
grid0 = tuple(tuple(0 for _ in range(64)) for _ in range(64))
grid1 = tuple(tuple(1 if (r == 30 and c == 30) else 0 for c in range(64)) for r in range(64))
t = solver._cgit_tracker
t.record_game_transition("g1", "ACTION1", None, grid0, grid1, False, False, False)
t.finalize_game("g1", False, 0)
priors = t.get_priors_for_new_game(1)
print("priors:", priors)
# Legacy CGIT is a diagnostic-only path.  Its model-facing formatter maps the
# engine token to the current game's display name; production variants keep
# ARC_GOLD_CGIT_ENABLE=0 and use typed, re-certified Scientist transfer.
assert priors and "UP" in priors and "ACTION1" not in priors
print("CGIT flow OK")

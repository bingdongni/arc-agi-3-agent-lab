"""Verify CGIT records per real env action through step_env (real ls20)."""
import sys, os, types, threading, tempfile
from pathlib import Path

os.environ["ARC_GOLD_CGIT_ENABLE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bundle" / "src" / "tufa-arc-agi-framework" / "src"))
sys.path.insert(0, str(ROOT / "bundle" / "src" / "ARC3-Inference"))

import arc_agi
import taaf.game_api
from inference.framework import solver as S

ENV_FILES = str(ROOT.parent / "arc-prize-2026-arc-agi-3" / "environment_files")
spec = taaf.game_api.ArcadeSpec(operation_mode=arc_agi.OperationMode.OFFLINE, environments_dir=ENV_FILES)
game = taaf.game_api.GameAPI(env_name="ls20-9607627b", arcade_spec=spec)
runner = taaf.game_api.RunSession()
game.start_game(runner)

solver = S.HarnessSolver(max_runtime_s_per_game=None)
solver._setup()
print("tracker:", solver._cgit_tracker is not None)

tmp = Path(tempfile.mkdtemp())
session = S._HarnessGameSession(
    solver=solver, game=game,
    analyzer=types.SimpleNamespace(generated_tokens=0),
    game_index=0, pass_index=0,
    state_path=tmp / "state.json", transcript_path=tmp / "t.txt",
    analysis_html_relpath="x", stop_event=threading.Event(),
    viewer_data_path=tmp / "v.json",
)

for _ in range(3):
    r = session.step_env({"actions": [{"action": "ACTION1"}, {"action": "ACTION1"}]})
print("executed:", r.get("executed_count"))

tracker = solver._cgit_tracker
print("game_transitions recorded:", {k: len(v) for k, v in tracker._game_transitions.items()})
tracker.finalize_game("ls20-9607627b", False, 0)
stats = tracker.get_stats_summary()
print("stats:", stats)
total_uses = sum(sum(c.values()) for c in tracker._action_effects.values())
print("total recorded transitions:", total_uses)
assert total_uses == 6, f"expected 6 transitions, got {total_uses}"

priors = tracker.get_priors_for_new_game(1)
print("priors:", priors)
print("CGIT real-game record test PASSED")

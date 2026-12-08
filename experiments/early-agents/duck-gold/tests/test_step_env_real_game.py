"""Definitive end-to-end ECP test with a REAL ls20 game via TAAF GameAPI."""
import sys, types, threading, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bundle" / "src" / "tufa-arc-agi-framework" / "src"))
sys.path.insert(0, str(ROOT / "bundle" / "src" / "ARC3-Inference"))

import arc_agi
import arcengine
import taaf.game_api
from inference.framework import solver as S

ENV_FILES = str(ROOT.parent / "arc-prize-2026-arc-agi-3" / "environment_files")

spec = taaf.game_api.ArcadeSpec(
    operation_mode=arc_agi.OperationMode.OFFLINE,
    environments_dir=ENV_FILES,
)
game = taaf.game_api.GameAPI(env_name="ls20-9607627b", arcade_spec=spec)
session_runner = taaf.game_api.RunSession()
game.start_game(session_runner)

print("available actions:", [a.name for a in arcengine.GameAction])
print("current available:", game.current_state.available_actions)

solver = S.HarnessSolver(max_runtime_s_per_game=None)
tmp = Path(tempfile.mkdtemp())
session = S._HarnessGameSession(
    solver=solver, game=game,
    analyzer=types.SimpleNamespace(generated_tokens=0),
    game_index=0, pass_index=0,
    state_path=tmp / "state.json", transcript_path=tmp / "t.txt",
    analysis_html_relpath="x", stop_event=threading.Event(),
    viewer_data_path=tmp / "v.json",
)

# inspect first frame
from inference.framework.solver import _grid_from_state
grid = _grid_from_state(game.current_state)
chars = "WwgGcBMPRbSYOrNp"
print("frame[0][0]:", grid[0][0], "=", chars[grid[0][0]])
name = "ACTION1"
print("using action:", name)

# batch with a deliberately wrong expectation on the first action
wrong_char = "M" if chars[grid[0][0]] != "M" else "Y"
result = session.step_env({"actions": [
    {"action": name, "expect": [[0, 0, wrong_char]]},
    {"action": name},
    {"action": name},
]})
print("executed_count:", result.get("executed_count"))
print("expectation_failed:", result.get("expectation_failed"))
print("stop_reason:", result.get("stop_reason"))
print("expectation_detail:", result.get("expectation_detail"))
assert result.get("executed_count") == 1, "batch should stop after first action"
assert result.get("expectation_failed") is True
print("REAL-GAME ECP TEST PASSED")

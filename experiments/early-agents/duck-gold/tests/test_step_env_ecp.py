"""Direct integration test of _HarnessGameSession.step_env with ECP expectations."""
import sys, types
from pathlib import Path

sys.path.insert(0, "/mnt/e/Kaggle/duck-gold/bundle/src/tufa-arc-agi-framework/src")
sys.path.insert(0, "/mnt/e/Kaggle/duck-gold/bundle/src/ARC3-Inference")

import arcengine
from inference.framework import solver as S


class FakeRaw:
    def __init__(self, state, levels_completed=0):
        self.state = state
        self.levels_completed = levels_completed


class FakeState:
    def __init__(self, grid, available, raw_state=arcengine.GameState.NOT_FINISHED, levels_completed=0):
        self._grid = grid
        self.available_actions = available
        self.levels_completed = levels_completed
        self.just_won_level = False
        self.won = False
        self.raw = FakeRaw(raw_state, levels_completed)
        self.frame = types.SimpleNamespace(data=grid)


class FakeRun:
    def __init__(self):
        self.state = "playing"
        self.solver_note = None
        self.history = []
        self.levels_completed = 0


class FakeGame:
    def __init__(self):
        self._grid = [[0, 0], [0, 0]]
        self._state = FakeState(self._grid, [a.value for a in arcengine.GameAction][:7])
        self.game_run = FakeRun()
        self.number_of_levels = 3

    @property
    def current_state(self):
        return self._state

    def execute_action(self, action, generated_tokens=0, uncached_input_tokens=0):
        # ACTION1 flips (0,0) 0<->1 ; others no-op
        if action.id == arcengine.GameAction.ACTION1:
            self._grid[0][0] = 1 - self._grid[0][0]
        self.game_run.history.append(action)
        self._state = FakeState(self._grid, [a.value for a in arcengine.GameAction][:7])
        return self._state

    def finish_game(self):
        pass


def make_session(game):
    solver = S.HarnessSolver(max_runtime_s_per_game=None)
    import threading
    from pathlib import Path
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    return S._HarnessGameSession(
        solver=solver,
        game=game,
        analyzer=types.SimpleNamespace(generated_tokens=0),
        game_index=0,
        pass_index=0,
        state_path=tmp / "state.json",
        transcript_path=tmp / "t.txt",
        analysis_html_relpath="x",
        stop_event=threading.Event(),
        viewer_data_path=tmp / "v.json",
    )


def test_ecp_stops_batch_on_failed_expectation():
    game = FakeGame()
    session = make_session(game)
    # batch of 3 ACTION1 with wrong expectation on the first: after ACTION1, (0,0) becomes 1 ('w')
    result = session.step_env({"actions": [
        {"action": "ACTION1", "expect": [[0, 0, "W"]]},  # wrong: will be 'w' (1)
        {"action": "ACTION1"},
        {"action": "ACTION1"},
    ]})
    assert result["executed_count"] == 1, result
    assert result.get("expectation_failed") is True, result
    assert result.get("stop_reason") == "expectation_failed", result
    detail = result.get("expectation_detail")
    assert detail == {"row": 0, "col": 0, "expected": "W", "actual": "w"}, detail
    print("PASS test_ecp_stops_batch_on_failed_expectation")


def test_ecp_passes_correct_expectation():
    game = FakeGame()
    session = make_session(game)
    result = session.step_env({"actions": [
        {"action": "ACTION1", "expect": [[0, 0, "w"]]},  # correct: becomes 1='w'
        {"action": "ACTION1", "expect": [[0, 0, "W"]]},  # correct: flips back to 0='W'
    ]})
    assert result["executed_count"] == 2, result
    assert "expectation_failed" not in result, result
    print("PASS test_ecp_passes_correct_expectation")


def test_no_expect_unchanged_behavior():
    game = FakeGame()
    session = make_session(game)
    result = session.step_env({"actions": [{"action": "ACTION1"}, {"action": "ACTION1"}, {"action": "ACTION1"}]})
    assert result["executed_count"] == 3, result
    assert "expectation_failed" not in result, result
    print("PASS test_no_expect_unchanged_behavior")


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)

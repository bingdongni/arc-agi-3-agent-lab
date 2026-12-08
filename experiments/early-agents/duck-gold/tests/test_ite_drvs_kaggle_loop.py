"""ITE-DRVS Kaggle adapter. No game_id policy, no J5 real-engine rerun."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
if str(STAGE) not in sys.path:
    sys.path.insert(0, str(STAGE))

from inference.agent.ite_drvs.actions import Action
from inference.agent.ite_drvs.host import ITEDRVSHost, Phase
from inference.agent.ite_drvs.kaggle_loop import (
    ITEDRVSAnalyzer,
    action_to_step_args,
    drive_host,
    ite_drvs_enabled,
    play_started_game,
)
from inference.agent.ite_drvs.llm_proposer import served_model_name
from inference.agent.ite_drvs.proposer import core_knowledge_proposer
from inference.agent.ite_drvs.state import initial_state
from inference.agent.ite_drvs.synthetic import generic_navigation_hypothesis, make_env
from inference.agent.runtime_state import Frame, write_runtime_state
from inference.framework.kaggle import (
    DuckKaggleVllmConfig,
    duck_kaggle_dataset_sources,
    gemma_kaggle_vllm_config,
    gemma_serving_enabled,
)


def test_action_to_step_args_never_invents_policy():
    assert action_to_step_args(Action("LEFT")) == {"action": "LEFT"}
    mouse = action_to_step_args(Action("MOUSE", row=3, col=5))
    assert mouse == {"action": "MOUSE", "row": 3, "col": 5}
    assert "game" not in mouse and "bp35" not in str(mouse)


def test_drive_host_on_synthetic_navigate_reaches_execute_or_done():
    env = make_env("navigate")
    host = ITEDRVSHost(proposer=core_knowledge_proposer)
    state = env.reset()
    host.observe_initial(state)
    host.seed([generic_navigation_hypothesis()])
    after = drive_host(
        host,
        state,
        ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"),
        env.step,
        max_actions=24,
    )
    assert host.trace.billed_actions >= 1
    assert host.phase in {Phase.IDENTIFY, Phase.PARTIAL, Phase.EXECUTE}
    assert after.grid is not None


def test_analyzer_host_picks_action_llm_only_proposes(tmp_path, monkeypatch):
    monkeypatch.delenv("ITE_LLM_BASE_URL", raising=False)
    env = make_env("navigate")
    state = env.reset()
    path = tmp_path / "tool_runtime_state.json"
    write_runtime_state(
        path,
        current_frame=Frame(grid=state.grid, step=0, level=1),
        history=[],
    )
    analyzer = ITEDRVSAnalyzer()
    calls = []

    def step_env(arguments):
        calls.append(arguments)
        action = Action(arguments["action"], arguments.get("row"), arguments.get("col"))
        nxt = env.step(action)
        write_runtime_state(
            path,
            current_frame=Frame(grid=nxt.grid, step=1, level=1),
            history=[],
        )
        return {
            "executed": True,
            "level": 1,
            "level_completed": False,
            "game_over": False,
            "grid": nxt.grid,
        }

    result = analyzer.analyze(
        path,
        0,
        valid_actions=["UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"],
        step_env=step_env,
    )
    assert result is not None
    assert result.step_executed is True
    assert calls
    assert "action" in calls[0]
    assert "choose" not in json.dumps(calls[0]).lower()


def test_analyzer_refuses_to_run_without_step_env(tmp_path):
    path = tmp_path / "tool_runtime_state.json"
    write_runtime_state(
        path,
        current_frame=Frame(grid=((1, 2), (3, 4)), step=0, level=1),
        history=[],
    )
    analyzer = ITEDRVSAnalyzer()
    result = analyzer.analyze(path, 0, valid_actions=["UP"], step_env=None)
    assert result is not None
    assert result.step_executed is False


def test_kaggle_gemma_config_drops_qwen_dataset(monkeypatch):
    monkeypatch.setenv("ARC_GOLD_ITE_DRVS", "1")
    monkeypatch.setenv("ARC_GOLD_MODEL_PROFILE", "gemma")
    assert gemma_serving_enabled()
    cfg = gemma_kaggle_vllm_config()
    sources = duck_kaggle_dataset_sources(cfg)
    assert sources == ["ruichardliu/vllm-0230-offline"]
    assert "qwen" not in " ".join(sources).lower()
    assert cfg.served_model_name == "google/gemma-4-31b-it"


def test_kaggle_qwen_dataset_kept_when_ite_off(monkeypatch):
    monkeypatch.delenv("ARC_GOLD_ITE_DRVS", raising=False)
    monkeypatch.delenv("ARC_GOLD_MODEL_PROFILE", raising=False)
    assert not gemma_serving_enabled()
    sources = duck_kaggle_dataset_sources(DuckKaggleVllmConfig())
    assert any("qwen" in item.lower() or "vrfai" in item.lower() for item in sources)


def test_served_model_defaults_to_gemma(monkeypatch):
    monkeypatch.delenv("ITE_LLM_MODEL", raising=False)
    monkeypatch.delenv("ARC_GOLD_SERVED_MODEL_NAME", raising=False)
    assert served_model_name() == "google/gemma-4-31b-it"
    monkeypatch.setenv("ITE_LLM_MODEL", "Qwen/Qwen3.8-27B-FP8")
    assert served_model_name() == "Qwen/Qwen3.8-27B-FP8"


def test_ite_flag_and_play_started_fake_game(monkeypatch):
    monkeypatch.setenv("ARC_GOLD_ITE_DRVS", "1")
    assert ite_drvs_enabled()

    env = make_env("navigate")
    start = env.reset()

    class _Raw:
        state = SimpleNamespace(name="PLAYING")

    class _Frame:
        def __init__(self, grid):
            self.data = grid

    class _State:
        def __init__(self, grid):
            self.frame = _Frame(grid)
            self.available_actions = [1, 2, 3, 4, 5, 6]
            self.levels_completed = 0
            self.raw = SimpleNamespace(state=_Raw.state)

    class _Game:
        def __init__(self):
            self.current_state = _State(start.grid)
            self._env = env

        def execute_action(self, engine, generated_tokens=0, uncached_input_tokens=0):
            name = getattr(engine.id, "name", str(engine.id))
            aliases = {
                "ACTION1": "UP",
                "ACTION2": "DOWN",
                "ACTION3": "LEFT",
                "ACTION4": "RIGHT",
                "ACTION5": "SPACE",
                "ACTION6": "MOUSE",
                "RESET": "RESET",
            }
            family = aliases.get(name, name)
            row = engine.data.get("y") if isinstance(engine.data, dict) else None
            col = engine.data.get("x") if isinstance(engine.data, dict) else None
            after = self._env.step(Action(family, row, col))
            self.current_state = _State(after.grid)
            if after.last_event and after.last_event.level_up:
                self.current_state.levels_completed = 1
            return self.current_state

    # bind_started / observe_after import arcengine. Skip if the wheel is absent.
    arcengine = pytest.importorskip("arcengine")
    _Raw.state = arcengine.GameState.NOT_FINISHED if hasattr(arcengine.GameState, "NOT_FINISHED") else list(arcengine.GameState)[0]
    playing = None
    for item in arcengine.GameState:
        if item.name not in {"WIN", "GAME_OVER"}:
            playing = item
            break
    assert playing is not None
    game = _Game()
    game.current_state.raw.state = playing
    host = ITEDRVSHost(proposer=core_knowledge_proposer)
    host.seed([generic_navigation_hypothesis()])
    result = play_started_game(game, host=host, max_actions=8)
    assert result.billed_actions >= 1
    assert result.stopped in {"run_complete", "host_idle", "stopped", "game_over"}

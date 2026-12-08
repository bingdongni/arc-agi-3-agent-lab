from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import arcengine
import numpy as np
import requests

from inference.agent.python_tool_sandbox import run_sandboxed_python
from inference.agent.tool_agent import ToolAgent
from inference.framework.solver import (
    _HarnessGameSession,
    _expectation_mismatches,
    _normalize_expectations,
)
from taaf.game import GameState


def make_raw(
    grids: list[list[list[int]]],
    *,
    state: arcengine.GameState = arcengine.GameState.NOT_FINISHED,
    levels_completed: int = 0,
) -> arcengine.FrameDataRaw:
    raw = arcengine.FrameDataRaw(
        state=state,
        levels_completed=levels_completed,
        win_levels=2,
        available_actions=[0, 1, 6],
    )
    raw.frame = [np.asarray(grid, dtype=np.int8) for grid in grids]
    return raw


class FakeGame:
    def __init__(self) -> None:
        self.number_of_levels = 2
        self.current_state = GameState(make_raw([[[0, 0], [0, 0]]]))
        self.game_run = SimpleNamespace(
            state="playing",
            history=[],
            game_id="fixture",
            levels_completed=0,
            number_of_levels=2,
            actions_per_level=[],
            final_score=None,
            solver_note=None,
        )

    def execute_action(self, action, *, generated_tokens, uncached_input_tokens):
        before = self.current_state.frame.data.tolist()
        if action.id == arcengine.GameAction.RESET:
            response = [[[0, 0], [0, 0]]]
            state = arcengine.GameState.NOT_FINISHED
        else:
            after = [row[:] for row in before]
            after[0][0] = (after[0][0] + 1) % 16
            transient = [row[:] for row in before]
            transient[0][0] = 15
            response = [transient, after]
            state = arcengine.GameState.NOT_FINISHED
        raw = make_raw(response, state=state)
        self.current_state = GameState(raw, previous_action=action)
        self.game_run.history.append(action)
        return self.current_state

    def finish_game(self) -> None:
        self.game_run.state = "gave_up"
        self.game_run.final_score = 0.0


class EvidenceIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.temp.name)
        self.sessions: list[_HarnessGameSession] = []
        self.env = mock.patch.dict(
            os.environ,
            {
                "ARC3_EVIDENCE_MEMORY": "on",
                "MULTIMODAL_CONTEXT": "current_grid",
                "ARC3_SANDBOX_TEMP_DIR": str(self.root),
            },
            clear=True,
        )
        self.env.start()

    def tearDown(self) -> None:
        for session in self.sessions:
            memory = getattr(session, "evidence_memory", None)
            if memory is not None:
                memory.close()
        self.env.stop()
        self.temp.cleanup()

    def session(self, name: str = "session", session_cls=_HarnessGameSession):
        solver = SimpleNamespace(
            max_generated_tokens_per_game=None,
            max_actions_per_game=100,
            max_runtime_s_per_game=100.0,
            soft_time_remaining_seconds=lambda: None,
            job_dir=None,
            _claim_warmup_slot=lambda: False,
        )
        game = FakeGame()
        session = session_cls(
            solver=solver,
            game=game,
            analyzer=SimpleNamespace(generated_tokens=0),
            game_index=0,
            pass_index=0,
            state_path=self.root / f"{name}.json",
            transcript_path=self.root / f"{name}.txt",
            analysis_html_relpath="",
            stop_event=threading.Event(),
            viewer_data_path=self.root / f"{name}-viewer.json",
        )
        self.sessions.append(session)
        return session

    @staticmethod
    def dispatch_payload(result) -> dict:
        return json.loads(result.content)

    def test_capture_preserves_raw_animation_and_automatic_reset(self) -> None:
        session = self.session()
        session._initialize_evidence()
        session.seed_initial_history()
        action = arcengine.ActionInput(id=arcengine.GameAction.ACTION1, data={})
        payload = session._execute_action(
            action,
            batch_index=1,
            batch_size=1,
            generated_tokens=0,
            flush_viewer_payload=False,
        )
        self.assertEqual(payload["evidence_transition_id"], 2)
        self.assertEqual(
            session.history_entries[-1].result["evidence_transition_id"],
            2,
        )
        self.assertEqual(
            session.history_entries[0].result["evidence_transition_id"],
            1,
        )
        session._execute_auto_reset()
        memory = session.evidence_memory
        assert memory is not None
        self.assertEqual(memory.latest_id(), 3)
        response = [
            memory.get_frame(2, channel="response", ordinal=index, visible_through=3)
            for index in range(2)
        ]
        self.assertEqual(response[0][0][0], 15)
        self.assertEqual(response[1][0][0], 1)
        reset = memory.inspect_transition(3, visible_through=3)
        self.assertTrue(reset["automatic"])
        self.assertEqual(reset["attempt_after"], 1)
        memory.verify_integrity()
        memory.close()

    def test_default_mode_does_not_create_or_read_evidence(self) -> None:
        self.env.stop()
        with mock.patch.dict(os.environ, {}, clear=True):
            session = self.session("default")
            session._initialize_evidence()
            self.assertIsNone(session.evidence_memory)
            payload = session._execute_action(
                arcengine.ActionInput(id=arcengine.GameAction.ACTION1, data={}),
                batch_index=1,
                batch_size=1,
                generated_tokens=0,
                flush_viewer_payload=False,
            )
            self.assertNotIn("evidence_transition_id", payload)
            self.assertFalse((self.root / "default.evidence.sqlite").exists())
        self.env.start()

    def test_default_solver_payload_matches_original_baseline(self) -> None:
        baseline_path = (
            Path(__file__).parents[2]
            / "frozen"
            / "upstream_solver.py"
        )
        candidate_path = Path(__file__).parents[1] / "inference" / "framework" / "solver.py"
        self.assertTrue(baseline_path.is_file())
        self.assertTrue(candidate_path.is_file())
        self.assertNotEqual(baseline_path.resolve(), candidate_path.resolve())
        self.assertNotEqual(baseline_path.read_bytes(), candidate_path.read_bytes())
        self.assertEqual(
            hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            "3c83c4706082c50677cc29c787bb0408dcc27361088a300ba347ba932c547823",
        )
        module_name = f"_baseline_solver_{id(self)}"
        spec = importlib.util.spec_from_file_location(module_name, baseline_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        self.env.stop()
        with mock.patch.dict(os.environ, {}, clear=True):
            original = self.session("original", module._HarnessGameSession)
            modified = self.session("modified")
            action = arcengine.ActionInput(id=arcengine.GameAction.ACTION1, data={})
            original_payload = original._execute_action(
                action,
                batch_index=1,
                batch_size=1,
                generated_tokens=0,
                flush_viewer_payload=False,
            )
            modified_payload = modified._execute_action(
                action,
                batch_index=1,
                batch_size=1,
                generated_tokens=0,
                flush_viewer_payload=False,
            )
            for payload in (original_payload, modified_payload):
                payload.pop("run_elapsed_seconds", None)
                payload.pop("time_remaining_seconds", None)
            self.assertEqual(modified_payload, original_payload)
            self.assertEqual(modified.history_entries, original.history_entries)
        self.env.start()

    def test_mouse_coordinates_and_successful_batch_predictions(self) -> None:
        session = self.session("mouse")
        session._initialize_evidence()
        session.seed_initial_history()
        mouse = arcengine.ActionInput(
            id=arcengine.GameAction.ACTION6,
            data={"x": 1, "y": 0},
        )
        session._execute_action(
            mouse,
            batch_index=1,
            batch_size=1,
            generated_tokens=0,
            flush_viewer_payload=False,
        )
        memory = session.evidence_memory
        assert memory is not None
        record = memory.inspect_transition(2, visible_through=2)
        self.assertEqual(record["action_data"], {"row": 0, "col": 1})
        result = session.step_env(
            {
                "actions": [{"action": "UP"}, {"action": "UP"}],
                "expect": [
                    {"pixels": [[0, 0, 2]]},
                    {"pixels": [[0, 0, 3]], "state": "NOT_FINISHED"},
                ],
            }
        )
        self.assertTrue(result["executed"])
        self.assertEqual(result["executed_count"], 2)
        self.assertNotIn("prediction_mismatch", result)
        memory.verify_integrity()

    def test_automatic_action_effects_are_delivered_without_a_model_query(self) -> None:
        with mock.patch.dict(os.environ, {'ARC3_ACTION_EVIDENCE': '1'}):
            session = self.session('effect_delivery')
            session._initialize_evidence()
            session.seed_initial_history()
            session.write_runtime_state()
            agent = ToolAgent(model='fixture', base_url='http://127.0.0.1:1/v1')
            agent._step_env_callback = session.step_env
            agent._current_valid_actions = ['UP']
            dispatched = agent._run_python_tool(session.state_path, {'code': "action(['UP'])"})
            payload = self.dispatch_payload(dispatched)
            self.assertTrue(dispatched.step_executed)
            self.assertIn('Observed action effects', payload['observed_action_effects'])
            self.assertIn('1 changed cells', payload['observed_action_effects'])
            self.assertEqual(len(session.game.game_run.history), 1)

    def test_effect_channel_failure_preserves_the_executed_action(self) -> None:
        with mock.patch.dict(os.environ, {'ARC3_ACTION_EVIDENCE': '1'}):
            session = self.session('effect_failure')
            session._initialize_evidence()
            session.seed_initial_history()
            session.write_runtime_state()
            agent = ToolAgent(model='fixture', base_url='http://127.0.0.1:1/v1')
            agent._step_env_callback = session.step_env
            agent._current_valid_actions = ['UP']
            with mock.patch.object(agent._action_evidence, 'sync', side_effect=ValueError('fixture failure')):
                dispatched = agent._run_python_tool(session.state_path, {'code': "action(['UP'])"})
            payload = self.dispatch_payload(dispatched)
            self.assertTrue(dispatched.step_executed)
            self.assertIn('fixture failure', payload['observed_action_effects_error'])
            self.assertEqual(len(session.game.game_run.history), 1)

    def test_sandbox_timeout_kills_process_and_closes_resources(self) -> None:
        started = time.perf_counter()
        result = run_sandboxed_python(
            code="while True:\n    pass",
            timeout_seconds=1,
            initial_state={
                "current_frame": {"grid": [[0]], "step": 0, "level": 1},
                "history": [],
                "valid_actions": ["UP"],
                "last_action_call_result": {},
            },
            action_handler=lambda *args, **kwargs: {},
        )
        self.assertIn("timed out", result["error"])
        self.assertLess(time.perf_counter() - started, 5.0)

    def test_predictions_validate_before_action_and_stop_first_mismatch(self) -> None:
        session = self.session()
        session._initialize_evidence()
        session.seed_initial_history()
        invalid = session.step_env(
            {
                "actions": [{"action": "UP"}, {"action": "UP"}],
                "expect": [None, {"unknown": 1}],
            }
        )
        self.assertFalse(invalid["executed"])
        self.assertEqual(len(session.game.game_run.history), 0)
        result = session.step_env(
            {
                "actions": [{"action": "UP"}, {"action": "UP"}],
                "expect": [
                    {"pixels": [[0, 0, 15]]},
                    {"pixels": [[0, 0, 2]]},
                ],
            }
        )
        self.assertTrue(result["executed"])
        self.assertEqual(result["stop_reason"], "prediction_mismatch")
        self.assertEqual(result["executed_count"], 1)
        self.assertEqual(result["skipped_actions"], ["UP", "UP"][1:])
        self.assertEqual(len(session.game.game_run.history), 1)
        self.assertEqual(result["prediction_mismatch"]["evidence_transition_id"], 2)
        self.assertEqual(result["evidence_related"], [])
        memory = session.evidence_memory
        assert memory is not None
        memory.close()

    def test_expectation_helpers_cover_shape_and_terminal_fields(self) -> None:
        expectations, error = _normalize_expectations(
            [{"level": 2, "state": "NOT_FINISHED", "board_changed": True}],
            1,
        )
        self.assertIsNone(error)
        payload = {"level": 1, "state": "NOT_FINISHED", "board_changed": False}
        mismatches = _expectation_mismatches(expectations[0], payload, ((0,),))
        self.assertEqual({item["kind"] for item in mismatches}, {"level", "board_changed"})
        for raw in ([None, None], {"unknown": 1}, {"pixels": [[0, 0, 16]]}, {"level": True}):
            with self.subTest(raw=raw):
                _, error = _normalize_expectations(raw, 1)
                self.assertIsNotNone(error)

    def test_evidence_failure_reports_executed_action_and_stops(self) -> None:
        session = self.session("failure")
        session._initialize_evidence()
        session.seed_initial_history()
        memory = session.evidence_memory
        assert memory is not None
        with mock.patch.object(
            memory,
            "append_transition",
            side_effect=RuntimeError("disk full"),
        ):
            result = session.step_env({"actions": [{"action": "UP"}]})
        self.assertTrue(result["executed"])
        self.assertEqual(result["executed_count"], 1)
        self.assertEqual(result["stop_reason"], "evidence_error")
        self.assertIn("disk full", result["evidence_error"])
        self.assertEqual(len(session.game.game_run.history), 1)
        self.assertTrue(session.should_stop())

    def test_related_image_failure_preserves_executed_action(self) -> None:
        session = self.session("related_failure")
        session._initialize_evidence()
        session.seed_initial_history()
        session.write_runtime_state()
        agent = ToolAgent(model="fixture", base_url="http://127.0.0.1:1/v1")
        agent._step_env_callback = session.step_env
        agent._current_valid_actions = ["UP"]
        first = self.dispatch_payload(
            agent._run_python_tool(session.state_path, {"code": "action(['UP'])"})
        )
        self.assertNotIn("error", first)
        memory = session.evidence_memory
        assert memory is not None
        with mock.patch.object(
            memory,
            "get_frame",
            side_effect=RuntimeError("decode failed"),
        ):
            second = self.dispatch_payload(
                agent._run_python_tool(
                    session.state_path,
                    {"code": "action(['UP'], expect={'pixels': [[0,0,15]]})"},
                )
            )
        self.assertIn("PredictionMismatchError", second["error"])
        self.assertEqual(len(session.game.game_run.history), 2)
        self.assertIn("decode failed", session.evidence_warning or "")
        self.assertFalse(session.should_stop())
        self.assertEqual(agent._pending_evidence_images, [])

    def test_request_failure_restores_consumed_evidence_images(self) -> None:
        session = self.session("rollback")
        session._initialize_evidence()
        session.seed_initial_history()
        session.write_runtime_state()
        agent = ToolAgent(model="fixture", base_url="http://127.0.0.1:1/v1")
        agent._step_env_callback = session.step_env
        agent._current_valid_actions = ["UP"]
        agent._ensure_session(session.state_path)
        image = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,eA=="},
        }
        agent._pending_evidence_images = [("historical evidence", image)]
        with mock.patch.object(
            agent,
            "_chat_completion",
            side_effect=requests.ConnectionError("offline"),
        ):
            result = agent.analyze(
                session.state_path,
                0,
                valid_actions=["UP"],
                step_env=session.step_env,
                transcript_path=session.transcript_path,
            )
        self.assertTrue(result.retryable_failure)
        self.assertEqual(agent._pending_evidence_images, [("historical evidence", image)])
        memory = session.evidence_memory
        assert memory is not None
        memory.close()

    def test_post_action_persistence_failure_is_not_reported_as_unexecuted(self) -> None:
        session = self.session("post_action_failure")
        session._initialize_evidence()
        session.seed_initial_history()
        with mock.patch.object(
            session,
            "write_runtime_state",
            side_effect=OSError("disk full"),
        ):
            result = session.step_env({"actions": [{"action": "UP"}]})
        self.assertTrue(result["executed"])
        self.assertEqual(result["stop_reason"], "persistence_error")
        self.assertEqual(result["executed_count"], 1)
        self.assertEqual(len(session.game.game_run.history), 1)
        self.assertTrue(session.should_stop())

    def test_initialization_failure_runs_play_cleanup(self) -> None:
        session = self.session("init_failure")
        session.state_path.write_text("sentinel", encoding="utf-8")
        session.state_path.with_suffix(".evidence.sqlite").touch()
        session.play()
        self.assertFalse(session.state_path.exists())
        self.assertIn("already exists", session.evidence_failure or "")

    def test_timeout_yield_requeues_evidence_when_history_strips_images(self) -> None:
        session = self.session("timeout_yield")
        session._initialize_evidence()
        session.seed_initial_history()
        session.write_runtime_state()
        agent = ToolAgent(model="fixture", base_url="http://127.0.0.1:1/v1")
        agent._step_env_callback = session.step_env
        agent._current_valid_actions = ["UP"]
        agent._ensure_session(session.state_path)
        image = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,eA=="},
        }
        agent._pending_evidence_images = [("historical evidence", image)]
        with mock.patch.dict(os.environ, {"ARC3_HISTORY_IMAGE_KEEP": "0"}):
            with mock.patch.object(
                agent,
                "_chat_completion",
                side_effect=requests.ReadTimeout("read timed out"),
            ):
                result = agent.analyze(
                    session.state_path,
                    0,
                    valid_actions=["UP"],
                    step_env=session.step_env,
                    transcript_path=session.transcript_path,
                )
        self.assertTrue(result.yielded_control)
        self.assertEqual(agent._pending_evidence_images, [("historical evidence", image)])
        memory = session.evidence_memory
        assert memory is not None
        memory.close()

    def test_shared_agent_clears_evidence_on_game_switch(self) -> None:
        agent = ToolAgent(model="fixture", base_url="http://127.0.0.1:1/v1")
        agent._ensure_session(self.root / "game_a.json")
        agent._pending_evidence_images = [
            ("game A evidence", {"type": "image_url", "image_url": {"url": "x"}})
        ]
        agent._ensure_session(self.root / "game_b.json")
        self.assertEqual(agent._pending_evidence_images, [])

    def test_sandbox_keeps_legacy_action_handler_contract(self) -> None:
        initial_state = {
            "current_frame": {"grid": [[0]], "step": 0, "level": 1},
            "history": [],
            "valid_actions": ["UP"],
            "last_action_call_result": {},
        }

        def old_handler(actions, *, stale_after=None):
            return {
                "action_result": {
                    "executed": True,
                    "action_num": 1,
                    "level": 1,
                    "state": "NOT_FINISHED",
                    "valid_actions": ["UP"],
                    "board_changed": True,
                    "done": False,
                    "level_completed": False,
                    "game_over": False,
                    "run_complete": False,
                },
                "state": initial_state,
            }

        result = run_sandboxed_python(
            code="print(action(['UP'])['executed'])",
            timeout_seconds=2,
            initial_state=initial_state,
            action_handler=old_handler,
        )
        self.assertEqual(result["error"], "")
        self.assertIn("True", result["stdout"])

    def test_warmup_evidence_failure_still_runs_final_cleanup(self) -> None:
        session = self.session("warmup")
        session.solver._claim_warmup_slot = lambda: True
        with mock.patch(
            "inference.framework.solver.EvidenceMemory.append_transition",
            side_effect=RuntimeError("disk full"),
        ):
            session.play()
        self.assertEqual(len(session.game.game_run.history), 1)
        self.assertFalse(session.state_path.exists())
        self.assertEqual(session.game.game_run.state, "gave_up")
        self.assertIn("disk full", session.evidence_failure or "")

    def test_sandbox_visual_delivery_guard_and_real_image_message(self) -> None:
        session = self.session("visual")
        session._initialize_evidence()
        session.seed_initial_history()
        session.write_runtime_state()
        agent = ToolAgent(model="fixture", base_url="http://127.0.0.1:1/v1")
        agent._step_env_callback = session.step_env
        agent._current_valid_actions = ["UP"]
        result = self.dispatch_payload(
            agent._run_python_tool(
                session.state_path,
                {
                    "code": (
                        "evidence = inspect_evidence(-1, channel='initial', ordinal=0, crop=[0,0,1,1])\n"
                        "print(evidence['visual_pending'])\n"
                        "print(read_evidence_pixels(-1, 'initial', 0, [(0,0)]))\n"
                        "action(['UP'])"
                    )
                },
            )
        )
        self.assertIn("EvidenceVisualPendingError", result["error"])
        self.assertIn("[0]", result["stdout"])
        self.assertEqual(len(session.game.game_run.history), 0)
        self.assertEqual(len(agent._pending_evidence_images), 1)
        message = agent._build_user_message("inspect", session.current_frame())
        content = message["content"]
        self.assertTrue(any(part.get("type") == "image_url" for part in content if isinstance(part, dict)))
        self.assertTrue(any("historical evidence" in str(part.get("text", "")) for part in content if isinstance(part, dict)))
        action_result = self.dispatch_payload(
            agent._run_python_tool(session.state_path, {"code": "action(['UP'])"})
        )
        self.assertNotIn("error", action_result)
        self.assertEqual(len(session.game.game_run.history), 1)
        memory = session.evidence_memory
        assert memory is not None
        kinds = [item["kind"] for item in memory.list_events()]
        self.assertIn("inspect", kinds)
        self.assertIn("pixels", kinds)
        memory.close()

    def test_mismatch_returns_related_evidence_and_queues_comparison(self) -> None:
        session = self.session("mismatch")
        session._initialize_evidence()
        session.seed_initial_history()
        session.write_runtime_state()
        agent = ToolAgent(model="fixture", base_url="http://127.0.0.1:1/v1")
        agent._step_env_callback = session.step_env
        agent._current_valid_actions = ["UP"]
        first = self.dispatch_payload(
            agent._run_python_tool(session.state_path, {"code": "action(['UP'])"})
        )
        self.assertNotIn("error", first)
        second = self.dispatch_payload(
            agent._run_python_tool(
                session.state_path,
                {"code": "action(['UP'], expect={'pixels': [[0,0,15]]})"},
            )
        )
        self.assertIn("PredictionMismatchError", second["error"])
        self.assertEqual(len(session.game.game_run.history), 2)
        self.assertEqual(len(agent._pending_evidence_images), 1)
        memory = session.evidence_memory
        assert memory is not None
        self.assertEqual(len(memory.search(visible_through=2, action="ACTION1")), 1)
        self.assertIn(
            "prediction_mismatch",
            [item["kind"] for item in memory.list_events()],
        )
        memory.verify_integrity()
        memory.close()


if __name__ == "__main__":
    unittest.main()

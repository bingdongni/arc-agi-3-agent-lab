"""Unit tests: sandbox workspace + certify, Governor state machine, prompt plumbing.

Run:  bash run.sh -m pytest test_governor_units.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference.agent.governor import Governor, GovernorConfig, _grid_components
from inference.agent.python_tool_sandbox import run_sandboxed_python
from inference.agent.runtime_state import Frame, HistoryEntry, write_runtime_state
from inference.agent import tool_agent as ta


def _grid(rows: list[str]) -> list[list[int]]:
    return [[int(ch, 16) for ch in row] for row in rows]


def _frame_payload(grid: list[list[int]], step: int, level: int = 1) -> dict:
    return ta._ascii_frame_view_payload(Frame(grid=tuple(tuple(r) for r in grid), step=step, level=level))


def _state(history: list[tuple[str, list[list[int]]]], valid=("UP", "DOWN", "LEFT", "RIGHT")) -> dict:
    entries = []
    for step, (action, grid) in enumerate(history):
        entries.append({"action": action, "frame": _frame_payload(grid, step)})
    return {
        "current_frame": entries[-1]["frame"],
        "history": entries,
        "valid_actions": list(valid),
        "last_action_result": {},
    }


G0 = _grid(["0000", "0100", "0000", "0000"])
G1 = _grid(["0000", "0010", "0000", "0000"])  # moved right
G2 = _grid(["0000", "0001", "0000", "0000"])  # moved right again
G3 = _grid(["0000", "0001", "0000", "0000"])  # LEFT had no effect (wall test)


def _no_action(_a):
    raise RuntimeError("no actions in unit test")


# --------------------------------------------------------------------------- sandbox
def test_workspace_definitions_persist_and_broken_entry_is_reported():
    state = _state([("", G0)])
    result = run_sandboxed_python(
        code="print(helper(2)); print(CONST)",
        timeout_seconds=10,
        initial_state=state,
        action_handler=_no_action,
        workspace=[
            {"name": "helper", "source": "def helper(x):\n    return x * 21"},
            {"name": "const:CONST", "source": "CONST = 7"},
            {"name": "broken", "source": "def broken(:\n    pass"},
        ],
    )
    assert result["error"] == "", result
    assert result["stdout"].strip().splitlines() == ["42", "7"]
    assert [e["name"] for e in result["workspace_errors"]] == ["broken"]


def test_certify_reports_pass_fail_and_counterexample():
    state = _state([("", G0), ("RIGHT", G1), ("RIGHT", G2), ("LEFT", G3)])
    code = (
        "def pos(fr):\n"
        "    for r, line in enumerate(fr.ascii.splitlines()):\n"
        "        for c, ch in enumerate(line):\n"
        "            if ch != fr.ascii[0]:\n"
        "                return (r, c)\n"
        "    return None\n"
        "rep = certify({\n"
        "  'step_increments': 'f.step == b.step + 1',\n"
        "  'right_moves_right': \"a != 'RIGHT' or pos(f)[1] == pos(b)[1] + 1\",\n"
        "  'left_moves_left': \"a != 'LEFT' or pos(f)[1] == pos(b)[1] - 1\",\n"
        "  'bad_expr': 'undefined_name(b)',\n"
        "})\n"
        "result = rep\n"
    )
    result = run_sandboxed_python(code=code, timeout_seconds=10, initial_state=state, action_handler=_no_action)
    assert result["error"] == "", result
    report = result["result"]
    assert report["transitions_checked"] == 3
    by_name = {c["name"]: c for c in report["claims"]}
    assert by_name["step_increments"]["verdict"] == "certified"
    assert by_name["right_moves_right"]["verdict"] == "certified"
    assert by_name["left_moves_left"]["verdict"] == "rejected"
    assert "LEFT" in by_name["left_moves_left"]["counterexample"]
    assert by_name["bad_expr"]["errors"] == 3
    assert result["certifications"] and result["certifications"][0]["claims"]


def test_certify_expression_cannot_escape_sandbox():
    state = _state([("", G0), ("RIGHT", G1)])
    code = "result = certify({'esc': \"__import__('os').getcwd()\"})"
    result = run_sandboxed_python(code=code, timeout_seconds=10, initial_state=state, action_handler=_no_action)
    assert result["error"] == ""
    claim = result["result"]["claims"][0]
    assert claim["verdict"] == "rejected" and claim["errors"] == 1 and "not allowed" in claim["error"]


# --------------------------------------------------------------------------- governor
def _gov(**overrides) -> Governor:
    base = GovernorConfig(**{**GovernorConfig().__dict__, **overrides})
    return Governor(base)


def _exec(name: str, changed: bool, level: int = 1, count: int = 1) -> dict:
    return {
        "executed": True,
        "executed_actions": [name] * count,
        "executed_count": count,
        "board_changed": changed,
        "frame_count": 1,
        "level": level,
    }


def test_noact_streak_soft_and_hard_thresholds():
    gov = _gov(noact_soft=3, noact_hard=6)
    gov.observe_level(1)
    for _ in range(2):
        gov.observe_request_start()
        gov.observe_no_action_request()
    assert not gov.wants_soft_directive()
    gov.observe_no_action_request()
    assert gov.wants_soft_directive() and not gov.wants_host_probe()
    for _ in range(3):
        gov.observe_no_action_request()
    assert gov.wants_host_probe()
    lines = gov.prompt_lines(valid_actions=["UP", "DOWN", "MOUSE"])
    assert any("GOVERNOR" in l and "no action" in l for l in lines)
    assert any("Untried on this level: UP, DOWN" in l for l in lines)
    # an executed action resets the streak
    gov.observe_executed_actions([_exec("UP", True)], grid_before=G0, grid_after=G1)
    assert gov.noact_streak() == 0 and not gov.wants_soft_directive()
    assert gov.prompt_lines(valid_actions=["UP"]) == [] or all("no action" not in l for l in gov.prompt_lines(valid_actions=["UP"]))


def test_shadow_mode_emits_no_prompt_lines_but_records_events():
    gov = _gov(shadow=True)
    for _ in range(4):
        gov.observe_no_action_request()
    assert gov.prompt_lines(valid_actions=["UP"]) == []
    assert any(e["kind"] == "shadow_prompt_lines" for e in gov.events)
    assert gov.batch_cap() is None


def test_choose_probe_prefers_untried_then_unclicked_object():
    gov = _gov()
    gov.observe_level(1)
    gov.observe_executed_actions([_exec("UP", False)], grid_before=G0, grid_after=G0)
    probe = gov.choose_probe(["UP", "DOWN", "MOUSE"], G0)
    assert probe["action"] == "DOWN" and probe["_reason"] == "untried_action"
    gov.observe_executed_actions([_exec("DOWN", False)], grid_before=G0, grid_after=G0)
    grid = _grid(["00000000", "03300000", "03300000", "00000000", "00000660", "00000660", "00000000", "00000000"])
    probe = gov.choose_probe(["UP", "DOWN", "MOUSE"], grid)
    assert probe["action"] == "MOUSE" and probe["_reason"] == "unclicked_object"
    assert grid[probe["row"]][probe["col"]] in (3, 6)
    gov.observe_executed_actions([_exec(f"MOUSE(row={probe['row']}, col={probe['col']})", False)], grid_before=grid, grid_after=grid)
    probe2 = gov.choose_probe(["UP", "DOWN", "MOUSE"], grid)
    assert probe2["action"] == "MOUSE" and (probe2["row"], probe2["col"]) != (probe["row"], probe["col"])


def test_blind_action_breaker_and_batch_cap():
    gov = _gov(blind_window=10, blind_min_actions=10, blind_waste_ratio=0.6, blind_batch_cap=2)
    gov.observe_level(1)
    for _ in range(9):
        gov.observe_executed_actions([_exec("LEFT", False)], grid_before=G0, grid_after=G0)
    assert not gov.wants_blind_directive()
    gov.observe_executed_actions([_exec("LEFT", False)], grid_before=G0, grid_after=G0)
    assert gov.wants_blind_directive()
    assert gov.batch_cap() == 2
    lines = gov.prompt_lines(valid_actions=["LEFT"])
    assert any("changed nothing" in l for l in lines)
    # productive actions clear it
    for _ in range(8):
        gov.observe_executed_actions([_exec("RIGHT", True)], grid_before=G0, grid_after=G1)
    assert not gov.wants_blind_directive()


def test_level_transition_triggers_consolidation_once_and_recheck_flow():
    gov = _gov(recheck_min_transitions=2)
    gov.observe_level(1)
    gov.record_certifications([{"claims": [{"name": "c1", "expr": "True", "passed": 5, "failed": 0, "errors": 0}]}])
    assert [c.name for c in gov.certified_claims()] == ["c1"]
    gov.observe_executed_actions([{**_exec("UP", True), "level_completed": True, "level": 2}], grid_before=G0, grid_after=G1)
    assert gov.consolidation_due()
    lines = gov.prompt_lines(valid_actions=["UP"])
    assert any("consolidate" in l for l in lines) and any("Already certified: c1" in l for l in lines)
    assert not gov.consolidation_due()
    assert gov.claims_for_recheck() == []  # not enough transitions on level 2 yet
    gov.observe_executed_actions([_exec("UP", True, level=2), _exec("UP", True, level=2)], grid_before=G0, grid_after=G1)
    claims = gov.claims_for_recheck()
    assert [c.name for c in claims] == ["c1"]
    code = gov.recheck_code(claims)
    assert "certify(" in code and "transitions[" in code
    gov.record_recheck({"claims": [{"name": "c1", "passed": 1, "failed": 1, "errors": 0, "counterexample": "step 7 action UP"}]})
    assert gov.certified_claims() == []
    report = gov.pop_recheck_report()
    assert "BROKEN" in report and "c1" in report
    assert gov.claims_for_recheck() == []


def test_workspace_absorbs_defs_latest_wins_and_evicts():
    gov = _gov(workspace_max_chars=200)
    names = gov.absorb_snippet("import math\nX = 3\ndef f(a):\n    return a\nclass K:\n    pass\ny = f(1)\nprint(y)")
    assert names == ["import:math", "const:X", "f", "K"]
    gov.absorb_snippet("def f(a):\n    return a + 1\n")
    assert gov._workspace["f"].strip().endswith("return a + 1")
    assert gov.workspace_names()[-1] == "f"
    gov.absorb_snippet("def " + "g" * 10 + "(z):\n    return " + "'" + "x" * 150 + "'\n")
    assert len(gov.workspace_code()) <= 200
    assert gov.counters.get("workspace_evictions", 0) >= 1
    gov.drop_workspace_names(["K"])
    assert "K" not in gov.workspace_names()


def test_error_hints_are_cause_specific():
    gov = _gov()
    assert "pure Python" in gov.error_hint("Traceback\nImportError: Module 'time' is not allowed in the sandbox.")
    assert "workspace" in gov.error_hint("NameError: name 'open' is not defined")
    assert ".segmentation" in gov.error_hint("AttributeError: 'HistoryEntryView' object has no attribute 'step'")
    assert gov.error_hint("ZeroDivisionError: division by zero") == ""


def test_budget_line_uses_pace():
    gov = _gov()
    gov.observe_request_start(time_remaining_seconds=1200)
    gov.observe_response(latency_seconds=60)
    line = gov.budget_line()
    assert "20 minutes" in line and "about 20 more turns" in line


def test_grid_components_excludes_background():
    grid = _grid(["0000", "0330", "0330", "0000"])
    comps = _grid_components(grid)
    assert len(comps) == 1 and comps[0]["pixels"] == 4 and comps[0]["centroid"] in {(1, 1), (1, 2), (2, 1), (2, 2)}


# --------------------------------------------------------------------------- ToolAgent plumbing
class _FakeEnv:
    """Minimal step_env: RIGHT moves the pixel right, LEFT is a no-op."""

    def __init__(self, state_path: Path):
        self.state_path = state_path
        self.level = 1
        self.grid = [row[:] for row in G0]
        self.history = [HistoryEntry(action="", frame=Frame(grid=tuple(map(tuple, self.grid)), step=0, level=1))]
        self.write()

    def write(self):
        write_runtime_state(
            self.state_path,
            current_frame=Frame(grid=tuple(map(tuple, self.grid)), step=len(self.history) - 1, level=self.level),
            history=self.history,
        )

    def step(self, arguments):
        results = []
        for action in arguments["actions"]:
            name = action["action"]
            before = [row[:] for row in self.grid]
            if name == "RIGHT":
                r, c = next((r, c) for r in range(4) for c in range(4) if self.grid[r][c] == 1)
                if c < 3:
                    self.grid[r][c], self.grid[r][c + 1] = 0, 1
            display = name if name != "MOUSE" else f"MOUSE(row={action.get('row')}, col={action.get('col')})"
            self.history.append(HistoryEntry(action=display, frame=Frame(grid=tuple(map(tuple, self.grid)), step=len(self.history), level=self.level)))
            self.write()
            results.append(
                {
                    "executed": True,
                    "action_num": len(self.history) - 1,
                    "level": self.level,
                    "score": 0,
                    "reward": 0,
                    "state": "NOT_FINISHED",
                    "valid_actions": ["UP", "DOWN", "LEFT", "RIGHT", "MOUSE"],
                    "board_changed": before != self.grid,
                    "frame_count": 1,
                    "done": False,
                    "level_completed": False,
                    "game_over": False,
                    "run_complete": False,
                    "action_display": display,
                    "executed_actions": [display],
                    "executed_count": 1,
                }
            )
        return results[-1]


def _agent(monkeypatch, responses, **gov_overrides) -> ta.ToolAgent:
    monkeypatch.setenv("LOCAL_ANALYZER_YIELD_SECONDS", "0")
    cfg = GovernorConfig(**{**GovernorConfig().__dict__, **gov_overrides})
    agent = ta.ToolAgent(model="unit-test-model", base_url="http://127.0.0.1:9/v1", provider="vllm", governor=cfg)
    queue = list(responses)

    def fake_chat(self, messages, *, tools, request_timeout_seconds=None, request_seed=None):
        if not queue:
            return ta._ChatCompletionResult(message={"role": "assistant", "content": "done", "tool_calls": []}, finish_reason="stop", usage={})
        code = queue.pop(0)
        return ta._ChatCompletionResult(
            message={
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": code})}}],
            },
            finish_reason="tool_calls",
            usage={},
        )

    monkeypatch.setattr(ta.ToolAgent, "_chat_completion", fake_chat)
    return agent


def test_tool_agent_host_probe_and_workspace_end_to_end(tmp_path, monkeypatch):
    state_path = tmp_path / "tool_runtime_state.json"
    env = _FakeEnv(state_path)
    # 6 inspection-only snippets, the first defines a helper reused later
    snippets = ["def where(fr):\n    return fr.ascii.find('R')\nprint(where(current_frame))"] + ["print(where(current_frame))"] * 6
    agent = _agent(monkeypatch, snippets, noact_soft=3, noact_hard=6, shadow=False)
    transcript = tmp_path / "t.txt"
    # the analyzer loops up to 12 tool steps per analyze() call, so the streak builds inside one call
    result = agent.analyze(state_path, 0, valid_actions=["UP", "DOWN", "LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=transcript, analysis_step=1)
    assert result is not None
    text = transcript.read_text(encoding="utf-8")
    assert "GOVERNOR" in text
    # workspace: later snippets reused `where` without NameError
    assert "NameError" not in text
    assert "where" in agent.governor.workspace_names()
    # second analyze(): the streak is >= hard threshold -> host probe executes an untried action before the prompt
    result2 = agent.analyze(state_path, 0, valid_actions=["UP", "DOWN", "LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=transcript, analysis_step=2)
    text = transcript.read_text(encoding="utf-8")
    assert agent.governor.counters.get("host_probes", 0) >= 1, agent.governor.counters
    assert "Host probe executed" in text
    assert len(env.history) >= 2  # the probe really hit the environment


def test_tool_agent_inline_directive_rides_on_tool_result(tmp_path, monkeypatch):
    state_path = tmp_path / "tool_runtime_state.json"
    env = _FakeEnv(state_path)
    snippets = ["print(current_frame.shape)"] * 4 + ["action(['RIGHT'])"]
    agent = _agent(monkeypatch, snippets, noact_soft=3, noact_hard=99, shadow=False)
    agent.analyze(state_path, 0, valid_actions=["UP", "DOWN", "LEFT", "RIGHT"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=1)
    text = (tmp_path / "t.txt").read_text(encoding="utf-8")
    # the 3rd and 4th inspection-only calls carry the breaker on their tool result
    assert text.count("[GOVERNOR]") == 2
    assert "consecutive turns produced no action" in text
    assert "Untried on this level: UP, DOWN, LEFT, RIGHT" in text
    assert agent.governor.counters.get("inline_directives") == 2
    assert agent.governor.counters.get("host_probes", 0) == 0
    # the directive is part of the conversation the model sees next
    tool_msgs = [m for m in agent._history_messages if m.get("role") == "tool"]
    assert any("GOVERNOR:" in str(m.get("content")) for m in tool_msgs)
    assert len(env.history) == 2  # the model's own RIGHT ended the turn


def test_tool_agent_inline_directive_is_silent_in_shadow(tmp_path, monkeypatch):
    state_path = tmp_path / "tool_runtime_state.json"
    env = _FakeEnv(state_path)
    agent = _agent(monkeypatch, ["print(1)"] * 4 + ["action(['RIGHT'])"], noact_soft=3, shadow=True)
    agent.analyze(state_path, 0, valid_actions=["LEFT", "RIGHT"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=1)
    text = (tmp_path / "t.txt").read_text(encoding="utf-8")
    assert "[GOVERNOR]" not in text
    assert agent.governor.summary()["event_counts"].get("shadow_inline_directive") == 2


def test_governor_per_action_accounting_and_novelty_stall(tmp_path, monkeypatch):
    """Waste is judged per action from the runtime-state frames; cycling through
    already-seen boards for `novelty_stall` actions arms the blind breaker even
    when the board keeps changing."""
    state_path = tmp_path / "tool_runtime_state.json"
    env = _FakeEnv(state_path)
    # 3 RIGHT: two new boards (the pixel starts at col 1, stops at col 3), the third
    # RIGHT changes nothing. Then 8 distinct clicks: no change, no novelty.
    clicks8 = "action([{'action': 'MOUSE', 'row': i // 4, 'col': i % 4} for i in range(8)])"
    agent = _agent(monkeypatch, ["action(['RIGHT', 'RIGHT', 'RIGHT'])", clicks8], blind_min_actions=5, novelty_stall=8, shadow=False)
    agent.analyze(state_path, 0, valid_actions=["LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=1)
    agent.analyze(state_path, 3, valid_actions=["LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=2)
    gov = agent.governor
    lvl = gov.summary()["levels"]["1"]
    assert lvl["actions"] == 11 and lvl["distinct_boards"] == 3 and lvl["distinct_transitions"] == 11
    assert lvl["max_actions_since_new_board"] == 9
    assert gov.novelty_stalled() and gov.wants_blind_directive()
    nochange, repeat, since_new = gov.blind_breakdown()
    assert (nochange, repeat, since_new) == (9, 0, 9)
    # the next turn carries the novelty-stall directive (RIGHT is a known no-op on this
    # board, so the guard rejects it and the host eventually probes with LEFT)
    monkeypatch.setattr(ta.ToolAgent, "_chat_completion", _agent(monkeypatch, ["action(['RIGHT', 'RIGHT'])"], shadow=False)._chat_completion)
    agent.analyze(state_path, 11, valid_actions=["LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=3)
    text = (tmp_path / "t.txt").read_text(encoding="utf-8")
    assert "did not reach a single board you had not already seen" in text
    assert gov.counters.get("novelty_stall_directives", 0) >= 1
    assert gov.counters.get("actions") == len(env.history) - 1


def test_governor_repeat_transition_detection():
    """A (board, action) pair seen before counts as a repeat even when the board changes."""
    gov = Governor(GovernorConfig(shadow=False))
    f = lambda g, step: Frame(grid=tuple(map(tuple, g)), step=step, level=1)  # noqa: E731
    hist = [HistoryEntry("", f(G0, 0)), HistoryEntry("RIGHT", f(G1, 1)), HistoryEntry("LEFT", f(G0, 2)), HistoryEntry("RIGHT", f(G1, 3)), HistoryEntry("RIGHT", f(G2, 4))]
    item = {"executed": True, "executed_actions": ["RIGHT", "LEFT", "RIGHT", "RIGHT"], "executed_count": 4, "board_changed": True, "level": 1}
    gov.observe_executed_actions([item], grid_before=G0, grid_after=G2, history=hist)
    s = gov._stats()
    assert list(s.recent_repeat) == [False, False, True, False]
    assert list(s.recent_nochange) == [False, False, False, False]
    assert list(s.recent_waste) == [False, False, True, False]
    assert len(s.seen_transitions) == 3 and len(s.board_sigs) == 3
    assert gov.counters.get("repeat_transitions") == 1
    assert gov.counters.get("board_revisits") == 1  # LEFT back to G0 via a new transition
    # feeding the same history again consumes nothing
    gov.observe_executed_actions([item], grid_before=G0, grid_after=G2, history=hist)
    assert s.actions == 4


def test_tool_agent_batch_cap_applies_when_blind(tmp_path, monkeypatch):
    state_path = tmp_path / "tool_runtime_state.json"
    env = _FakeEnv(state_path)
    # 16 distinct clicks that change nothing (distinct, so the known-noop guard lets them through),
    # then one RIGHT (board changes -> clicks stop being known no-ops), then 10 more clicks.
    clicks16 = "action([{'action': 'MOUSE', 'row': i // 4, 'col': i % 4} for i in range(16)])"
    clicks10 = "action([{'action': 'MOUSE', 'row': i // 4, 'col': i % 4} for i in range(10)])"
    agent = _agent(monkeypatch, [clicks16, "action(['RIGHT'])", clicks10], blind_window=10, blind_min_actions=10, blind_batch_cap=3, shadow=False)
    agent.analyze(state_path, 0, valid_actions=["LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=1)
    assert len(env.history) == 17  # first batch unconstrained (breaker not yet armed)
    agent.analyze(state_path, 16, valid_actions=["LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=2)
    assert len(env.history) == 18
    assert agent.governor.wants_blind_directive()  # 9 of the last 10 actions were wasted
    agent.analyze(state_path, 17, valid_actions=["LEFT", "RIGHT", "MOUSE"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=3)
    assert len(env.history) == 21  # capped to 3
    assert agent.governor.counters.get("batch_caps_applied") == 1
    text = (tmp_path / "t.txt").read_text(encoding="utf-8")
    assert "governor_batch_cap" in text
    assert "changed nothing" in text  # blind directive reached the prompt


def test_tool_agent_recheck_runs_on_new_level(tmp_path, monkeypatch):
    state_path = tmp_path / "tool_runtime_state.json"
    env = _FakeEnv(state_path)
    agent = _agent(monkeypatch, ["result = certify({'step_inc': 'f.step == b.step + 1'})", "action(['RIGHT'])"], recheck_min_transitions=1, shadow=False)
    agent.analyze(state_path, 0, valid_actions=["LEFT", "RIGHT"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=1)
    # first analyze: RIGHT executed once (the certify snippet ran before with 0 transitions -> rejected: passed==0)
    gov = agent.governor
    assert gov.counters.get("claims_rejected", 0) == 1
    # certify again now that a transition exists, then simulate a level change
    monkeypatch.setattr(ta.ToolAgent, "_chat_completion", _agent(monkeypatch, ["result = certify({'step_inc': 'f.step == b.step + 1'})", "action(['RIGHT'])"], shadow=False)._chat_completion)
    agent.analyze(state_path, 1, valid_actions=["LEFT", "RIGHT"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=2)
    assert [c.name for c in gov.certified_claims()] == ["step_inc"]
    # the environment advances to level 2; the agent notices it from the runtime state
    env.level = 2
    env.grid = [row[:] for row in G0]
    env.write()
    monkeypatch.setattr(ta.ToolAgent, "_chat_completion", _agent(monkeypatch, ["action(['RIGHT'])", "print(1)"], shadow=False)._chat_completion)
    agent.analyze(state_path, 2, valid_actions=["LEFT", "RIGHT"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=3)
    assert gov.counters.get("level_transitions") == 1 and gov.counters.get("consolidation_prompts") == 1
    # one level-2 transition exists now -> the host re-verifies the certified claim before the next prompt
    agent.analyze(state_path, 3, valid_actions=["LEFT", "RIGHT"], step_env=env.step, transcript_path=tmp_path / "t.txt", analysis_step=4)
    assert gov.counters.get("rechecks", 0) >= 1, gov.counters
    assert gov.counters.get("claims_recheck_hold") == 1
    text = (tmp_path / "t.txt").read_text(encoding="utf-8")
    assert "re-verified by the host" in text and "consolidate" in text


class _QuirkEnv(_FakeEnv):
    """Like FakeEnv, but after ``quirk_from`` env steps a HUD-unrelated cell flips."""

    def __init__(self, state_path: Path, quirk_from: int = 3):
        super().__init__(state_path)
        self._n = 0
        self.quirk_from = quirk_from

    def step(self, arguments):
        result = None
        for action in arguments["actions"]:
            result = super().step({"actions": [action]})
            self._n += 1
            if self._n >= self.quirk_from:
                self.grid[0][0] = 7
                last = self.history[-1]
                self.history[-1] = HistoryEntry(
                    action=last.action,
                    frame=Frame(grid=tuple(map(tuple, self.grid)), step=last.frame.step, level=self.level),
                )
                self.write()
                result = dict(result)
                result["board_changed"] = True
        return result


ASCII_FAKEENV_STEP_FN = """
from itertools import product

def step_fn(before, action):
    rows = [list(line) for line in before.ascii.splitlines()]
    pos = None
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch == 'w':
                pos = (r, c)
    if pos is not None and action == 'RIGHT' and pos[1] + 1 < len(rows[pos[0]]):
        r, c = pos
        rows[r][c] = 'W'
        rows[r][c + 1] = 'w'
    return '\\n'.join(''.join(row) for row in rows)
"""


def test_tool_agent_ascii_step_fn_phi1_and_execute_checked_halt(tmp_path, monkeypatch):
    state_path = tmp_path / "tool_runtime_state.json"
    env = _QuirkEnv(state_path, quirk_from=3)
    define_and_move = ASCII_FAKEENV_STEP_FN + "\naction(['RIGHT', 'RIGHT'])\n"
    agent = _agent(monkeypatch, [define_and_move], shadow=False, consolidation=False)
    transcript = tmp_path / "t.txt"
    agent.analyze(
        state_path,
        0,
        valid_actions=["LEFT", "RIGHT", "UP", "DOWN"],
        step_env=env.step,
        transcript_path=transcript,
        analysis_step=1,
    )
    assert env._n == 2
    assert "step_fn" in agent.governor.workspace_names()
    monkeypatch.setattr(
        ta.ToolAgent,
        "_chat_completion",
        _agent(monkeypatch, ["action(['RIGHT', 'LEFT', 'UP'])"], shadow=False)._chat_completion,
    )
    agent.analyze(
        state_path,
        2,
        valid_actions=["LEFT", "RIGHT", "UP", "DOWN"],
        step_env=env.step,
        transcript_path=transcript,
        analysis_step=2,
    )
    text = transcript.read_text(encoding="utf-8")
    assert "WORLD-MODEL" in text
    assert "CERTIFIED" in text
    assert "def step_fn(before, action)" in text
    assert env._n == 3
    assert len(env.history) == 4
    assert agent._last_action_result.get("stop_reason") == "world_model_mismatch"
    assert agent.governor.counters.get("world_model_mismatch") == 1
    assert agent._last_action_result.get("executed_count") == 1


"""v6 E/P/V-plane integration tests: bounded reasoning + host advice.

Pure local tests; no model, network, environment, or GPU.
"""
from __future__ import annotations

from types import SimpleNamespace

import _stage_guard  # noqa: F401

from inference.agent import p_layer, tool_agent
from inference.agent.runtime_state import Frame, HistoryEntry


def _grid(rows):
    return tuple(tuple(row) for row in rows)


def _frame(grid, step=0, level=1):
    return Frame(grid=_grid(grid), step=step, level=level)


def _bare_agent():
    agent = object.__new__(tool_agent.ToolAgent)
    agent._summarized_knowledge = tool_agent._empty_world_model()
    agent._retained_facts = []
    agent._d6_retained_reasoning_enabled = False
    agent._d9_typed_records_enabled = False
    agent._d12_last_level = 0
    agent._d12_level_start_action = 0
    agent._d12_last_hint_action = 0
    agent._fingerprint_history = []
    agent._fingerprint_stuck_count = 0
    agent._history_messages = []
    agent._l1_engine_switch_enabled = False
    agent._current_engine = "llm"
    agent._graph_archive = None
    agent._consecutive_ineffective_actions = 0
    agent._consecutive_no_action_turns = 0
    agent._session_total_tokens = 0
    return agent


def test_e_plane_defaults_bound_unlimited_tool_loop():
    # TOOL_STEPS<=0 retains Tufa's semantic "no explicit user cap", while the
    # v6 host safety guards independently bound pathological multi-request tails.
    assert tool_agent._E_TURN_TOKEN_BUDGET == 8000
    assert tool_agent._E_MAX_TOOL_ROUNDS == 8


def test_build_user_prompt_flag_off_equivalent_when_no_advice():
    agent = _bare_agent()
    frame = _frame([[0, 0], [0, 1]], step=1)
    kwargs = dict(
        action_num=1,
        valid_actions=["UP", "DOWN"],
        current_frame=frame,
        history_entries=[HistoryEntry(action="", frame=frame)],
        previous_step_summary=None,
    )
    implicit = agent._build_user_prompt(**kwargs)
    explicit = agent._build_user_prompt(**kwargs, host_advice="")
    assert implicit == explicit
    assert "Verified transition evidence:" not in implicit


def test_build_user_prompt_adds_only_conditional_advice_line():
    agent = _bare_agent()
    frame = _frame([[0, 0], [0, 1]], step=2)
    base = agent._build_user_prompt(
        2,
        valid_actions=["UP", "DOWN"],
        current_frame=frame,
        history_entries=[],
        previous_step_summary=None,
    )
    advice = "Verified transition evidence: untried action families: DOWN."
    enriched = agent._build_user_prompt(
        2,
        valid_actions=["UP", "DOWN"],
        current_frame=frame,
        history_entries=[],
        previous_step_summary=None,
        host_advice=advice,
    )
    assert enriched.count(advice) == 1
    assert len(enriched) - len(base) == len(advice) + 1  # one newline


def test_p_state_advice_is_idempotent_across_analyze_and_sandbox_consumes():
    state = p_layer.PLayerState()
    g0 = _grid([[0, 0], [0, 1]])
    g1 = _grid([[0, 1], [0, 0]])
    history = [
        SimpleNamespace(action="", frame=SimpleNamespace(grid=g0, step=0, level=1)),
        SimpleNamespace(action="UP", frame=SimpleNamespace(grid=g1, step=1, level=1)),
        SimpleNamespace(action="DOWN", frame=SimpleNamespace(grid=g1, step=2, level=1)),
    ]
    state.consume_history(history)
    first = state.table.build_host_advice(g1, ["UP", "DOWN", "LEFT"])
    state.consume_history(history)  # sandbox path consumes same history again
    second = state.table.build_host_advice(g1, ["UP", "DOWN", "LEFT"])
    assert first == second
    assert state.transitions_recorded == 2


def test_python_action_normalizer_preserves_expectation_payload():
    agent = _bare_agent()
    normalized = agent._normalize_python_actions(
        [
            {"action": "UP", "expect": [[1, 2, "R"]]},
            {"action": "MOUSE", "row": 3, "col": 4, "expect": {"board_changed": True}},
        ]
    )
    assert normalized[0] == {"action": "UP", "expect": [[1, 2, "R"]]}
    assert normalized[1] == {
        "action": "MOUSE",
        "row": 3,
        "col": 4,
        "expect": {"board_changed": True},
    }

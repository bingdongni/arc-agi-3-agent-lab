"""P2/P3/P4 unit tests: exact transition table, frame-change prediction,
frontier computation, and PLayerState history consumption.

Pure deterministic stdlib logic -- no LLM, no env, no GPU.
"""
from __future__ import annotations

from types import SimpleNamespace

import _stage_guard  # noqa: F401  (must precede inference.* imports)

from inference.agent import p_layer
from inference.agent.p_layer import (
    PLayerState,
    TransitionTable,
    action_key,
    grid_state_hash,
)


def _grid(rows: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(r) for r in rows)


G0 = _grid([[0, 0], [0, 0]])
G1 = _grid([[0, 0], [0, 1]])
G2 = _grid([[0, 0], [1, 1]])
G3 = _grid([[1, 0], [1, 1]])
H0 = grid_state_hash(G0)
H1 = grid_state_hash(G1)
H2 = grid_state_hash(G2)
H3 = grid_state_hash(G3)


def _frame(grid, step=0, level=0):
    return SimpleNamespace(grid=grid, step=step, level=level)


def _entry(action, grid, step=0, level=0):
    return SimpleNamespace(action=action, frame=_frame(grid, step, level))


# ---------------------------------------------------------------------------
# TransitionTable (P2)
# ---------------------------------------------------------------------------


def test_record_and_query_known():
    t = TransitionTable()
    t.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    q = t.query_transition(H0, "UP")
    assert q["known"] is True
    assert q["changed"] is True
    assert q["level_up"] is False
    assert q["same_state"] is False
    assert q["observations"] == 1


def test_query_unknown_returns_global_stats_only():
    t = TransitionTable()
    q = t.query_transition(H0, "UP")
    assert q["known"] is False
    assert q["global_tried"] == 0
    assert q["global_change_rate"] == 0.0


def test_repeated_record_counts_observations():
    t = TransitionTable()
    for _ in range(3):
        t.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    assert t.query_transition(H0, "UP")["observations"] == 3


def test_unchanged_action_recorded_as_same_state():
    t = TransitionTable()
    t.record(H0, action_key("UP"), H0, changed=False, level_up=False)
    q = t.query_transition(H0, "UP")
    assert q["known"] is True
    assert q["changed"] is False
    assert q["same_state"] is True
    assert t.action_stats()["UP"]["change_rate"] == 0.0


def test_action_stats_aggregation():
    t = TransitionTable()
    t.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    t.record(H1, action_key("UP"), H2, changed=True, level_up=False)
    t.record(H2, action_key("UP"), H2, changed=False, level_up=False)
    t.record(H0, action_key("LEFT"), H3, changed=True, level_up=False)
    stats = t.action_stats()
    assert stats["UP"] == {"tried": 3, "changed": 2, "change_rate": 2 / 3}
    assert stats["LEFT"] == {"tried": 1, "changed": 1, "change_rate": 1.0}


def test_visit_count():
    t = TransitionTable()
    t.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    t.record(H0, action_key("LEFT"), H2, changed=True, level_up=False)
    t.record(H1, action_key("UP"), H2, changed=True, level_up=False)
    assert t.visit_count(H0) == 2
    assert t.visit_count(H1) == 1
    assert t.visit_count(H2) == 0


# ---------------------------------------------------------------------------
# Frontier (P4)
# ---------------------------------------------------------------------------


def test_unseen_actions_excludes_tried_in_state():
    t = TransitionTable()
    t.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    unseen = t.unseen_actions(H0, ["UP", "DOWN", "MOUSE"])
    names = [u["action"] for u in unseen]
    assert "UP" not in names
    assert set(names) == {"DOWN", "MOUSE"}


def test_unseen_actions_ordered_by_global_change_rate():
    t = TransitionTable()
    # UP: 2/2 changed (rate 1.0); DOWN: 0/1 (rate 0.0); RIGHT: never tried.
    t.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    t.record(H1, action_key("UP"), H2, changed=True, level_up=False)
    t.record(H2, action_key("DOWN"), H2, changed=False, level_up=False)
    unseen = t.unseen_actions(H3, ["UP", "DOWN", "RIGHT"])
    assert [u["action"] for u in unseen] == ["UP", "DOWN", "RIGHT"]
    assert unseen[0]["global_change_rate"] == 1.0
    assert unseen[2]["global_tried"] == 0


def test_frontier_is_per_state():
    t = TransitionTable()
    t.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    # UP tried in H0 but not in H1.
    assert [u["action"] for u in t.unseen_actions(H1, ["UP"])] == ["UP"]
    assert t.unseen_actions(H0, ["UP"]) == []


def test_mouse_coords_distinct_but_frontier_by_name():
    t = TransitionTable()
    t.record(H0, action_key("MOUSE(row=1, col=1)"), H1, changed=True, level_up=False)
    # Different coordinates = different memorized transition.
    assert t.query_transition(H0, "MOUSE(row=2, col=2)")["known"] is False
    assert t.query_transition(H0, "MOUSE(row=1, col=1)")["known"] is True
    # But the frontier considers the MOUSE action-family tried in this state.
    assert t.unseen_actions(H0, ["UP", "MOUSE"])[0]["action"] == "UP"


def test_fifo_cap_evicts_oldest(monkeypatch):
    monkeypatch.setattr(p_layer, "_MAX_TRANSITIONS", 3)
    t = TransitionTable()
    grids = [_grid([[i, 0], [0, 0]]) for i in range(1, 6)]
    for i in range(4):
        t.record(H0, action_key(f"A{i}"), grid_state_hash(grids[i]), changed=True, level_up=False)
    assert len(t._transitions) == 3
    assert t.query_transition(H0, "A0")["known"] is False  # evicted (oldest)
    assert t.query_transition(H0, "A3")["known"] is True


# ---------------------------------------------------------------------------
# PLayerState.consume_history
# ---------------------------------------------------------------------------


def test_consume_history_records_per_action():
    st = PLayerState()
    entries = [
        _entry("", G0, step=0, level=0),
        _entry("UP", G1, step=1, level=0),
        _entry("LEFT", G2, step=2, level=0),
    ]
    st.consume_history(entries)
    assert st.transitions_recorded == 2
    assert st.table.query_transition(H0, "UP")["known"] is True
    assert st.table.query_transition(H1, "LEFT")["known"] is True


def test_consume_history_idempotent():
    st = PLayerState()
    entries = [_entry("", G0), _entry("UP", G1, step=1)]
    st.consume_history(entries)
    st.consume_history(entries)
    st.consume_history(list(entries))
    assert st.transitions_recorded == 1
    assert st.table.query_transition(H0, "UP")["observations"] == 1


def test_consume_history_incremental():
    st = PLayerState()
    st.consume_history([_entry("", G0), _entry("UP", G1, step=1)])
    st.consume_history([_entry("", G0), _entry("UP", G1, step=1), _entry("LEFT", G2, step=2)])
    assert st.transitions_recorded == 2


def test_consume_history_detects_level_up():
    st = PLayerState()
    st.consume_history(
        [_entry("", G0, step=0, level=0), _entry("UP", G1, step=1, level=1)]
    )
    assert st.table.query_transition(H0, "UP")["level_up"] is True


def test_consume_history_resyncs_on_reset():
    st = PLayerState()
    st.consume_history([_entry("", G0), _entry("UP", G1, step=1), _entry("LEFT", G2, step=2)])
    assert st.transitions_recorded == 2
    # History restarted underneath us (defensive path; new game without reset).
    st.consume_history([_entry("", G3)])
    assert st.transitions_recorded == 2  # seed entry has no action: nothing recorded


def test_consume_history_updates_objects_and_diff():
    st = PLayerState()
    st.consume_history([_entry("", G0), _entry("UP", G1, step=5, level=0)])
    assert len(st.current_objects) == len(p_layer.segment_grid(G1))
    assert st.last_diff["step"] == 5


def test_consume_history_skips_empty_actions_and_missing_frames():
    st = PLayerState()
    entries = [
        SimpleNamespace(action="", frame=_frame(G0)),
        SimpleNamespace(action="", frame=_frame(G1, step=1)),  # no action: no transition
        SimpleNamespace(action="UP", frame=None),  # missing frame: skipped safely
        _entry("LEFT", G2, step=2),
    ]
    st.consume_history(entries)
    # Only LEFT recorded (previous entry has frame=None so even that is guarded).
    assert st.transitions_recorded == 0  # LEFT's before-frame is None -> guarded
    st2 = PLayerState()
    st2.consume_history([_entry("", G0), _entry("UP", G1, step=1), _entry("LEFT", G2, step=2)])


# ---------------------------------------------------------------------------
# Host-driven advice / replay-to-win (v6 V-plane)
# ---------------------------------------------------------------------------


def test_known_level_up_plan_uses_only_observed_edges():
    st = PLayerState()
    st.consume_history(
        [
            _entry("", G0, step=0, level=0),
            _entry("UP", G1, step=1, level=0),
            _entry("LEFT", G2, step=2, level=0),
            _entry("RIGHT", G3, step=3, level=1),
        ]
    )
    # G0 -> G1 -> G2 -> G3 is the sole exact observed path to level-up.
    assert st.table.known_level_up_plan(G0) == ["UP", "LEFT", "RIGHT"]
    assert st.table.known_level_up_plan(G1) == ["LEFT", "RIGHT"]
    assert st.table.known_level_up_plan(G3) == []


def test_known_level_up_plan_returns_none_without_observed_route():
    st = PLayerState()
    st.consume_history(
        [
            _entry("", G0, step=0, level=0),
            _entry("UP", G1, step=1, level=0),
        ]
    )
    assert st.table.known_level_up_plan(G0) is None


def test_host_advice_is_empty_before_observations():
    st = PLayerState()
    assert st.table.build_host_advice(G0, ["UP", "DOWN"]) == ""


def test_host_advice_reports_exact_replay_path():
    st = PLayerState()
    st.consume_history(
        [
            _entry("", G0, step=0, level=0),
            _entry("UP", G1, step=1, level=0),
            _entry("LEFT", G2, step=2, level=0),
            _entry("RIGHT", G3, step=3, level=1),
        ]
    )
    advice = st.table.build_host_advice(G0, ["UP", "LEFT", "RIGHT"])
    assert "Verified replay evidence" in advice
    assert "UP, LEFT, RIGHT" in advice


def test_host_advice_reports_frontier_and_never_predicts_noop():
    st = PLayerState()
    st.consume_history(
        [
            _entry("", G0, step=0, level=0),
            _entry("UP", G1, step=1, level=0),
            _entry("LEFT", G1, step=2, level=0),
        ]
    )
    advice = st.table.build_host_advice(G1, ["UP", "DOWN", "LEFT", "RIGHT"])
    # 2026-08-15 real-engine finding: grid-keyed no-op claims are unsound
    # (violated in 8/25 games; hidden timers break grid identity). The advice
    # channel must report historical facts only, never outcome predictions.
    assert "no-op" not in advice
    assert "untried action families" in advice


def test_confirmed_noop_prefix_requires_repeated_exact_observation():
    table = TransitionTable()
    noop = action_key("DOWN")
    table.record(H0, noop, H0, changed=False, level_up=False)
    # One sample is insufficient: animation/randomness may alias a raw no-op.
    assert table.confirmed_noop_prefix(G0, ["DOWN"]) == 0
    table.record(H0, noop, H0, changed=False, level_up=False)
    assert table.confirmed_noop_prefix(G0, ["DOWN"]) == 1


def test_confirmed_noop_prefix_stops_before_state_changing_action():
    table = TransitionTable()
    noop = action_key("DOWN")
    table.record(H0, noop, H0, changed=False, level_up=False)
    table.record(H0, noop, H0, changed=False, level_up=False)
    table.record(H0, action_key("UP"), H1, changed=True, level_up=False)
    # Only the leading no-op is suppressible; UP and everything after it remain.
    assert table.confirmed_noop_prefix(G0, ["DOWN", "UP", "DOWN"]) == 1


def test_confirmed_noop_prefix_is_state_and_coordinate_specific():
    table = TransitionTable()
    click_a = action_key("MOUSE(row=1, col=1)")
    table.record(H0, click_a, H0, changed=False, level_up=False)
    table.record(H0, click_a, H0, changed=False, level_up=False)
    assert table.confirmed_noop_prefix(G0, ["MOUSE(row=1, col=1)"]) == 1
    assert table.confirmed_noop_prefix(G1, ["MOUSE(row=1, col=1)"]) == 0
    assert table.confirmed_noop_prefix(G0, ["MOUSE(row=1, col=2)"]) == 0

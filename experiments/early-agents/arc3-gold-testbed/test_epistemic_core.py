"""CPU tests for residual identity, progress-stall, host findings, empowerment.

These tests use synthetic grids only — no public-game templates — so a pass
is evidence of mechanism, not of overfitting tn36/sp80.
"""
from __future__ import annotations

from inference.agent.epistemic_core import (
    ResidualTracker,
    action_stem,
    parse_mouse_click,
    progress_stalled,
    rank_mouse_targets,
    structure_signature,
)
from inference.agent.governor import Governor, GovernorConfig
from inference.agent.runtime_state import Frame, HistoryEntry


def _hud(timer: int, player_c: int) -> list[list[int]]:
    """5x6 board: row 0 is a phase-shifted clock, a 1-pixel agent sits on row 3."""
    grid = [[0] * 6 for _ in range(5)]
    for col in range(6):
        grid[0][col] = (timer + col) % 16
    grid[3][player_c] = 2
    return grid


def _maze(pr: int, pc: int, size: int = 8) -> list[list[int]]:
    grid = [[0] * size for _ in range(size)]
    grid[pr][pc] = 3
    return grid


def test_action_stem_strips_mouse_payload():
    assert action_stem("MOUSE(row=4, col=9)") == "MOUSE"
    assert action_stem("LEFT") == "LEFT"
    assert parse_mouse_click("MOUSE(row=4, col=9)") == (4, 9)


def test_clock_cells_become_residual_after_enough_ticks():
    tracker = ResidualTracker(clock_min_n=10, clock_min_rate=0.8)
    player = 1
    before = _hud(0, player)
    for t in range(16):
        action = "RIGHT" if t % 2 == 0 else "LEFT"
        player = 2 if action == "RIGHT" else 1
        after = _hud(t + 1, player)
        tracker.observe(before, after, action)
        before = after
    residual = tracker.residual_cells()
    assert all(r == 0 for r, _ in residual), residual
    assert len(residual) == 6
    assert len(tracker.ctrl_sigs) <= 3
    findings = tracker.findings(min_samples=3)
    kinds = {f.kind for f in findings}
    assert "residual" in kinds
    names = {f.name for f in findings}
    assert "LEFT_always_ctrl" in names and "RIGHT_always_ctrl" in names


def test_left_into_wall_is_mined_as_never_ctrl_after_residual():
    tracker = ResidualTracker(clock_min_n=8, clock_min_rate=0.8)
    before = _hud(0, 0)  # agent already against the left wall
    for t in range(12):
        after = _hud(t + 1, 0)
        tracker.observe(before, after, "LEFT")
        before = after
    # clock isolated; LEFT never moved the agent
    assert len(tracker.residual_cells()) == 6
    names = {f.name for f in tracker.findings(min_samples=8)}
    assert "LEFT_no_ctrl" in names


def test_maze_exploration_does_not_create_a_clock_residual():
    tracker = ResidualTracker()
    r, c = 0, 0
    before = _maze(r, c)
    for i in range(40):
        c = (c + 1) % 8
        if c == 0:
            r = (r + 1) % 8
        after = _maze(r, c)
        tracker.observe(before, after, "RIGHT")
        before = after
    assert tracker.residual_cells() == frozenset()
    assert len(tracker.ctrl_sigs) >= 30
    assert not progress_stalled(
        actions=40,
        distinct_full=len(tracker.ctrl_sigs),
        distinct_ctrl=len(tracker.ctrl_sigs),
        distinct_struct=len(tracker.struct_sigs),
    )


def test_progress_stalled_predicate_separates_hud_from_maze():
    assert progress_stalled(
        actions=40, distinct_full=16, distinct_ctrl=2, distinct_struct=2
    )
    assert not progress_stalled(
        actions=40, distinct_full=38, distinct_ctrl=36, distinct_struct=36
    )
    assert not progress_stalled(
        actions=20, distinct_full=20, distinct_ctrl=2, distinct_struct=2
    )


def test_structure_signature_ignores_residual_clock():
    a = structure_signature(_hud(1, 1), residual=[(0, c) for c in range(6)])
    b = structure_signature(_hud(8, 1), residual=[(0, c) for c in range(6)])
    assert a == b
    c = structure_signature(_hud(1, 2), residual=[(0, c) for c in range(6)])
    assert a != c


def test_rank_mouse_prefers_color_that_previously_moved_ctrl():
    comps = [
        {"color": 4, "pixels": 20, "centroid": (2, 2), "cells": [(2, 2)]},
        {"color": 7, "pixels": 9, "centroid": (5, 5), "cells": [(5, 5)]},
    ]
    ranked = rank_mouse_targets(
        comps,
        clicked_cells=set(),
        color_ctrl_hits={7: 3},
        cell_key=lambda r, c: (r // 4, c // 4),
    )
    assert ranked[0]["_color"] == 7
    assert ranked[0]["_reason"] == "empowerment_object"


def _history(pairs: list[tuple[str, list[list[int]]]]) -> list[HistoryEntry]:
    entries: list[HistoryEntry] = []
    for step, (action, grid) in enumerate(pairs):
        entries.append(
            HistoryEntry(
                action=action,
                frame=Frame(grid=tuple(tuple(row) for row in grid), step=step, level=1),
            )
        )
    return entries


def _exec(name: str) -> dict:
    return {
        "executed": True,
        "executed_actions": [name],
        "executed_count": 1,
        "board_changed": True,
        "frame_count": 1,
        "level": 1,
    }


def test_governor_progress_stall_fires_on_hud_spray_not_maze():
    hud_gov = Governor(
        GovernorConfig(
            progress_min_actions=40,
            progress_ctrl_ratio=0.25,
            progress_full_ratio=0.55,
            blind_min_actions=25,
        )
    )
    player = 1
    pairs: list[tuple[str, list[list[int]]]] = [("", _hud(0, player))]
    executed = []
    for t in range(40):
        action = "RIGHT" if t % 2 == 0 else "LEFT"
        player = 2 if action == "RIGHT" else 1
        pairs.append((action, _hud(t + 1, player)))
        executed.append(_exec(action))
    hud_gov.observe_executed_actions(
        executed,
        grid_before=pairs[0][1],
        grid_after=pairs[-1][1],
        history=_history(pairs),
    )
    summary = hud_gov.summary()["levels"]["1"]
    assert summary["actions"] == 40
    assert summary["distinct_boards"] >= 12
    assert summary["distinct_ctrl"] <= 6
    assert summary["residual_cells"] == 6
    assert hud_gov.progress_stalled()
    assert hud_gov.wants_blind_directive()
    text = "\n".join(hud_gov.prompt_lines(valid_actions=["LEFT", "RIGHT", "MOUSE"]))
    assert "controllable" in text.lower()
    assert "HOST-CERTIFIED" in text

    maze_gov = Governor(
        GovernorConfig(
            progress_min_actions=40,
            progress_ctrl_ratio=0.25,
            progress_full_ratio=0.55,
        )
    )
    r, c = 0, 0
    maze_pairs: list[tuple[str, list[list[int]]]] = [("", _maze(r, c))]
    maze_exec = []
    for _ in range(40):
        c = (c + 1) % 8
        if c == 0:
            r = (r + 1) % 8
        maze_pairs.append(("RIGHT", _maze(r, c)))
        maze_exec.append(_exec("RIGHT"))
    maze_gov.observe_executed_actions(
        maze_exec,
        grid_before=maze_pairs[0][1],
        grid_after=maze_pairs[-1][1],
        history=_history(maze_pairs),
    )
    maze_sum = maze_gov.summary()["levels"]["1"]
    assert maze_sum["residual_cells"] == 0
    assert maze_sum["distinct_ctrl"] >= 30
    assert not maze_gov.progress_stalled()

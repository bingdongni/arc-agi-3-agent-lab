"""Tests for the prequential, game-agnostic local object-effect table."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "bundle" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))

from inference.scientist.effect_table import (
    ObjectEffectTable,
    local_context_signature,
    object_type_signature,
)
from inference.scientist.perception import compare_frames, perceive_frame
from inference.scientist.types import ActionToken


def _frame(grid, *, step=0, level=1):
    return perceive_frame(grid, step=step, level=level)


def _single_cell(col: int, *, color: int = 1, width: int = 9):
    grid = [[0] * width for _ in range(5)]
    grid[2][col] = color
    return grid


def _translation(col: int, *, step: int, color: int = 1):
    before = _frame(_single_cell(col, color=color), step=step)
    after = _frame(_single_cell(col + 1, color=color), step=step + 1)
    return compare_frames(before, ActionToken("ACTION4"), after)


def test_lifted_type_and_context_ignore_absolute_color_and_position():
    left = _frame(_single_cell(2, color=1), step=0)
    right = _frame(_single_cell(5, color=7), step=0)
    left_object = left.objects[0]
    right_object = right.objects[0]

    assert object_type_signature(left_object) == object_type_signature(right_object)
    assert local_context_signature(
        left, left_object, ActionToken("ACTION4")
    ) == local_context_signature(right, right_object, ActionToken("ACTION4"))


def test_relational_palette_type_is_color_permutation_invariant():
    first_grid = [[0] * 7 for _ in range(5)]
    first_grid[2][2:4] = [1, 2]
    first_grid[1][5] = 2
    second_grid = [[0] * 7 for _ in range(5)]
    second_grid[2][2:4] = [7, 4]
    second_grid[1][5] = 4
    first = _frame(first_grid)
    second = _frame(second_grid)
    first_object = max(first.objects, key=lambda item: item.area)
    second_object = max(second.objects, key=lambda item: item.area)

    assert object_type_signature(
        first_object, frame=first, mode="relational_palette"
    ) == object_type_signature(
        second_object, frame=second, mode="relational_palette"
    )


def test_relational_palette_can_split_same_shape_by_scene_frequency():
    grid = [[0] * 9 for _ in range(5)]
    grid[1][1] = 1
    grid[1][4] = 2
    grid[3][4] = 2
    grid[3][7] = 2
    frame = _frame(grid)
    rare = next(item for item in frame.objects if item.colors == (1,))
    common = next(item for item in frame.objects if item.colors == (2,))

    assert object_type_signature(rare) == object_type_signature(common)
    assert object_type_signature(
        rare, frame=frame, mode="relational_palette"
    ) != object_type_signature(
        common, frame=frame, mode="relational_palette"
    )


def test_relational_context_adds_color_invariant_nearest_object_geometry():
    near_grid = [[0] * 11 for _ in range(5)]
    near_grid[2][2] = 1
    near_grid[2][5] = 2
    far_grid = [[0] * 11 for _ in range(5)]
    far_grid[2][2] = 7
    far_grid[2][9] = 4
    near = _frame(near_grid)
    far = _frame(far_grid)
    near_item = next(item for item in near.objects if item.colors == (1,))
    far_item = next(item for item in far.objects if item.colors == (7,))

    assert local_context_signature(
        near, near_item, ActionToken("ACTION1"), mode="adjacency"
    ) == local_context_signature(
        far, far_item, ActionToken("ACTION1"), mode="adjacency"
    )
    assert local_context_signature(
        near, near_item, ActionToken("ACTION1"), mode="relational"
    ) != local_context_signature(
        far, far_item, ActionToken("ACTION1"), mode="relational"
    )


def test_predictions_are_prequential_and_do_not_use_the_current_transition():
    table = ObjectEffectTable()
    updates = [table.observe(_translation(col, step=index * 2)) for index, col in enumerate((1, 2, 3, 4))]

    assert [len(update.predictions) for update in updates] == [0, 0, 0, 1]
    assert updates[-1].predictions[0].correct
    summary = table.summary()
    assert summary["opportunities"] == 4
    assert summary["predictions"] == 1
    assert summary["accuracy"] == 1.0
    assert summary["coverage"] == 0.25


def test_all_objects_in_one_transition_share_the_same_pre_update_snapshot():
    table = ObjectEffectTable()
    action = ActionToken("ACTION1")

    def two_objects(step: int):
        grid = [[0] * 9 for _ in range(5)]
        grid[2][2] = 1
        grid[2][6] = 2
        return _frame(grid, step=step)

    for index in range(3):
        frame = two_objects(index)
        table.observe(compare_frames(frame, action, frame))
    update = table.observe(compare_frames(two_objects(4), action, two_objects(5)))

    assert update.opportunities == 2
    assert len(update.predictions) == 2
    assert all(prediction.correct for prediction in update.predictions)


def test_local_context_resolves_mixed_boundary_effects_without_action_semantics():
    table = ObjectEffectTable()
    action = ActionToken("ACTION4")
    for index in range(3):
        table.observe(_translation(2 + index, step=index * 2))
        blocked = _frame(_single_cell(8), step=20 + index)
        table.observe(compare_frames(blocked, action, blocked))

    summary = table.summary(include_rows=True)
    assert summary["mixed_coarse_rows"] == 1
    assert summary["context_resolved_coarse_rows"] == 1
    local = [
        row for row in summary["row_diagnostics"] if row["resolution"] == "local"
    ]
    assert len(local) == 2
    assert all(row["identified"] for row in local)


def test_adaptive_relational_context_backs_off_to_identified_adjacency_row():
    table = ObjectEffectTable(context_mode="adaptive_relational")
    action = ActionToken("ACTION4")

    def transition(player_col: int, marker_col: int, step: int):
        before_grid = _single_cell(player_col, width=13)
        before_grid[0][marker_col] = 2
        before_grid[1][marker_col] = 2
        after_grid = _single_cell(player_col + 1, width=13)
        after_grid[0][marker_col] = 2
        after_grid[1][marker_col] = 2
        return compare_frames(
            _frame(before_grid, step=step),
            action,
            _frame(after_grid, step=step + 1),
        )

    for index, marker_col in enumerate((4, 7, 10)):
        table.observe(transition(1, marker_col, index * 2))
    update = table.observe(transition(1, 12, 10))
    player_prediction = next(
        prediction
        for prediction in update.predictions
        if prediction.actual == "position"
    )
    assert player_prediction.resolution == "local"
    assert player_prediction.correct


def test_episode_boundaries_and_spawn_effects_fail_closed():
    table = ObjectEffectTable()
    before = _frame(_single_cell(2), step=0, level=1)
    after_level = _frame(_single_cell(2), step=1, level=2)
    boundary = compare_frames(
        before,
        ActionToken("ACTION1"),
        after_level,
        level_completed=True,
    )
    assert table.observe(boundary).ignored_reason == "episode_boundary"

    spawned_grid = _single_cell(2)
    spawned_grid[1][6] = 2
    spawn = compare_frames(
        before,
        ActionToken("ACTION2"),
        _frame(spawned_grid, step=1),
    )
    assert table.observe(spawn).ignored_reason == "spawn_not_locally_attributed"
    assert table.summary()["opportunities"] == 0


def test_dirichlet_configuration_is_validated():
    with pytest.raises(ValueError, match="alpha"):
        ObjectEffectTable(alpha=0)
    with pytest.raises(ValueError, match="support"):
        ObjectEffectTable(min_support=0)

"""P1 object segmentation & tracking unit tests (P-layer base).

Pure deterministic stdlib logic -- no LLM, no env, no GPU. Feeds the
zero-downside guarantee: P-layer code must be exactly correct because the
LLM may rely on its outputs as advisory ground truth.
"""
from __future__ import annotations

import importlib
import random

import _stage_guard  # noqa: F401  (must precede inference.* imports)

from inference.agent import p_layer
from inference.agent.p_layer import (
    ObjectTracker,
    action_key,
    grid_state_hash,
    segment_grid,
)


def _grid(rows: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(r) for r in rows)


def _fg(comps):
    """Foreground (non-zero-value) components/objects."""
    return [c for c in comps if c["value"] != 0] if isinstance(comps[0], dict) else [o for o in comps if o.value != 0]


# ---------------------------------------------------------------------------
# segment_grid
# ---------------------------------------------------------------------------


def test_segment_single_block_geometry():
    grid = _grid(
        [
            [0, 0, 0, 0, 0],
            [0, 3, 3, 0, 0],
            [0, 3, 3, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    comps = segment_grid(grid)
    assert len(comps) == 2  # background + block
    block = _fg(comps)[0]
    assert block["value"] == 3
    assert block["area"] == 4
    assert block["bbox"] == (1, 1, 2, 2)
    assert block["centroid"] == (1.5, 1.5)
    assert block["cells"] == {(1, 1), (1, 2), (2, 1), (2, 2)}


def test_segment_uses_4_connectivity():
    grid = _grid(
        [
            [5, 0, 0],
            [0, 5, 0],
            [0, 0, 0],
        ]
    )
    comps = segment_grid(grid)
    fg = _fg(comps)
    assert len(fg) == 2  # diagonal cells are NOT 4-connected
    assert all(c["area"] == 1 for c in fg)


def test_translation_invariant_shape_hash():
    grid = _grid(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 2, 2, 0, 4, 4],
            [0, 2, 0, 0, 4, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    comps = segment_grid(grid)
    fg = _fg(comps)
    assert len(fg) == 2
    # Same L-tromino shape, different color -> hash differs (color is part of identity).
    assert fg[0]["shape_hash"] != fg[1]["shape_hash"]
    grid2 = _grid(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 2, 2, 0, 0, 0],
            [0, 2, 0, 0, 0, 0],
            [0, 0, 0, 0, 2, 2],
            [0, 0, 0, 0, 2, 0],
        ]
    )
    comps2 = segment_grid(grid2)
    fg2 = _fg(comps2)
    assert len(fg2) == 2
    # Same shape AND color at different position -> identical translation-invariant hash.
    assert fg2[0]["shape_hash"] == fg2[1]["shape_hash"]


def test_grid_state_hash_deterministic_and_input_flexible():
    a = _grid([[0, 1], [1, 0]])
    b = _grid([[0, 1], [1, 0]])
    c = _grid([[0, 1], [2, 0]])
    assert grid_state_hash(a) == grid_state_hash(b)
    assert grid_state_hash(a) != grid_state_hash(c)
    assert grid_state_hash([[0, 1], [1, 0]]) == grid_state_hash(a)  # lists accepted


def test_action_key_parsing():
    assert action_key("MOUSE(row=3, col=5)") == ("MOUSE", 3, 5)
    assert action_key("MOUSE(row=10, col=62)") == ("MOUSE", 10, 62)
    assert action_key("up") == ("UP", None, None)
    assert action_key("LEFT") == ("LEFT", None, None)
    assert action_key("") == ("", None, None)
    assert action_key("MOUSE") == ("MOUSE", None, None)


# ---------------------------------------------------------------------------
# ObjectTracker
# ---------------------------------------------------------------------------


def test_stable_ids_on_static_frame():
    tracker = ObjectTracker()
    grid = _grid(
        [
            [0, 0, 0, 0],
            [0, 3, 3, 0],
            [0, 3, 3, 0],
            [0, 0, 0, 0],
        ]
    )
    objs1, _ = tracker.update(grid, step=0, level=0)
    objs2, diff2 = tracker.update(grid, step=1, level=0)
    assert [o.track_id for o in objs1] == [o.track_id for o in objs2]
    assert diff2["appeared"] == []
    assert diff2["disappeared"] == []
    assert diff2["moved"] == []
    assert diff2["transformed"] == []
    assert objs2[0].appearances == 2


def test_moved_object_keeps_id():
    tracker = ObjectTracker()
    grid1 = _grid([[0, 0, 0, 0], [0, 7, 0, 0], [0, 0, 0, 0]])
    grid2 = _grid([[0, 0, 0, 0], [0, 0, 7, 0], [0, 0, 0, 0]])
    objs1, _ = tracker.update(grid1, step=0, level=0)
    dot1 = _fg(objs1)[0]
    objs2, diff2 = tracker.update(grid2, step=1, level=0)
    dot2 = _fg(objs2)[0]
    assert dot2.track_id == dot1.track_id
    assert diff2["appeared"] == []
    assert diff2["disappeared"] == []
    assert len(diff2["moved"]) == 1
    assert diff2["moved"][0]["id"] == dot1.track_id
    assert diff2["moved"][0]["from"] == (1.0, 1.0)
    assert diff2["moved"][0]["to"] == (1.0, 2.0)


def test_identical_objects_no_id_swap():
    tracker = ObjectTracker()
    grid1 = _grid([[0, 0, 0, 0, 0, 0, 0], [0, 4, 0, 0, 0, 4, 0], [0, 0, 0, 0, 0, 0, 0]])
    grid2 = _grid([[0, 0, 0, 0, 0, 0, 0], [0, 0, 4, 0, 0, 0, 4], [0, 0, 0, 0, 0, 0, 0]])
    objs1, _ = tracker.update(grid1, step=0, level=0)
    dots1 = sorted(_fg(objs1), key=lambda o: o.centroid[1])
    left_id, right_id = dots1[0].track_id, dots1[1].track_id
    objs2, diff2 = tracker.update(grid2, step=1, level=0)
    dots2 = sorted(_fg(objs2), key=lambda o: o.centroid[1])
    # Nearest-match: left dot moved to col 2, right dot to col 6 -- no swap.
    assert dots2[0].track_id == left_id
    assert dots2[1].track_id == right_id
    assert len(diff2["moved"]) == 2


def test_appeared_object():
    tracker = ObjectTracker()
    tracker.update(_grid([[0, 0], [0, 0]]), step=0, level=0)
    objs, diff = tracker.update(_grid([[0, 0], [0, 9]]), step=1, level=0)
    assert len(diff["appeared"]) == 1
    assert diff["appeared"][0] == _fg(objs)[0].track_id


def test_disappeared_object():
    tracker = ObjectTracker()
    objs1, _ = tracker.update(_grid([[0, 0], [0, 9]]), step=0, level=0)
    dot_id = _fg(objs1)[0].track_id
    objs2, diff2 = tracker.update(_grid([[0, 0], [0, 0]]), step=1, level=0)
    assert diff2["disappeared"] == [dot_id]
    assert _fg(objs2) == []


def test_color_change_in_place_keeps_id():
    tracker = ObjectTracker()
    grid1 = _grid([[0, 0, 0], [0, 3, 3], [0, 3, 3]])
    grid2 = _grid([[0, 0, 0], [0, 7, 7], [0, 7, 7]])
    objs1, _ = tracker.update(grid1, step=0, level=0)
    block1 = _fg(objs1)[0]
    objs2, diff2 = tracker.update(grid2, step=1, level=0)
    block2 = _fg(objs2)[0]
    assert block2.track_id == block1.track_id
    assert block2.value == 7
    assert len(diff2["transformed"]) == 1
    t = diff2["transformed"][0]
    assert t["id"] == block1.track_id and t["old_value"] == 3 and t["new_value"] == 7
    assert diff2["appeared"] == [] and diff2["disappeared"] == []


def test_shape_change_in_place_keeps_id():
    tracker = ObjectTracker()
    grid1 = _grid(
        [
            [0, 0, 0, 0],
            [0, 3, 3, 0],
            [0, 3, 3, 0],
            [0, 0, 0, 0],
        ]
    )
    grid2 = _grid(
        [
            [0, 0, 0, 0],
            [0, 3, 3, 3],
            [0, 3, 3, 3],
            [0, 3, 3, 3],
        ]
    )
    objs1, _ = tracker.update(grid1, step=0, level=0)
    block1 = _fg(objs1)[0]
    objs2, diff2 = tracker.update(grid2, step=1, level=0)
    block2 = _fg(objs2)[0]
    assert block2.track_id == block1.track_id
    assert block2.area == 9
    assert any(t["id"] == block1.track_id for t in diff2["transformed"])


def test_empty_grid_single_stable_component():
    tracker = ObjectTracker()
    grid = _grid([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    objs1, _ = tracker.update(grid, step=0, level=0)
    assert len(objs1) == 1
    for s in (1, 2):
        objs, diff = tracker.update(grid, step=s, level=0)
        assert len(objs) == 1
        assert objs[0].track_id == objs1[0].track_id
        assert diff["appeared"] == [] and diff["disappeared"] == []


def test_nested_objects_independent_ids():
    tracker = ObjectTracker()
    # Ring of 1s enclosing a 2-dot on an 8x8 zero grid.
    rows = [[0] * 8 for _ in range(8)]
    for r in range(2, 6):
        rows[r][2] = 1
        rows[r][5] = 1
    rows[2][3] = rows[2][4] = rows[5][3] = rows[5][4] = 1
    rows[3][3] = 2
    grid1 = _grid(rows)
    objs1, _ = tracker.update(grid1, step=0, level=0)
    fg1 = {o.value: o for o in _fg(objs1)}
    ring_id, dot_id = fg1[1].track_id, fg1[2].track_id
    # Move only the dot one cell right.
    rows2 = [list(r) for r in rows]
    rows2[3][3] = 0
    rows2[3][4] = 2
    objs2, diff2 = tracker.update(_grid(rows2), step=1, level=0)
    fg2 = {o.value: o for o in _fg(objs2)}
    assert fg2[1].track_id == ring_id  # ring untouched
    assert fg2[2].track_id == dot_id  # dot tracked through the move
    assert any(m["id"] == dot_id for m in diff2["moved"])
    assert not any(t["id"] == ring_id for t in diff2["transformed"])


def test_random_grid_stability():
    rng = random.Random(1234)
    tracker = ObjectTracker()
    for step in range(3):
        rows = [[rng.randint(0, 15) for _ in range(24)] for _ in range(24)]
        grid = _grid(rows)
        objs, diff = tracker.update(grid, step=step, level=0)
        ids = [o.track_id for o in objs]
        assert len(ids) == len(set(ids))  # unique ids per frame
        assert len(objs) == len(segment_grid(grid))  # every component tracked
        assert diff["step"] == step


def test_diff_schema_and_level_echo():
    tracker = ObjectTracker()
    _, diff = tracker.update(_grid([[0, 1], [1, 0]]), step=7, level=3)
    assert set(diff.keys()) == {"step", "level", "appeared", "disappeared", "moved", "transformed"}
    assert diff["step"] == 7 and diff["level"] == 3


def test_tracker_instances_isolated():
    t1 = ObjectTracker()
    t2 = ObjectTracker()
    t1.update(_grid([[0, 1], [0, 0]]), step=0, level=0)
    objs2, _ = t2.update(_grid([[0, 0], [0, 0]]), step=0, level=0)
    assert _fg(objs2) == []  # t2 never saw the dot


def test_flag_default_off_and_env_switch(monkeypatch):
    assert p_layer.is_enabled() is False  # default: zero-downside off
    monkeypatch.setenv("ARC_GOLD_P_LAYER", "1")
    try:
        importlib.reload(p_layer)
        assert p_layer.is_enabled() is True
    finally:
        monkeypatch.delenv("ARC_GOLD_P_LAYER", raising=False)
        importlib.reload(p_layer)
    assert p_layer.is_enabled() is False

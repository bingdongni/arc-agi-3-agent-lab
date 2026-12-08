"""Unit tests for the host-rendered observation digest (Governor rule 7)."""
from __future__ import annotations

import time

from inference.agent import observation_digest as od
from inference.utils.grid_utils import ARC_COLOR_CHARS
from inference.utils.segmentation import segment_layer


def _grid(rows: list[str]) -> list[list[int]]:
    return [[ARC_COLOR_CHARS.index(ch) for ch in row] for row in rows]


G0 = _grid(
    [
        "WWWWWWWW",
        "WBBWWWWW",
        "WBBWWYYW",
        "WWWWWYYW",
        "WWWWWWWW",
        "WWWWWWWW",
    ]
)
# B block moved right by 2, Y unchanged, a red pixel appeared bottom-left
G1 = _grid(
    [
        "WWWWWWWW",
        "WWWBBWWW",
        "WWWBBYYW",
        "WWWWWYYW",
        "WWWWWWWW",
        "RWWWWWWW",
    ]
)
# Y block shrank to 3 px (one cell turned W)
G2 = _grid(
    [
        "WWWWWWWW",
        "WWWBBWWW",
        "WWWBBYYW",
        "WWWWWYWW",
        "WWWWWWWW",
        "RWWWWWWW",
    ]
)


def test_component_ids_and_hashes_match_sandbox_segmentation():
    ours = od.components(G0)
    ref = segment_layer(G0, ARC_COLOR_CHARS)["nodes"]
    assert [o.id for o in ours] == [n["id"] for n in ref]
    assert [o.color for o in ours] == [n["color"] for n in ref]
    assert [o.pixels for o in ours] == [n["pixels"] for n in ref]
    assert [o.hash for o in ours] == [n["hash"] for n in ref]


def test_objects_table_lists_largest_first_and_marks_identical_shapes():
    lines = od.objects_table(G0)
    assert lines[0].startswith("Board 6x8: 3 objects")
    body = "\n".join(lines)
    assert "W 40" in body and "B 4" in body and "Y 4" in body
    # W background row comes first (largest)
    assert body.index(" W 40") < body.index(" B 4")
    # two identical 2x2 shapes but different colors -> different hashes -> no "identical shapes" line
    assert "identical shapes" not in body
    two_same = _grid(["BBWBB", "BBWBB", "WWWWW"])
    assert "identical shapes: 2x B4px" in "\n".join(od.objects_table(two_same))


def test_diff_digest_reports_moves_appearances_and_changes():
    d01 = od.diff_digest(G0, G1)
    assert d01.startswith("9 cells changed in r1-5 c0-4")
    assert "B#1(4px) moved (+0,+2) to r1-2 c3-4" in d01
    assert "R#" in d01 and "appeared at r5 c0" in d01
    d12 = od.diff_digest(G1, G2)
    assert d12.startswith("1 cells changed in r3-3 c6-6")
    assert "Y#2(4px) -> 3px r2-3 c5-6" in d12
    assert "W#0" not in d12  # background bookkeeping is noise
    assert od.diff_digest(G2, G2) == "no change"


def test_batch_digest_collapses_repeats_and_render_strip_roundtrip():
    frames = [G0, G1, G1, G1, G2]
    actions = ["RIGHT", "UP", "UP", "SPACE"]
    lines = od.batch_digest(frames, actions)
    assert lines[0].startswith("  RIGHT: 9 cells changed")
    assert lines[1] == "  UP x2: no change"
    assert lines[2].startswith("  SPACE: 1 cells changed")
    block = od.render_digest(current_grid=G2, batch_frames=frames, batch_actions=actions)
    assert block.startswith(od.DIGEST_BEGIN) and block.endswith(od.DIGEST_END)
    assert "Net effect of your last 4 action(s):" in block
    assert "Per-action transitions" in block and "Board 6x8" in block
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"turn 1\n{block}\ntail"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": f"turn 2\n{block}"},
    ]
    out = od.strip_digest_from_messages(msgs, keep_last=1)
    assert od.DIGEST_BEGIN not in out[1]["content"] and "removed]" in out[1]["content"]
    assert out[1]["content"].startswith("turn 1") and out[1]["content"].endswith("tail")
    assert od.DIGEST_BEGIN in out[3]["content"]
    assert msgs[1]["content"].count(od.DIGEST_BEGIN) == 1  # input untouched


def test_batch_digest_collapses_same_effect_runs_and_groups_identical_movers():
    # a 2x1 B piece and three 1px W markers all slide down by 1 per DOWN, three times
    def board(offset: int) -> list[list[int]]:
        rows = ["G" * 8 for _ in range(8)]
        rows = [list(r) for r in rows]
        rows[0 + offset][1] = "B"
        rows[1 + offset][1] = "B"
        for c in (3, 5, 7):
            rows[0 + offset][c] = "W"
        return _grid(["".join(r) for r in rows])

    frames = [board(0), board(1), board(2), board(3)]
    lines = od.batch_digest(frames, ["DOWN", "DOWN", "DOWN"])
    assert len(lines) == 1, lines
    line = lines[0]
    assert line.startswith("  DOWN x3: each step: ")
    assert "B#" in line and "(+1,+0)" in line
    # the three identical 1px W markers are one grouped mover, not three notes
    per_step = line.split(" (8 cells/step)")[0]
    assert per_step.count("W#") == 1 and "W#2,#3,#4(1px) (+1,+0)" in per_step
    assert "after the last one:" in line and "now" in line
    # a different effect breaks the run
    frames2 = frames + [frames[-1]]
    lines2 = od.batch_digest(frames2, ["DOWN", "DOWN", "DOWN", "DOWN"])
    assert len(lines2) == 2 and lines2[1] == "  DOWN: no change"


def test_render_digest_level_change_wording_and_speed_on_busy_board():
    block = od.render_digest(current_grid=G1, batch_frames=[G0, G1], batch_actions=["RIGHT"], level_changed=True)
    assert "level changed -- the board below is the NEW level" in block
    # 64x64 checkerboard-ish board with ~2000 components must stay cheap
    busy = [[(r * 7 + c * 3) % 16 if (r + c) % 2 else 0 for c in range(64)] for r in range(64)]
    busy2 = [row[:] for row in busy]
    busy2[10][10] = (busy2[10][10] + 1) % 16
    t0 = time.perf_counter()
    text = od.render_digest(current_grid=busy2, batch_frames=[busy, busy2], batch_actions=["SPACE"])
    assert time.perf_counter() - t0 < 1.5
    assert "more objects" in text or "tiny" in text

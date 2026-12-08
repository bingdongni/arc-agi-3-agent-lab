"""M-plane lossless frame archive tests (local, deterministic, zero GPU)."""
from __future__ import annotations

import json

import _stage_guard  # noqa: F401

from inference.agent import frame_archive


def test_archive_preserves_animation_order_and_final_marker(tmp_path):
    path = tmp_path / frame_archive.FRAME_ARCHIVE_FILENAME
    frames = [
        [[0, 1], [2, 3]],
        [[0, 1], [2, 4]],
        [[0, 1], [2, 5]],
    ]
    assert frame_archive.append_response_frames(
        path, frames, step=7, level=2, action="UP"
    ) == 3

    first = frame_archive.inspect_archived_frame(path, index=0)
    last = frame_archive.inspect_archived_frame(path, index=-1)
    assert first["found"] is True
    assert first["animation_index"] == 0
    assert first["animation_count"] == 3
    assert first["is_final"] is False
    assert last["animation_index"] == 2
    assert last["is_final"] is True
    assert last["step"] == 7
    assert last["level"] == 2
    assert last["action"] == "UP"


def test_archive_selects_by_step_and_animation_index(tmp_path):
    path = tmp_path / frame_archive.FRAME_ARCHIVE_FILENAME
    frame_archive.append_response_frames(path, [[[0]]], step=1, level=1, action="LEFT")
    frame_archive.append_response_frames(
        path,
        [[[1]], [[2]]],
        step=2,
        level=1,
        action="RIGHT",
    )
    found = frame_archive.inspect_archived_frame(path, step=2, animation_index=0)
    assert found["found"] is True
    assert found["action"] == "RIGHT"
    assert found["is_final"] is False
    assert found["ascii"]


def test_archive_is_permissive_of_corrupt_lines_and_missing_selection(tmp_path):
    path = tmp_path / frame_archive.FRAME_ARCHIVE_FILENAME
    path.write_text("not-json\n", encoding="utf-8")
    assert frame_archive.append_response_frames(path, [[[3]]], step=4, level=1, action="DOWN") == 1
    result = frame_archive.inspect_archived_frame(path, step=99)
    assert result["found"] is False
    assert result["count"] == 1


def test_archive_caps_frames_without_overwriting_prior_evidence(tmp_path, monkeypatch):
    path = tmp_path / frame_archive.FRAME_ARCHIVE_FILENAME
    monkeypatch.setattr(frame_archive, "_MAX_ARCHIVE_FRAMES", 2)
    assert frame_archive.append_response_frames(path, [[[1]], [[2]], [[3]]], step=1, level=1, action="UP") == 2
    assert frame_archive.append_response_frames(path, [[[4]]], step=2, level=1, action="DOWN") == 0
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [record["index"] for record in records] == [0, 1]

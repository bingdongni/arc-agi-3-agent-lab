from __future__ import annotations

import hashlib
import json

import pytest

from inference.scientist.replay import load_replay_run
from inference.scientist.tracking_eval import annotation_template, evaluate_tracking
from inference.scientist.types import stable_digest


def _grid(col: int) -> list[list[int]]:
    grid = [[0] * 6 for _ in range(4)]
    grid[2][col] = 1
    return grid


def _run(tmp_path):
    path = tmp_path / "game-a_p0_events.jsonl"
    rows = [
        {"type": "initial", "board": _grid(1), "level": 1, "action_num": 0},
        {
            "type": "action",
            "board": _grid(2),
            "level": 1,
            "action_num": 1,
            "action_name": "ACTION1",
            "action_data": {},
            "board_changed": True,
        },
    ]
    path.write_text("\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8")
    return load_replay_run(path), path


def _annotations(path, *, complete: bool = True, second_track: str = "player"):
    return {
        "annotation_status": "complete" if complete else "unlabeled",
        "source_events": [
            {
                "game_id": "game-a",
                "pass_index": 0,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        ],
        "frames": [
            {
                "game_id": "game-a",
                "pass_index": 0,
                "action_num": 0,
                "episode_id": "0",
                "grid_hash": stable_digest(_grid(1)),
                "objects": [{"track_id": "player", "cells": [[2, 1]]}],
            },
            {
                "game_id": "game-a",
                "pass_index": 0,
                "action_num": 1,
                "episode_id": "0",
                "grid_hash": stable_digest(_grid(2)),
                "objects": [{"track_id": second_track, "cells": [[2, 2]]}],
            },
        ],
    }


def test_tracking_f1_uses_bound_identity_links(tmp_path) -> None:
    run, events = _run(tmp_path)
    annotation_path = tmp_path / "labels.json"
    annotation_path.write_text("{}", encoding="utf-8")

    report = evaluate_tracking(
        [run],
        _annotations(events),
        annotation_source=annotation_path,
    )

    assert report["measured"] is True
    assert report["object_tracking_f1"] == 1.0
    assert report["segmentation"]["f1"] == 1.0
    assert report["by_game"]["game-a"]["f1"] == 1.0
    assert (
        report["identity_links"]["identity_accuracy_when_both_segments_matched"]
        == 1.0
    )


def test_incorrect_identity_link_scores_zero(tmp_path) -> None:
    run, events = _run(tmp_path)
    annotation_path = tmp_path / "labels.json"
    annotation_path.write_text("{}", encoding="utf-8")

    report = evaluate_tracking(
        [run],
        _annotations(events, second_track="different"),
        annotation_source=annotation_path,
    )

    assert report["object_tracking_f1"] == 0.0
    assert report["identity_links"]["false_positive"] == 1


def test_unlabeled_template_remains_unmeasured(tmp_path) -> None:
    run, _events = _run(tmp_path)
    annotation_path = tmp_path / "template.json"
    template = annotation_template([run])
    annotation_path.write_text(json.dumps(template), encoding="utf-8")

    report = evaluate_tracking(
        [run],
        template,
        annotation_source=annotation_path,
    )

    assert report["measured"] is False
    assert report["object_tracking_f1"] is None


def test_template_sampling_keeps_adjacent_frame_windows(tmp_path) -> None:
    run, _events = _run(tmp_path)
    template = annotation_template([run], max_frames_per_run=2)

    assert len(template["frames"]) == 2
    assert [item["action_num"] for item in template["frames"]] == [0, 1]
    assert template["sampling"]["method"] == "deterministic_changed_pair_windows"


def test_grid_or_source_hash_mismatch_fails_closed(tmp_path) -> None:
    run, events = _run(tmp_path)
    annotation_path = tmp_path / "labels.json"
    annotation_path.write_text("{}", encoding="utf-8")
    bad_grid = _annotations(events)
    bad_grid["frames"][0]["grid_hash"] = "wrong"
    with pytest.raises(ValueError, match="grid_hash mismatch"):
        evaluate_tracking([run], bad_grid, annotation_source=annotation_path)

    bad_source = _annotations(events)
    bad_source["source_events"][0]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="Source event hash mismatch"):
        evaluate_tracking([run], bad_source, annotation_source=annotation_path)

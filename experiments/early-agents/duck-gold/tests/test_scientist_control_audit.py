"""Tests for policy-independent Scientist control reachability audits."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "bundle" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))

from inference.scientist.control_audit import (
    control_audit_report,
    load_valid_action_registry,
)
from inference.scientist.replay import load_replay_run


def test_control_audit_is_explicitly_not_score_or_promotion_evidence(tmp_path):
    events = tmp_path / "tiny-game_p0_events.jsonl"
    rows = [
        {
            "type": "initial",
            "game_id": "tiny-game",
            "board": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
            "level": 1,
            "action_num": 0,
            "valid_actions": ["ACTION1"],
        },
        {
            "type": "action",
            "game_id": "tiny-game",
            "board": [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
            "level": 1,
            "action_num": 1,
            "action_name": "ACTION1",
            "action_data": {},
            "board_changed": True,
            "level_completed": False,
            "game_over": False,
            "run_complete": False,
            "reward": 0.0,
            "valid_actions": ["ACTION1"],
        },
    ]
    events.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    report = control_audit_report([load_replay_run(events)])

    assert report["report_kind"] == "scientist_counterfactual_control_audit"
    assert report["evidence_scope"] == "frozen_trajectory_reachability_only"
    assert report["policy_independent"]
    assert not report["promotion_eligible"]
    assert report["aggregate"]["opportunities"] == 1
    assert report["aggregate"]["eligible"] == 0
    assert report["aggregate"]["final_exact_programs"] >= 1
    assert report["aggregate"]["final_planning_programs"] == 0
    assert report["runs"][0]["final_exact_programs"][0][
        "certification_blockers"
    ]
    assert report["aggregate"]["errors"] == []


def test_legacy_stream_requires_an_explicit_hashed_action_registry(tmp_path):
    registry_stream = tmp_path / "registry-game_p0_events.jsonl"
    legacy_stream = tmp_path / "legacy" / "registry-game_p0_events.jsonl"
    legacy_stream.parent.mkdir()
    initial = {
        "type": "initial",
        "game_id": "registry-game",
        "board": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        "level": 1,
        "action_num": 0,
    }
    action = {
        "type": "action",
        "game_id": "registry-game",
        "board": [[0, 0, 0], [0, 0, 1], [0, 0, 0]],
        "level": 1,
        "action_num": 1,
        "action_name": "ACTION1",
        "action_data": {},
        "board_changed": True,
        "level_completed": False,
        "game_over": False,
        "run_complete": False,
        "reward": 0.0,
    }
    registry_initial = {**initial, "valid_actions": ["ACTION1", "ACTION2"]}
    registry_stream.write_text(
        json.dumps(registry_initial) + "\n" + json.dumps(action) + "\n",
        encoding="utf-8",
    )
    legacy_stream.write_text(
        json.dumps(initial) + "\n" + json.dumps(action) + "\n",
        encoding="utf-8",
    )
    legacy_run = load_replay_run(legacy_stream)
    without_registry = control_audit_report([legacy_run])
    assert without_registry["aggregate"]["opportunities"] == 0
    assert without_registry["aggregate"]["unmeasured_opportunities"] == 1

    registry, sources = load_valid_action_registry([registry_stream])
    with_registry = control_audit_report(
        [legacy_run],
        valid_action_registry=registry,
        valid_action_registry_sources=sources,
    )
    assert with_registry["aggregate"]["opportunities"] == 1
    assert with_registry["aggregate"]["unmeasured_opportunities"] == 0
    assert with_registry["aggregate"]["action_set_sources"] == {
        "external_game_binding": 1
    }
    assert with_registry["valid_action_registry_sources"][0]["source_sha256"]


def test_control_audit_records_prequential_exact_program_reachability(tmp_path):
    events = tmp_path / "moving-game_p0_events.jsonl"

    def board(col):
        grid = [[0] * 8 for _ in range(3)]
        grid[1][col] = 1
        return grid

    rows = [
        {
            "type": "initial",
            "game_id": "moving-game",
            "board": board(1),
            "level": 1,
            "action_num": 0,
            "valid_actions": ["ACTION1"],
        }
    ]
    for action_number in range(1, 5):
        rows.append(
            {
                "type": "action",
                "game_id": "moving-game",
                "board": board(action_number + 1),
                "level": 1,
                "action_num": action_number,
                "action_name": "ACTION1",
                "action_data": {},
                "board_changed": True,
                "level_completed": False,
                "game_over": False,
                "run_complete": False,
                "reward": 0.0,
                "valid_actions": ["ACTION1"],
            }
        )
    events.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    report = control_audit_report([load_replay_run(events)])
    reachability = report["aggregate"]["exact_program_reachability"]

    assert report["schema_version"] == 2
    assert reachability["programs_observed"] >= 1
    assert reachability["opportunities"] >= 1
    assert reachability["precondition_matches"] >= 1
    assert reachability["selectors_unique"] >= 1
    assert reachability["executable"] >= 1
    assert reachability["source_executable"] >= 1
    assert reachability["source_correct"] >= 1
    assert reachability["source_wrong"] == 0
    final_certified = [
        program
        for program in report["runs"][0]["final_exact_programs"]
        if program["certified"]
    ]
    assert final_certified
    assert final_certified[0]["reachability"] is not None

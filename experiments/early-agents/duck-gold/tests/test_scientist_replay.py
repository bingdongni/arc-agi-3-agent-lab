"""Tests for strict, policy-independent Scientist shadow replay."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "bundle" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))

from inference.scientist.replay import (
    _ece_from_bins,
    _merge_calibration_bins,
    discover_event_streams,
    expected_calibration_error,
    load_replay_run,
    replay_report,
    replay_shadow,
)


def _grid(col: int) -> list[list[int]]:
    grid = [[0] * 10 for _ in range(5)]
    grid[2][col] = 1
    return grid


def _write_run(
    tmp_path: Path,
    *,
    event_action: str = "ACTION4",
    benchmark_action: str = "ACTION4",
    corrupt_change_flag: bool = False,
) -> tuple[Path, Path]:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    events = artifacts / "game-a_p0_events.jsonl"
    rows = [
        {
            "type": "initial",
            "board": _grid(1),
            "level": 1,
            "action_num": 0,
            "score": 0,
        }
    ]
    for index, col in enumerate((2, 3, 4, 5, 6, 7), start=1):
        rows.append(
            {
                "type": "action",
                "board": _grid(col),
                "level": 1,
                "action_num": index,
                "action_name": event_action,
                "board_changed": False if corrupt_change_flag and index == 1 else True,
                "level_completed": False,
                "game_over": False,
                "run_complete": False,
                "reward": 0.0,
            }
        )
    events.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(
        json.dumps(
            {
                "game_runs": [
                    {
                        "game_id": "game-a",
                        "history": [
                            {
                                "action": {"id": benchmark_action, "data": {}},
                                "generated_tokens": 10,
                            }
                            for _ in range(6)
                        ],
                        "levels_completed": 0,
                        "final_score": 0.0,
                        "final_wallclock_seconds": 1.25,
                        "state": "gave_up",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return events, benchmark


def test_replay_is_prequential_policy_independent_and_not_promotion_evidence(tmp_path):
    events, benchmark = _write_run(tmp_path)
    run = load_replay_run(events, benchmark_path=benchmark)
    single = replay_shadow(run)

    assert single["policy_independent"] is True
    assert single["actions"] == 6
    assert single["transition_hooks"] == {
        "applicable": 6,
        "activated": 6,
        "rate": 1.0,
    }
    assert single["prequential_effect_model"]["predictions"] == 5
    assert single["prequential_effect_model"]["correct"] == 5
    assert single["exact_world_model"]["predictions"] == 3
    assert single["exact_world_model"]["correct"] == 3
    assert single["exact_world_model"]["accuracy"] == 1.0
    assert single["exact_world_model"]["scope"] == (
        "diagnostic_all_routes_including_cache_and_certification"
    )
    assert single["planning_world_model"]["scope"] == (
        "pre_action_planning_certified_structural_only"
    )
    assert single["planning_world_model"]["predictions"] == 0
    assert single["control_world_model"]["scope"] == (
        "pre_action_planning_certified_production_control_actions"
    )
    assert single["control_world_model"]["eligible_opportunities"] == 6
    assert single["control_world_model"]["excluded_opportunities"] == 0
    assert single["control_world_model"]["predictions"] == 0
    assert single["object_effect_table"]["opportunities"] == 6
    assert single["object_effect_table"]["predictions"] == 3
    assert single["object_effect_table"]["accuracy"] == 1.0
    assert single["certified_programs"] == 1
    assert single["planning_certified_programs"] == 1
    assert single["generated_tokens"] == 60
    assert single["decision_paths"]["measured"] is False

    report = replay_report([run])
    assert report["report_kind"] == "scientist_shadow_replay"
    assert report["promotion_eligible"] is False
    assert report["aggregate"]["object_tracking_f1"] is None
    assert report["aggregate"]["world_model_accuracy"] == 1.0
    assert report["aggregate"]["planning_world_model_predictions"] == 0
    assert report["aggregate"]["planning_world_model_accuracy"] is None
    assert report["aggregate"]["control_world_model_opportunities"] == 6
    assert report["aggregate"]["control_world_model_predictions"] == 0
    assert report["aggregate"]["control_world_model_accuracy"] is None
    assert report["aggregate"]["object_effect_predictions"] == 3
    assert report["aggregate"]["object_effect_accuracy"] == 1.0


def test_control_world_model_excludes_parameterized_mouse_actions(tmp_path):
    events, benchmark = _write_run(
        tmp_path, event_action="ACTION6", benchmark_action="ACTION6"
    )
    single = replay_shadow(load_replay_run(events, benchmark_path=benchmark))

    assert single["control_world_model"]["eligible_opportunities"] == 0
    assert single["control_world_model"]["excluded_opportunities"] == 6
    assert single["control_world_model"]["predictions"] == 0
    assert single["control_world_model"]["coverage"] is None
    assert single["control_world_model"]["overall_coverage"] == 0.0

    aggregate = replay_report([load_replay_run(events, benchmark_path=benchmark)])["aggregate"]
    assert aggregate["control_world_model_opportunities"] == 0
    assert aggregate["control_world_model_coverage"] is None
    assert aggregate["control_world_model_overall_coverage"] == 0.0


def test_replay_detects_metadata_disagreement_without_inventing_a_score(tmp_path):
    events, benchmark = _write_run(tmp_path, corrupt_change_flag=True)
    report = replay_shadow(load_replay_run(events, benchmark_path=benchmark))
    assert report["board_changed_agreement"]["matches"] == 5
    assert report["score"] == 0.0


def test_replay_fails_closed_on_action_alignment_error(tmp_path):
    events, benchmark = _write_run(
        tmp_path, event_action="ACTION4", benchmark_action="ACTION3"
    )
    with pytest.raises(ValueError, match="action mismatch"):
        load_replay_run(events, benchmark_path=benchmark)


def test_discovery_and_ece_are_deterministic(tmp_path):
    events, _benchmark = _write_run(tmp_path)
    assert discover_event_streams([tmp_path]) == (events.resolve(),)
    assert expected_calibration_error([(0.8, True), (0.2, False)]) == pytest.approx(0.2)
    assert expected_calibration_error([]) is None


def test_replay_exact_confidence_is_separate_and_diagnostics_are_auditable(tmp_path):
    events, benchmark = _write_run(tmp_path)
    report = replay_shadow(load_replay_run(events, benchmark_path=benchmark))

    exact = report["exact_world_model"]
    assert exact["ece"] > 0.0
    assert sum(item["count"] for item in exact["calibration_bins"]) == exact["predictions"]
    assert exact["by_route"]["structural_dsl"]["predictions"] == exact["predictions"]
    assert exact["by_route"]["structural_dsl"]["accuracy"] == 1.0
    action = report["diagnostics"]["by_action"]["ACTION4"]
    effect = report["diagnostics"]["by_actual_effect"]["translate"]
    assert action["opportunities"] == 6
    assert action["exact_predictions"] == 3
    assert action == effect

    aggregate_route = replay_report([load_replay_run(events, benchmark_path=benchmark)])["aggregate"]["world_model_by_route"]["structural_dsl"]
    assert aggregate_route["predictions"] == exact["predictions"]
    assert aggregate_route["ece"] == exact["by_route"]["structural_dsl"]["ece"]


def test_calibration_bins_merge_to_global_ece():
    merged = _merge_calibration_bins(
        [
            [{"bin": 2, "count": 1, "confidence_sum": 0.2, "correct": 0}],
            [{"bin": 8, "count": 1, "confidence_sum": 0.8, "correct": 1}],
        ]
    )
    assert _ece_from_bins(merged) == pytest.approx(0.2)

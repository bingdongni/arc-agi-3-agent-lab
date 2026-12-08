import json
from pathlib import Path

import pytest

from inference.scientist.paired_policy import (
    benchmark_trial_metrics,
    build_paired_metrics,
)
from inference.tools.scientist_pair import _parse_env


def _registry(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "report_kind": "empirical_mechanism_family_registry",
                "assignments": {"g-1": "f1"},
            }
        ),
        encoding="utf-8",
    )
    return path


def _run(path: Path, score: float) -> Path:
    path.mkdir(parents=True)
    (path / "benchmark.json").write_text(
        json.dumps(
            {
                "n_passes": 1,
                "game_runs": [
                    {
                        "game_id": "g-1",
                        "state": "won",
                        "history": [
                            {"action": {"id": "ACTION1"}, "generated_tokens": 4}
                        ],
                        "final_generated_tokens": 1,
                        "final_score": score,
                        "final_wallclock_seconds": 2.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    transcripts = path / "transcripts"
    transcripts.mkdir()
    (transcripts / "g-1_p0.txt").write_text(
        "[TOOL CALL: python]\n[TOOL RESULT: python]\n{'ok': True}\n",
        encoding="utf-8",
    )
    return path


def test_real_benchmark_metrics_bind_replay_and_tool_evidence(tmp_path: Path) -> None:
    run = _run(tmp_path / "candidate", 1.5)
    rows = benchmark_trial_metrics(
        run,
        variant="candidate",
        seed=7,
        family_assignments={"g-1": "f1"},
        replay_report={
            "runs": [
                {
                    "game_id": "g-1",
                    "pass_index": 0,
                    "transition_hooks": {"applicable": 4, "activated": 4},
                    "structured_outputs": {"total": 4, "valid": 4},
                    "control_world_model": {
                        "metric": "exact_next_grid",
                        "eligible_opportunities": 4,
                        "predictions": 3,
                        "correct": 3,
                        "ece": 0.02,
                    },
                }
            ]
        },
        tracking_report={"object_tracking_f1": 0.97},
    )
    assert rows == [
        {
            "variant": "candidate",
            "game_id": "g-1",
            "mechanism_family": "f1",
            "seed": "7",
            "score": 1.5,
            "generated_tokens": 5,
            "invalid_actions": 0,
            "actions": 1,
            "runtime_seconds": 2.5,
            "schema_valid": True,
            "unhandled_errors": 0,
            "timed_out": False,
            "tool_calls": 1,
            "successful_tool_calls": 1,
            "object_tracking_f1": 0.97,
            "applicable_paths": 4,
            "activated_paths": 4,
            "structured_outputs": 4,
            "valid_structured_outputs": 4,
            "world_model_predictions": 3,
            "world_model_opportunities": 4,
            "correct_world_model_predictions": 3,
            "world_model_ece": 0.02,
            "world_model_metric": "exact_next_grid",
        }
    ]


def test_paired_metrics_reject_missing_policy_arm(tmp_path: Path) -> None:
    registry = _registry(tmp_path / "families.json")
    baseline = _run(tmp_path / "duck", 1.0)
    candidate = _run(tmp_path / "candidate", 1.5)
    report = build_paired_metrics(
        [(0, baseline, candidate)], family_registry=registry
    )
    assert report["paired_trials"] == 1
    (candidate / "benchmark.json").write_text(
        json.dumps({"n_passes": 1, "game_runs": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-empty"):
        build_paired_metrics([(0, baseline, candidate)], family_registry=registry)


def test_seed_directories_must_be_single_pass(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", 1.0)
    payload = json.loads((run / "benchmark.json").read_text(encoding="utf-8"))
    payload["n_passes"] = 2
    (run / "benchmark.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one pass"):
        benchmark_trial_metrics(
            run,
            variant="duck",
            seed=0,
            family_assignments={"g-1": "f1"},
        )


def test_paired_runner_rejects_credentials_and_frozen_setting_overrides() -> None:
    with pytest.raises(ValueError, match="Credential-like"):
        _parse_env(["MY_SECRET=value"])
    with pytest.raises(ValueError, match="Frozen"):
        _parse_env(["LOCAL_ANALYZER_TEMPERATURE=0.5"])

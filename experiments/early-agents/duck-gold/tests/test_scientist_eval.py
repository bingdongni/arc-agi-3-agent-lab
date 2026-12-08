"""Tests for mechanism-family statistics and conservative promotion gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "bundle" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))

from inference.tools.scientist_eval import (
    PromotionThresholds,
    TrialMetric,
    cluster_bootstrap_ci,
    cvar,
    evaluate_promotion,
    family_folds,
    load_family_registry,
    load_metrics,
    validate_trial_family_assignments,
)


def _trial(variant: str, family: str, index: int, score: float) -> TrialMetric:
    candidate = variant == "candidate"
    return TrialMetric(
        variant=variant,
        game_id=f"game-{family}",
        mechanism_family=family,
        seed=str(index),
        score=score,
        generated_tokens=50 if candidate else 100,
        invalid_actions=2 if candidate else 4,
        applicable_paths=100 if candidate else None,
        activated_paths=99 if candidate else None,
        structured_outputs=10 if candidate else None,
        valid_structured_outputs=10 if candidate else None,
        tool_calls=200 if candidate else None,
        successful_tool_calls=199 if candidate else None,
        object_tracking_f1=0.96 if candidate else None,
        world_model_predictions=100 if candidate else None,
        world_model_opportunities=100 if candidate else None,
        correct_world_model_predictions=95 if candidate else None,
        world_model_ece=0.04 if candidate else None,
        world_model_metric="exact_next_grid" if candidate else None,
    )


def _passing_trials(family_count: int = 5) -> list[TrialMetric]:
    trials: list[TrialMetric] = []
    for index in range(family_count):
        family = f"family-{index}"
        trials.extend(
            (
                _trial("duck", family, index, 1.0),
                _trial("candidate", family, index, 1.5),
            )
        )
    return trials


def test_cvar_and_family_folds_are_deterministic():
    assert cvar([5, 1, 3, 2, 4], tail=0.20) == 1
    assert cvar([5, 1, 3, 2, 4], tail=0.40) == 1.5
    assert family_folds(["z", "a", "m", "a"], folds=2) == {
        "a": 0,
        "m": 1,
        "z": 0,
    }


def test_cluster_bootstrap_is_mechanism_family_clustered():
    trials = _passing_trials()
    pairs = [(trials[index], trials[index + 1]) for index in range(0, len(trials), 2)]
    low, high = cluster_bootstrap_ci(pairs, samples=200, seed=7)
    assert low == pytest.approx(0.5)
    assert high == pytest.approx(0.5)


def test_full_promotion_requires_and_passes_all_declared_gates():
    report = evaluate_promotion(
        _passing_trials(),
        baseline="duck",
        candidate="candidate",
        thresholds=PromotionThresholds(bootstrap_samples=200),
    )
    assert report["promote"]
    assert report["winning_folds"] == 5
    assert report["cluster_bootstrap_90_ci"] == pytest.approx([0.5, 0.5])
    assert report["cluster_bootstrap_95_ci"] == pytest.approx([0.5, 0.5])
    assert all(report["gates"].values())
    assert report["module_metrics"]["tool_success_rate"] == pytest.approx(0.995)


def test_fewer_than_five_mechanism_families_cannot_pass_fold_gate():
    report = evaluate_promotion(
        _passing_trials(4),
        baseline="duck",
        candidate="candidate",
        thresholds=PromotionThresholds(bootstrap_samples=100),
    )
    assert not report["gates"]["fold_coverage"]
    assert not report["gates"]["winning_folds"]
    assert not report["promote"]


def test_unmeasured_module_metrics_fail_closed():
    trials = [
        TrialMetric(
            variant=item.variant,
            game_id=item.game_id,
            mechanism_family=item.mechanism_family,
            seed=item.seed,
            score=item.score,
            generated_tokens=item.generated_tokens,
            invalid_actions=item.invalid_actions,
        )
        for item in _passing_trials()
    ]
    report = evaluate_promotion(
        trials,
        baseline="duck",
        candidate="candidate",
        thresholds=PromotionThresholds(bootstrap_samples=100),
    )
    assert not report["gates"]["module_metrics_measured"]
    assert not report["promote"]


def test_sparse_or_non_exact_world_model_predictions_fail_closed():
    trials = _passing_trials()
    for index in range(1, len(trials), 2):
        candidate = trials[index]
        trials[index] = TrialMetric(
            **{
                **candidate.__dict__,
                "world_model_opportunities": 1000,
                "world_model_metric": "effect_class_only",
            }
        )
    report = evaluate_promotion(
        trials,
        baseline="duck",
        candidate="candidate",
        thresholds=PromotionThresholds(bootstrap_samples=100),
    )
    assert not report["gates"]["world_model_coverage"]
    assert not report["gates"]["world_model_metric"]
    assert not report["promote"]


def test_missing_pair_and_engineering_failure_are_reported():
    with pytest.raises(ValueError, match="Paired trials differ"):
        evaluate_promotion(
            _passing_trials()[:-1],
            baseline="duck",
            candidate="candidate",
            thresholds=PromotionThresholds(bootstrap_samples=10),
        )

    trials = _passing_trials()
    failed = trials[1]
    trials[1] = TrialMetric(**{**failed.__dict__, "schema_valid": False})
    report = evaluate_promotion(
        trials,
        baseline="duck",
        candidate="candidate",
        thresholds=PromotionThresholds(bootstrap_samples=100),
    )
    assert not report["gates"]["engineering"]
    assert failed.game_id in report["failed_games"]
    assert not report["promote"]


def test_metric_loader_rejects_nonfinite_scores_and_invalid_rates(tmp_path):
    bad_score = tmp_path / "bad-score.json"
    bad_score.write_text(
        json.dumps(
            [{"variant": "v", "game_id": "g", "mechanism_family": "f", "seed": "0", "score": "NaN"}]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        load_metrics(bad_score)

    trials = _passing_trials()
    candidate = trials[1]
    trials[1] = TrialMetric(**{**candidate.__dict__, "activated_paths": 101})
    with pytest.raises(ValueError, match="cannot exceed"):
        evaluate_promotion(
            trials,
            baseline="duck",
            candidate="candidate",
            thresholds=PromotionThresholds(bootstrap_samples=10),
        )


def test_bound_family_registry_rejects_self_declared_trial_labels(tmp_path):
    registry_path = tmp_path / "families.json"
    assignments = {f"game-family-{index}": f"family-{index}" for index in range(5)}
    registry_path.write_text(
        json.dumps(
            {
                "report_kind": "empirical_mechanism_family_registry",
                "family_count": 5,
                "minimum_family_size": 1,
                "source_manifest": {"hidden_data_used": False, "sha256": "a" * 64},
                "assignments": assignments,
                "families": [
                    {"family_id": f"family-{index}"} for index in range(5)
                ],
            }
        ),
        encoding="utf-8",
    )
    registry = load_family_registry(registry_path)
    trials = _passing_trials()
    validate_trial_family_assignments(trials, registry)
    bad = list(trials)
    bad[1] = TrialMetric(**{**bad[1].__dict__, "mechanism_family": "invented"})

    with pytest.raises(ValueError, match="bound registry"):
        validate_trial_family_assignments(bad, registry)

from __future__ import annotations

import json
from collections import Counter

import pytest

from inference.scientist.mechanism_families import (
    build_family_registry,
    deterministic_k_medoids,
    effect_profiles,
    jensen_shannon_distance,
)


def _report() -> dict:
    effects = [
        {"no_change": 10},
        {"translate": 10},
        {"recolor": 10},
        {"spawn": 10},
        {"despawn": 10},
        {"mixed": 10},
    ]
    return {
        "runs": [
            {
                "game_id": f"game-{index}",
                "effect_counts": counts,
                "source_sha256": f"hash-{index}",
            }
            for index, counts in enumerate(effects)
        ]
    }


def test_effect_profiles_and_js_distance_are_deterministic() -> None:
    profiles = effect_profiles(_report())
    assert sum(profiles["game-0"]) == pytest.approx(1.0)
    assert jensen_shannon_distance(profiles["game-0"], profiles["game-0"]) == 0.0
    assert jensen_shannon_distance(profiles["game-0"], profiles["game-1"]) == pytest.approx(1.0)
    first = deterministic_k_medoids(profiles, families=5)
    second = deterministic_k_medoids(dict(reversed(list(profiles.items()))), families=5)
    assert first == second
    assert len(set(first[1].values())) == 5


def test_registry_binds_manifest_and_never_claims_promotion(tmp_path) -> None:
    report_path = tmp_path / "replay.json"
    report = _report()
    report_path.write_text(json.dumps(report), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "hidden_data_used": False,
                "policy": "coverage",
                "runs": [
                    {"game_id": item["game_id"], "events_sha256": item["source_sha256"]}
                    for item in report["runs"]
                ],
            }
        ),
        encoding="utf-8",
    )

    registry = build_family_registry(
        report,
        source_report=report_path,
        source_manifest=manifest_path,
        families=5,
    )

    assert registry["family_count"] == 5
    assert registry["game_count"] == 6
    assert registry["promotion_evidence"] is False
    assert registry["source_manifest"]["hidden_data_used"] is False
    assert set(registry["assignments"]) == {f"game-{index}" for index in range(6)}


def test_registry_rejects_manifest_hash_mismatch(tmp_path) -> None:
    report_path = tmp_path / "replay.json"
    report = _report()
    report_path.write_text(json.dumps(report), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "runs": [
                    {"game_id": item["game_id"], "events_sha256": "wrong"}
                    for item in report["runs"]
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="hashes"):
        build_family_registry(
            report,
            source_report=report_path,
            source_manifest=manifest_path,
            families=5,
        )


def test_minimum_family_size_prevents_single_game_strata() -> None:
    report = {
        "runs": [
            {
                "game_id": f"game-{index:02d}",
                "effect_counts": {
                    "no_change": 1 + (index % 3),
                    "mixed": 1 + ((index * 7) % 5),
                    "translate": 1 + ((index * 11) % 4),
                },
            }
            for index in range(15)
        ]
    }
    profiles = effect_profiles(report)

    _, assignments = deterministic_k_medoids(
        profiles,
        families=5,
        minimum_family_size=3,
    )

    sizes = Counter(assignments.values())
    assert len(sizes) == 5
    assert min(sizes.values()) >= 3

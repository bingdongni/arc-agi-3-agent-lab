"""Cumulative ARC Prize release preflight tests."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaggle_preflight import (
    EXPECTED_COMPUTE_CAPABILITY,
    EXPECTED_GPU_NAME,
    create_gpu_attestation,
    run_preflight,
    sha256_file,
    write_release_manifest,
    write_wheelhouse_lock,
)


OFFICIAL_WHEELS = ROOT.parent / "arc-prize-2026-arc-agi-3" / "arc_agi_3_wheels"


def _notebook_dir(path: Path) -> Path:
    path.mkdir()
    code = """import time
from datetime import datetime
NOTEBOOK_START_EPOCH = time.time()
SOFT_RUNTIME_LIMIT_S = 29_700.0
SOFT_DEADLINE_EPOCH = NOTEBOOK_START_EPOCH + SOFT_RUNTIME_LIMIT_S
requirement = 'arc-agi==0.9.8'
gateway = 'http://gateway:8001/'
declared_runtime_s = float(getattr(target, 'max_runtime_s', 0.0) or SOFT_RUNTIME_LIMIT_S)
target.max_runtime_s = min(declared_runtime_s, SOFT_RUNTIME_LIMIT_S)
soft_end = datetime.fromtimestamp(SOFT_DEADLINE_EPOCH)
print('ARC_ASSET_ATTESTATION=')
"""
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"accelerator": "NvidiaRtxPro6000"},
        "cells": [
            {
                "id": "cell-0",
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [code],
            }
        ],
    }
    notebook_name = "candidate.ipynb"
    (path / notebook_name).write_text(json.dumps(notebook), encoding="utf-8")
    metadata = {
        "id": "owner/candidate",
        "title": "candidate",
        "code_file": notebook_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "owner/source",
            "owner/wheelhouse",
            "owner/model",
        ],
        "competition_sources": ["arc-prize-2026-arc-agi-3"],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaRtxPro6000",
    }
    (path / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


def _bundle(path: Path) -> Path:
    path.mkdir()
    setup = """--no-index requirements.lock
--query-gpu=name,compute_cap
compute_capabilities == ['12.0']
ARC_GPU_ATTESTATION=
"""
    (path / "setup_commands.json").write_text(json.dumps([setup]), encoding="utf-8")
    (path / "deploy_target.pkl").write_bytes(pickle.dumps(SimpleNamespace(max_runtime_s=29_700.0)))
    (path / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    write_wheelhouse_lock(path, OFFICIAL_WHEELS)
    write_release_manifest(path)
    return path


def _family_registry(path: Path) -> Path:
    assignments = {
        f"game-{family}-{index}": f"family-{family}"
        for family in range(5)
        for index in range(3)
    }
    payload = {
        "schema_version": 1,
        "report_kind": "empirical_mechanism_family_registry",
        "family_count": 5,
        "minimum_family_size": 3,
        "source_manifest": {"hidden_data_used": False, "sha256": "a" * 64},
        "assignments": assignments,
        "families": [
            {"family_id": f"family-{family}"} for family in range(5)
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _promotion(
    path: Path, notebook_dir: Path, metrics: Path, family_registry: Path
) -> Path:
    registry = json.loads(family_registry.read_text(encoding="utf-8"))
    payload = {
        "schema_version": 1,
        "report_kind": "paired_policy_promotion",
        "baseline": "duck",
        "candidate": "candidate",
        "thresholds": {
            "minimum_mean_delta": 0.50,
            "minimum_lcb90": 0.20,
            "folds": 5,
            "require_module_gates": True,
        },
        "mean_delta": 0.55,
        "cluster_bootstrap_90_ci": [0.21, 0.80],
        "paired_trials": 25,
        "mechanism_families": 5,
        "gates": {"engineering": True, "module_metrics_measured": True},
        "promote": True,
        "metadata": {
            "metrics_sha256": sha256_file(metrics),
            "candidate_variant": "candidate",
            "candidate_kernel_id": "owner/candidate",
            "candidate_notebook_sha256": sha256_file(
                notebook_dir / "candidate.ipynb"
            ),
            "family_registry_sha256": sha256_file(family_registry),
        },
        "family_registry": {
            "report_kind": registry["report_kind"],
            "family_count": registry["family_count"],
            "minimum_family_size": registry["minimum_family_size"],
            "source_manifest_sha256": registry["source_manifest"]["sha256"],
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _preregistration(path: Path, notebook_dir: Path) -> Path:
    notebook = notebook_dir / "candidate.ipynb"
    payload = {
        "schema_version": 1,
        "experiment": "cgit_v2",
        "unique_change": "typed transfer gate only",
        "expected_direction": "positive",
        "failure_explanation": "no mechanism transfer",
        "stop_condition": "stop after the registered A/B",
        "metadata": {"notebook_sha256": sha256_file(notebook)},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _runtime_evidence(tmp_path: Path, notebook_dir: Path) -> tuple[Path, Path]:
    runtime_log = tmp_path / "runtime.log"
    marker = {
        "gpu_name": EXPECTED_GPU_NAME,
        "compute_capability": EXPECTED_COMPUTE_CAPABILITY,
        "gpu_count": 1,
    }
    asset_marker = {
        "schema_version": 1,
        "assets": [
            {
                "reference": reference,
                "file_count": 2,
                "total_bytes": 123,
                "layout_sha256": "1" * 64,
                "critical_files": [
                    {"path": filename, "size": 123, "sha256": "2" * 64}
                ],
            }
            for reference, filename in (
                ("owner/wheelhouse", "vllm.whl"),
                ("owner/model", "config.json"),
            )
        ],
    }
    runtime_log.write_text(
        "ARC_GPU_ATTESTATION="
        + json.dumps(marker)
        + "\nARC_ASSET_ATTESTATION="
        + json.dumps(asset_marker)
        + "\n",
        encoding="utf-8",
    )
    attestation = tmp_path / "gpu-attestation.json"
    create_gpu_attestation(
        notebook_dir=notebook_dir,
        runtime_log=runtime_log,
        kernel_id="owner/candidate",
        output=attestation,
    )
    return runtime_log, attestation


def _inputs(tmp_path: Path) -> dict[str, Path]:
    notebook_dir = _notebook_dir(tmp_path / "notebook")
    metrics = tmp_path / "paired-metrics.json"
    metrics.write_text(json.dumps({"trials": []}), encoding="utf-8")
    family_registry = _family_registry(tmp_path / "families.json")
    return {
        "notebook_dir": notebook_dir,
        "bundle_dir": _bundle(tmp_path / "bundle"),
        "competition_wheels_dir": OFFICIAL_WHEELS,
        "promotion_report": _promotion(
            tmp_path / "promotion.json", notebook_dir, metrics, family_registry
        ),
        "promotion_metrics": metrics,
        "family_registry": family_registry,
        "preregistration": _preregistration(tmp_path / "prereg.json", notebook_dir),
    }


def test_preflight_stages_are_cumulative_and_pass_with_bound_evidence(tmp_path):
    inputs = _inputs(tmp_path)
    build = run_preflight(stage="build", **inputs)
    assert build.passed, [item for item in build.checks if not item.ok]

    upload = run_preflight(stage="upload", **inputs)
    assert upload.passed, [item for item in upload.checks if not item.ok]

    runtime_log, attestation = _runtime_evidence(tmp_path, inputs["notebook_dir"])
    post = run_preflight(
        stage="post-upload",
        **inputs,
        runtime_log=runtime_log,
        gpu_attestation=attestation,
    )
    assert post.passed, [item for item in post.checks if not item.ok]

    submission = tmp_path / "submission.parquet"
    pd.DataFrame(
        [("game-a_0", "game-a", False, 0.25), ("game-a_1", "game-a", True, 1.0)],
        columns=["row_id", "game_id", "end_of_game", "score"],
    ).to_parquet(submission, index=False)
    submit = run_preflight(
        stage="submit",
        **inputs,
        runtime_log=runtime_log,
        gpu_attestation=attestation,
        submission=submission,
    )
    assert submit.passed, [item for item in submit.checks if not item.ok]


def test_preflight_rejects_manifest_tamper_missing_upload_evidence_and_placeholder(tmp_path):
    inputs = _inputs(tmp_path)
    no_evidence = run_preflight(
        stage="upload",
        notebook_dir=inputs["notebook_dir"],
        bundle_dir=inputs["bundle_dir"],
        competition_wheels_dir=inputs["competition_wheels_dir"],
    )
    assert not no_evidence.passed
    assert {item.name for item in no_evidence.checks if not item.ok} >= {
        "promotion_report.exists",
        "preregistration.exists",
    }

    (inputs["bundle_dir"] / "source.py").write_text("VALUE = 2\n", encoding="utf-8")
    tampered = run_preflight(stage="build", **inputs)
    assert not tampered.passed
    assert any(item.name == "manifest.hashes" and not item.ok for item in tampered.checks)
    write_release_manifest(inputs["bundle_dir"])

    runtime_log, attestation = _runtime_evidence(tmp_path, inputs["notebook_dir"])
    placeholder = tmp_path / "submission.parquet"
    pd.DataFrame(
        [("1_0", "1", True, 1)],
        columns=["row_id", "game_id", "end_of_game", "score"],
    ).to_parquet(placeholder, index=False)
    report = run_preflight(
        stage="submit",
        **inputs,
        runtime_log=runtime_log,
        gpu_attestation=attestation,
        submission=placeholder,
    )
    assert not report.passed
    assert any(item.name == "submission.not_placeholder" and not item.ok for item in report.checks)


def test_promotion_validation_fails_closed_on_malformed_numbers_and_binding(tmp_path):
    inputs = _inputs(tmp_path)
    promotion = json.loads(inputs["promotion_report"].read_text(encoding="utf-8"))
    promotion["thresholds"]["minimum_mean_delta"] = "not-a-number"
    promotion["mean_delta"] = {"invalid": True}
    promotion["metadata"]["candidate_notebook_sha256"] = "wrong"
    inputs["promotion_report"].write_text(json.dumps(promotion), encoding="utf-8")

    report = run_preflight(stage="upload", **inputs)
    assert not report.passed
    failures = {item.name for item in report.checks if not item.ok}
    assert {
        "promotion_report.final_thresholds",
        "promotion_report.effect",
        "promotion_report.artifact_binding",
    } <= failures

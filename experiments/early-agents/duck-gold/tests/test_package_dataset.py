"""Recoverable source-dataset staging tests."""

from __future__ import annotations

import json
import pickle
import pickletools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import package_dataset
from kaggle_preflight import release_manifest


OFFICIAL_WHEELS = ROOT.parent / "arc-prize-2026-arc-agi-3" / "arc_agi_3_wheels"


def _bundle(path: Path) -> Path:
    path.mkdir(parents=True)
    setup = (
        "--no-index requirements.lock\n"
        + package_dataset._OLD_GPU_CHECK
        + "\n"
        + package_dataset._OLD_GPU_SUCCESS
    )
    (path / "setup_commands.json").write_text(json.dumps([setup]), encoding="utf-8")
    (path / "deploy_target.pkl").write_bytes(pickle.dumps(SimpleNamespace(max_runtime_s=32_400.0)))
    (path / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    cache = path / "src" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "source.pyc").write_bytes(b"cache")
    pytest_cache = path / ".pytest_cache"
    pytest_cache.mkdir()
    (pytest_cache / "README.md").write_text("cache", encoding="utf-8")
    return path


def _pickled_runtime(path: Path) -> float | None:
    operations = list(pickletools.genops(path.read_bytes()))
    for index, (opcode, argument, _position) in enumerate(operations):
        if opcode.name.endswith("UNICODE") and argument == "max_runtime_s":
            for next_opcode, next_argument, _ in operations[index + 1:index + 5]:
                if next_opcode.name == "BINFLOAT":
                    return float(next_argument)
    return None


def test_package_builds_validated_cache_free_stage_and_clamps_runtime(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    stage = tmp_path / "dataset-stage"
    stage.mkdir()
    (stage / "source.py").write_text("stale\n", encoding="utf-8")
    (stage / "dataset-metadata.json").write_text("{}", encoding="utf-8")

    result = package_dataset.package(
        bundle=bundle,
        stage=stage,
        competition_wheels=OFFICIAL_WHEELS,
        root=tmp_path,
    )

    assert result == stage.resolve()
    assert (stage / "source.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not list(stage.rglob("*.pyc"))
    assert not list(stage.rglob("__pycache__"))
    assert not (stage / ".pytest_cache").exists()
    commands = json.loads((stage / "setup_commands.json").read_text(encoding="utf-8"))
    assert "ARC_GPU_ATTESTATION=" in commands[0]
    assert "--query-gpu=name,compute_cap" in commands[0]
    assert _pickled_runtime(stage / "deploy_target.pkl") == 29_700.0
    manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"] == release_manifest(stage)


def test_package_refuses_to_delete_stage_only_files(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    stage = tmp_path / "dataset-stage"
    stage.mkdir()
    unique = stage / "user-only.txt"
    unique.write_text("keep me", encoding="utf-8")

    with pytest.raises(RuntimeError, match="not derived from the bundle"):
        package_dataset.package(
            bundle=bundle,
            stage=stage,
            competition_wheels=OFFICIAL_WHEELS,
            root=tmp_path,
        )
    assert unique.read_text(encoding="utf-8") == "keep me"

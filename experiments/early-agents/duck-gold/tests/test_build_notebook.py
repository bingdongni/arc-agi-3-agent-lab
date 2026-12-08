"""Safety-critical notebook build transformations."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_notebook


def test_scientist_notebook_is_pinned_clean_and_time_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(build_notebook, "OUT_DIR", tmp_path / "notebook")
    variant = "v18-scientist-shadow"
    build_notebook.build(variant, build_notebook.VARIANTS[variant])
    output_dir = tmp_path / f"notebook-{variant}"
    notebook_path = output_dir / f"arc3-duck-gold-{variant}.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    metadata = json.loads((output_dir / "kernel-metadata.json").read_text(encoding="utf-8"))

    assert metadata["machine_shape"] == "NvidiaRtxPro6000"
    assert metadata["enable_gpu"] is True
    assert metadata["enable_tpu"] is False
    assert metadata["enable_internet"] is False
    assert notebook["metadata"]["accelerator"] == "NvidiaRtxPro6000"
    assert "papermill" not in notebook["metadata"]
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(ids) == len(set(ids))
    assert all(isinstance(item, str) and item for item in ids)
    assert all(
        cell.get("execution_count") is None and cell.get("outputs") == []
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    code = "\n\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    compile(code, str(notebook_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    assert "arc-agi==0.9.8" in code
    assert "SOFT_RUNTIME_LIMIT_S = 29_700.0" in code
    assert "target.max_runtime_s = min(declared_runtime_s, SOFT_RUNTIME_LIMIT_S)" in code
    assert "soft_end = datetime.fromtimestamp(SOFT_DEADLINE_EPOCH)" in code
    assert "ARC_ASSET_ATTESTATION=" in code
    assert "layout_sha256" in code
    assert "model.safetensors.index.json" in code
    assert "if not TRUE_SUBMISSION:\n    budget =" not in code


def test_builder_fails_closed_when_upstream_pin_location_drifts(tmp_path, monkeypatch):
    source = json.loads(build_notebook.SRC_NB.read_text(encoding="utf-8"))
    for cell in source["cells"]:
        text = "".join(cell.get("source", []))
        cell["source"] = [text.replace('        "arc-agi",', '        "arc-agi==0.9.8",')]
    drifted = tmp_path / "drifted.ipynb"
    drifted.write_text(json.dumps(source), encoding="utf-8")
    monkeypatch.setattr(build_notebook, "SRC_NB", drifted)
    monkeypatch.setattr(build_notebook, "OUT_DIR", tmp_path / "output")
    with pytest.raises(AssertionError, match="pin arc-agi==0.9.8"):
        build_notebook.build("v18-scientist-shadow", build_notebook.VARIANTS["v18-scientist-shadow"])


def test_scientist_control_preserves_duck_batches_until_control_is_certified():
    variant = build_notebook.VARIANTS["v20-scientist-control"]
    assert variant["ARC_SCIENTIST_MODE"] == "control"
    assert variant["ARC_SCIENTIST_SINGLE_ACTION"] == "0"

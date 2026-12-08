"""Safety and coverage tests for the full-workspace audit."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workspace_audit import audit


def test_workspace_audit_hashes_classifies_and_redacts(tmp_path):
    workspace = tmp_path / "workspace"
    bundle = workspace / "duck-gold" / "bundle"
    stage = workspace / "duck-gold" / "dataset-stage"
    bundle.mkdir(parents=True)
    stage.mkdir(parents=True)
    # Construct at runtime so the compiler does not embed a token-shaped
    # constant in the test module's bytecode cache.
    token = "KGAT_" + "".join(chr(97 + ((index * 7) % 26)) for index in range(32))
    (bundle / "source.py").write_text(f"TOKEN = {token!r}\n", encoding="utf-8")
    (stage / "source.py").write_text(f"TOKEN = {token!r}\n", encoding="utf-8")
    (stage / "dataset-metadata.json").write_text("{}", encoding="utf-8")
    (workspace / "unsafe.pkl").write_bytes(b"not-a-real-pickle")
    with zipfile.ZipFile(workspace / "notes.zip", "w") as archive:
        archive.writestr("notes/readme.txt", f"secret={token}\n")

    output = workspace / "audit-output"
    summary = audit(workspace, output, workers=2)

    assert summary["files_discovered"] == 5
    assert summary["files_hashed"] == 5
    assert not summary["coverage_ok"] is False
    # ZIP_STORED exposes the token once in the physical archive bytes and once
    # in the logical member scan, in addition to the two source files.
    assert summary["real_credential_findings"] == 4
    assert summary["high_confidence_credential_findings"] == 4
    assert summary["bundle_stage_drift"]["in_sync"]
    manifest = [json.loads(line) for line in (output / "file_manifest.jsonl").read_text().splitlines()]
    assert all(item["classification"] in {"authoritative", "evidence_log", "outdated", "pending_review"} for item in manifest)
    rendered_outputs = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in output.rglob("*")
        if path.is_file()
    )
    assert token not in rendered_outputs
    structured = (output / "structured_index.jsonl").read_text(encoding="utf-8")
    assert "not_deserialized_untrusted_code_risk" in structured


def test_workspace_audit_keeps_ambiguous_candidates_without_blocking(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    low_entropy_token = "KGAT_" + "".join("x" for _ in range(32))
    (workspace / "telemetry.js").write_text(
        f"event='sk-list-item-checkbox-click'; token={low_entropy_token!r}\n",
        encoding="utf-8",
    )

    summary = audit(workspace, workspace / "audit-output", workers=1)

    assert summary["credential_candidate_findings"] == 2
    assert summary["credential_confidence_counts"] == {"candidate": 2}
    assert summary["high_confidence_credential_findings"] == 0
    assert summary["real_credential_findings"] == 0

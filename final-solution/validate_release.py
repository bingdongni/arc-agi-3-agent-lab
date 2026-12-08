"""Offline validation and immutable manifest generation for ARC3 artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {
    "row_id": "string",
    "game_id": "string",
    "end_of_game": "bool",
    "score": "number",
}


class ReleaseValidationError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular(path: str | Path, label: str) -> Path:
    value = Path(path)
    if not value.is_file() or value.is_symlink():
        raise ReleaseValidationError(f"{label} must be a regular file: {value}")
    return value


def _is_placeholder(row: dict[str, Any]) -> bool:
    try:
        score = float(row.get("score"))
    except (TypeError, ValueError, OverflowError):
        return False
    return (
        str(row.get("row_id")) == "1_0"
        and str(row.get("game_id")) == "1"
        and bool(row.get("end_of_game")) is True
        and score == 1.0
    )


def validate_submission_artifact(path: str | Path) -> dict[str, Any]:
    artifact = _regular(path, "submission artifact")
    if artifact.stat().st_size == 0:
        raise ReleaseValidationError(f"submission artifact is empty: {artifact}")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pq.read_table(artifact)
    except Exception as exc:
        raise ReleaseValidationError(f"submission parquet is unreadable: {artifact}") from exc
    names = set(table.column_names)
    missing = sorted(set(REQUIRED_COLUMNS) - names)
    if missing:
        raise ReleaseValidationError(f"submission parquet missing required columns: {missing}")
    schema = table.schema
    if not (pa.types.is_string(schema.field("row_id").type) or pa.types.is_large_string(schema.field("row_id").type)):
        raise ReleaseValidationError("row_id must be readable as string")
    if not (pa.types.is_string(schema.field("game_id").type) or pa.types.is_large_string(schema.field("game_id").type)):
        raise ReleaseValidationError("game_id must be readable as string")
    if not pa.types.is_boolean(schema.field("end_of_game").type):
        raise ReleaseValidationError("end_of_game must be boolean")
    if not pa.types.is_floating(schema.field("score").type) and not pa.types.is_integer(schema.field("score").type):
        raise ReleaseValidationError("score must be numeric")
    rows = table.select(list(REQUIRED_COLUMNS)).to_pylist()
    if not rows:
        raise ReleaseValidationError("submission parquet is empty: zero rows")
    if len(rows) == 1 and _is_placeholder(rows[0]):
        raise ReleaseValidationError("submission is the known ordinary-commit placeholder")
    for row in rows:
        score = row.get("score")
        if score is None or not math.isfinite(float(score)):
            raise ReleaseValidationError("score values must be finite numbers")
    return {
        "path": str(artifact),
        "rows": len(rows),
        "columns": table.column_names,
        "schema": str(schema),
        "sha256": _sha256(artifact),
        "bytes": artifact.stat().st_size,
    }


def _load_json(path: str | Path, label: str) -> dict[str, Any]:
    file = _regular(path, label)
    if file.stat().st_size == 0:
        raise ReleaseValidationError(f"{label} is empty: {file}")
    try:
        value = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseValidationError(f"{label} is not valid JSON: {file}") from exc
    if not isinstance(value, dict):
        raise ReleaseValidationError(f"{label} must contain an object")
    return value


def _check_kernel(kernel: dict[str, Any]) -> None:
    identity = str(kernel.get("id") or "").strip()
    if not identity or "/" not in identity:
        raise ReleaseValidationError("kernel metadata identity is missing")
    if kernel.get("is_private") is not True:
        raise ReleaseValidationError("kernel metadata must be private")
    for key in ("dataset_sources", "model_sources", "competition_sources"):
        if key not in kernel or not isinstance(kernel[key], list):
            raise ReleaseValidationError(f"kernel metadata missing pinned {key}")
    _reject_credentials(kernel, "kernel")


def _check_source_manifest(notebook: dict[str, Any], source_root: str | Path | None) -> dict[str, str]:
    metadata = notebook.get("metadata", {}).get("arc3_release", {})
    source_files = metadata.get("source_files")
    if not isinstance(source_files, dict) or not source_files:
        raise ReleaseValidationError("notebook source member/hash manifest is missing")
    if source_root is None:
        return {str(k): str(v) for k, v in source_files.items()}
    root = Path(source_root)
    for name, expected in source_files.items():
        member = root / str(name)
        if not member.is_file() or member.is_symlink():
            raise ReleaseValidationError(f"missing source member: {name}")
        if _sha256(member) != str(expected):
            raise ReleaseValidationError(f"source member hash mismatch: {name}")
    return {str(k): str(v) for k, v in source_files.items()}


def _reject_credentials(value: Any, path: str = "root") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            if any(token in lowered for token in ("password", "secret", "token", "api_key", "credential")):
                raise ReleaseValidationError(f"credential-like field is not allowed in manifest: {path}.{key}")
            _reject_credentials(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_credentials(item, f"{path}[{index}]")


def validate_release(
    notebook_path: str | Path,
    kernel_path: str | Path,
    submission_path: str | Path,
    *,
    source_root: str | Path | None = None,
) -> dict[str, Any]:
    notebook = _load_json(notebook_path, "notebook")
    _reject_credentials(notebook, "notebook")
    kernel = _load_json(kernel_path, "kernel metadata")
    submission = validate_submission_artifact(submission_path)
    _check_kernel(kernel)
    notebook_metadata = notebook.get("metadata")
    if not isinstance(notebook_metadata, dict):
        raise ReleaseValidationError("notebook metadata is missing")
    metadata = notebook_metadata.get("arc3_release")
    if not isinstance(metadata, dict):
        raise ReleaseValidationError("notebook release metadata is missing")
    source_files = _check_source_manifest(notebook, source_root)
    report = {
        "notebook_sha256": _sha256(Path(notebook_path)),
        "kernel_metadata_sha256": _sha256(Path(kernel_path)),
        "submission": submission,
        "submission_sha256": submission["sha256"],
        "submission_bytes": submission["bytes"],
        "source_archive_sha256": metadata.get("source_archive_sha256"),
        "source_files": source_files,
        "builder_sha256": metadata.get("builder_sha256"),
        "runtime_sha256": metadata.get("runtime_sha256"),
        "test_evidence": metadata.get("test_evidence", {}),
        "test_command": metadata.get("test_command"),
        "test_execution": metadata.get("test_execution", {"status": "not_run", "command": metadata.get("test_command"), "result": None}),
        "model_references": kernel.get("model_sources", []),
        "dataset_references": kernel.get("dataset_sources", []),
        "competition_references": kernel.get("competition_sources", []),
    }
    report["tests"] = sorted(report["test_evidence"]) + ([report["test_command"]] if report["test_command"] else [])
    _reject_credentials(report)
    return report


def write_manifest(
    path: str | Path,
    report: dict[str, Any],
    *,
    builder_hash: str,
    runtime_hash: str,
    tests: list[str] | None = None,
    test_execution: dict[str, Any] | None = None,
) -> Path:
    test_evidence = sorted(tests if tests is not None else report.get("tests", []))
    if not test_evidence:
        raise ReleaseValidationError("release manifest requires nonempty tests evidence")
    test_hashes = report.get("test_evidence", {})
    if not isinstance(test_hashes, dict) or not test_hashes:
        raise ReleaseValidationError("release manifest requires hashed test evidence")
    if report.get("builder_sha256") and report["builder_sha256"] != builder_hash:
        raise ReleaseValidationError("builder hash does not match notebook release metadata")
    if report.get("runtime_sha256") and report["runtime_sha256"] != runtime_hash:
        raise ReleaseValidationError("runtime hash does not match notebook release metadata")
    execution = test_execution if test_execution is not None else report.get("test_execution", {"status": "not_run", "command": report.get("test_command"), "result": None})
    if execution.get("status") not in {"not_run", "passed"}:
        raise ReleaseValidationError("test execution status must be not_run or passed")
    if execution.get("status") == "passed" and not all(execution.get(key) for key in ("command", "result", "verified_at")):
        raise ReleaseValidationError("passed test execution requires command, result, and verified_at")
    manifest = {
        "manifest_kind": "release",
        "schema_version": 1,
        "notebook_sha256": report["notebook_sha256"],
        "kernel_metadata_sha256": report["kernel_metadata_sha256"],
        "source_archive_sha256": report.get("source_archive_sha256"),
        "source_files": report.get("source_files", {}),
        "builder_sha256": builder_hash,
        "runtime_sha256": runtime_hash,
        "tests": test_evidence,
        "test_evidence": test_hashes,
        "test_command": report.get("test_command"),
        "test_execution": execution,
        "model_references": report.get("model_references", []),
        "dataset_references": report.get("dataset_references", []),
        "competition_references": report.get("competition_references", []),
        "submission": {"rows": report["submission"]["rows"], "columns": report["submission"]["columns"]},
        "submission_sha256": report["submission_sha256"],
        "submission_bytes": report["submission_bytes"],
    }
    _reject_credentials(manifest)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def verify_manifest(
    path: str | Path,
    notebook_path: str | Path,
    kernel_path: str | Path,
    submission_path: str | Path | None = None,
    *,
    source_root: str | Path | None = None,
    builder_path: str | Path | None = None,
    runtime_path: str | Path | None = None,
    test_root: str | Path | None = None,
) -> None:
    manifest = _load_json(path, "release manifest")
    is_release = manifest.get("manifest_kind") == "release"
    if is_release and (not manifest.get("tests") or not manifest.get("test_evidence")):
        raise ReleaseValidationError("manifest requires nonempty hashed tests evidence")
    if is_release:
        required_paths = {
            "source_root": source_root,
            "builder_path": builder_path,
            "runtime_path": runtime_path,
            "test_root": test_root,
        }
        missing_paths = [name for name, supplied in required_paths.items() if supplied is None]
        if missing_paths:
            raise ReleaseValidationError(f"release manifest verification requires paths: {', '.join(missing_paths)}")
    if manifest.get("notebook_sha256") != _sha256(Path(notebook_path)) or manifest.get("kernel_metadata_sha256") != _sha256(Path(kernel_path)):
        raise ReleaseValidationError("manifest mismatch for notebook or kernel metadata")
    expected_hash = manifest.get("submission_sha256")
    expected_bytes = manifest.get("submission_bytes")
    if is_release and ((expected_hash is None) != (expected_bytes is None)):
        raise ReleaseValidationError("release manifest submission binding is incomplete")
    if is_release and expected_hash is not None and submission_path is None:
        raise ReleaseValidationError("manifest mismatch: submission artifact path is required")
    if expected_hash is not None or expected_bytes is not None:
        if submission_path is None:
            raise ReleaseValidationError("manifest mismatch: submission artifact path is required")
        artifact = _regular(submission_path, "submission artifact")
        if expected_hash != _sha256(artifact) or expected_bytes != artifact.stat().st_size:
            raise ReleaseValidationError("manifest mismatch for submission artifact")
    expected_source_files = manifest.get("source_files") or {}
    if source_root is not None:
        if not isinstance(expected_source_files, dict) or not expected_source_files:
            raise ReleaseValidationError("manifest mismatch: source member binding is missing")
        root = Path(source_root)
        for name, expected in expected_source_files.items():
            member = root / str(name)
            if not member.is_file() or member.is_symlink():
                raise ReleaseValidationError(f"manifest mismatch for source member: {name}")
            if _sha256(member) != str(expected):
                raise ReleaseValidationError(f"manifest mismatch for source member: {name}")
    for label, supplied, key in (("builder", builder_path, "builder_sha256"), ("runtime", runtime_path, "runtime_sha256")):
        if supplied is not None:
            expected = manifest.get(key)
            if not expected:
                raise ReleaseValidationError(f"manifest mismatch: {key} is missing")
            file = _regular(supplied, f"{label} file")
            if _sha256(file) != str(expected):
                raise ReleaseValidationError(f"manifest mismatch for {label}")
    expected_tests = manifest.get("test_evidence") or {}
    if expected_tests and test_root is not None:
        root = Path(test_root)
        for name, expected in expected_tests.items():
            test_file = root / str(name)
            if not test_file.is_file() or test_file.is_symlink() or _sha256(test_file) != str(expected):
                raise ReleaseValidationError(f"manifest mismatch for test evidence: {name}")

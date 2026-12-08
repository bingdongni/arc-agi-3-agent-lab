"""Fail-closed release checks for ARC Prize 2026 Kaggle artifacts.

The four stages are cumulative:

``build``
    Validate the notebook, kernel metadata, staged source bundle, official
    competition wheels, hashes, and release hygiene.
``upload``
    Additionally require a final-strength offline promotion report and a
    leaderboard preregistration bound to the notebook digest.
``post-upload``
    Additionally require a runtime log and GPU attestation bound to the same
    notebook/kernel.
``submit``
    Additionally validate the real ``submission.parquet`` and reject the
    offline placeholder row.

No check in this module performs a network request or Kaggle write.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import pickletools
import re
import sys
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


COMPETITION_SLUG = "arc-prize-2026-arc-agi-3"
EXPECTED_MACHINE_SHAPE = "NvidiaRtxPro6000"
EXPECTED_GPU_NAME = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
EXPECTED_COMPUTE_CAPABILITY = "12.0"
PINNED_ARC_AGI = "arc-agi==0.9.8"
GATEWAY_URL = "http://gateway:8001/"
SOFT_RUNTIME_LIMIT_S = 29_700.0
MAX_BASENAME_UTF8_BYTES = 100
STAGES = ("build", "upload", "post-upload", "submit")

OFFICIAL_WHEELS: dict[str, str] = {
    "arc_agi-0.9.8-py3-none-any.whl": "aeca1663db342e91cb8fc96cf0c83e2fa39db1640bc1298e80a8d522e3af70f3",
    "arcengine-0.9.3-py3-none-any.whl": "5f9739d6d0055780a4581fd6fe09066bb08775c4c8212c9adcca2eb008aef59c",
}

_CACHE_PARTS = {"__pycache__", ".pytest_cache", ".git"}
_CACHE_SUFFIXES = {".pyc", ".pyo"}
_WINDOWS_ABSOLUTE = re.compile(rb"(?i)(?<![A-Za-z0-9_])[A-Z]:[\\/]")
_WSL_ABSOLUTE = re.compile(rb"/mnt/[a-z]/")
_KAGGLE_TOKEN = re.compile(rb"KGAT_[A-Za-z0-9_-]{20,}")
_BEARER_TOKEN = re.compile(rb"(?i)Bearer\s+[A-Za-z0-9_.-]{20,}")
_PROVIDER_TOKEN = re.compile(
    rb"(?i)(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"
)
_GPU_MARKER = "ARC_GPU_ATTESTATION="
_ASSET_MARKER = "ARC_ASSET_ATTESTATION="
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


@dataclass
class PreflightReport:
    stage: str
    notebook_dir: str
    notebook_sha256: str | None
    checks: list[CheckResult]
    created_at_utc: str

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.ok for check in self.checks)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "stage": self.stage,
            "notebook_dir": self.notebook_dir,
            "notebook_sha256": self.notebook_sha256,
            "passed": self.passed,
            "checks": [asdict(check) for check in self.checks],
            "created_at_utc": self.created_at_utc,
        }


class _Recorder:
    def __init__(self) -> None:
        self.checks: list[CheckResult] = []

    def check(self, name: str, condition: bool, detail: str) -> bool:
        self.checks.append(CheckResult(name=name, ok=bool(condition), detail=str(detail)))
        return bool(condition)

    def fail(self, name: str, detail: str) -> None:
        self.check(name, False, detail)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_json(path: Path, recorder: _Recorder, check_name: str) -> Any | None:
    if not recorder.check(check_name + ".exists", path.is_file(), str(path)):
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        recorder.fail(check_name + ".json", f"{path}: {type(exc).__name__}: {exc}")
        return None
    recorder.check(check_name + ".json", True, f"parsed {path.name}")
    return value


def _iter_release_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in _CACHE_PARTS for part in relative.parts):
            continue
        if path.suffix.lower() in _CACHE_SUFFIXES:
            continue
        yield path


def release_manifest(root: Path, *, excluded: Iterable[str] = ("manifest.json",)) -> dict[str, str]:
    excluded_set = {Path(value).as_posix() for value in excluded}
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in _iter_release_files(root)
        if path.relative_to(root).as_posix() not in excluded_set
    }


def write_release_manifest(root: Path) -> Path:
    target = root / "manifest.json"
    payload = {
        "schema_version": 1,
        "algorithm": "sha256",
        "files": release_manifest(root),
    }
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def write_wheelhouse_lock(root: Path, competition_wheels_dir: Path) -> Path:
    records: dict[str, dict[str, Any]] = {}
    for filename, expected in OFFICIAL_WHEELS.items():
        wheel = competition_wheels_dir / filename
        records[filename] = {
            "sha256": sha256_file(wheel) if wheel.is_file() else None,
            "expected_sha256": expected,
            "size": wheel.stat().st_size if wheel.is_file() else 0,
        }
    payload = {
        "schema_version": 1,
        "competition": COMPETITION_SLUG,
        "install_requirement": PINNED_ARC_AGI,
        "official_wheels": records,
    }
    target = root / "wheelhouse.lock.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _token_entropy(value: bytes) -> float:
    if not value:
        return 0.0
    counts: dict[int, int] = {}
    for item in value:
        counts[item] = counts.get(item, 0) + 1
    return -sum((count / len(value)) * math.log2(count / len(value)) for count in counts.values())


def _is_high_confidence_token(value: bytes) -> bool:
    if value.startswith(b"KGAT_"):
        body = value[5:]
        return len(set(body)) >= 8 and _token_entropy(body) >= 3.0
    lowered = value.lower()
    if lowered.startswith(b"bearer "):
        body = value.split(None, 1)[1]
        return len(set(body)) >= 8 and _token_entropy(body) >= 3.0
    if lowered.startswith((b"ghp_", b"github_pat_")):
        return len(set(value)) >= 8 and _token_entropy(value) >= 3.0
    if lowered.startswith((b"sk-proj-", b"sk-svcacct-", b"sk-ant-api03-")) and len(value) >= 40:
        return len(set(value)) >= 8 and _token_entropy(value) >= 3.0
    return bool(re.fullmatch(rb"sk-[A-Za-z0-9]{32,}", value)) and _token_entropy(value[3:]) >= 3.0


def validate_release_tree(root: Path) -> list[CheckResult]:
    recorder = _Recorder()
    if not recorder.check("release_tree.exists", root.is_dir(), str(root)):
        return recorder.checks

    files = list(_iter_release_files(root))
    cache_files = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and (any(part in _CACHE_PARTS for part in path.relative_to(root).parts) or path.suffix.lower() in _CACHE_SUFFIXES)
    ]
    recorder.check("release_tree.nonempty", bool(files), f"{len(files)} release files")
    recorder.check("release_tree.no_cache", not cache_files, f"cache files={cache_files[:8]}")
    long_names = [
        path.relative_to(root).as_posix()
        for path in files
        if len(path.name.encode("utf-8")) > MAX_BASENAME_UTF8_BYTES
    ]
    recorder.check("release_tree.basename_limit", not long_names, f"over_limit={long_names[:8]}")

    local_paths: list[str] = []
    credentials: list[str] = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        try:
            data = path.read_bytes()
        except OSError as exc:
            recorder.fail("release_tree.readable", f"{relative}: {exc}")
            continue
        if _WINDOWS_ABSOLUTE.search(data) or _WSL_ABSOLUTE.search(data):
            local_paths.append(relative)
        for pattern in (_KAGGLE_TOKEN, _BEARER_TOKEN, _PROVIDER_TOKEN):
            if any(_is_high_confidence_token(match.group(0)) for match in pattern.finditer(data)):
                credentials.append(relative)
                break
    recorder.check("release_tree.no_local_absolute_paths", not local_paths, f"paths={local_paths[:8]}")
    recorder.check("release_tree.no_high_confidence_credentials", not credentials, f"paths={credentials[:8]}")
    return recorder.checks


def _validate_manifest(root: Path, recorder: _Recorder) -> None:
    value = _load_json(root / "manifest.json", recorder, "manifest")
    if not isinstance(value, dict):
        return
    expected = value.get("files")
    if not isinstance(expected, dict) or not all(isinstance(key, str) and isinstance(item, str) for key, item in expected.items()):
        recorder.fail("manifest.schema", "`files` must map relative paths to SHA-256 strings")
        return
    recorder.check("manifest.schema", value.get("algorithm") == "sha256", f"algorithm={value.get('algorithm')!r}")
    actual = release_manifest(root)
    recorder.check("manifest.hashes", actual == expected, f"expected={len(expected)}, actual={len(actual)}")


def _validate_wheel_lock(root: Path, recorder: _Recorder) -> None:
    value = _load_json(root / "wheelhouse.lock.json", recorder, "wheel_lock")
    if not isinstance(value, dict):
        return
    records = value.get("official_wheels")
    valid = (
        value.get("competition") == COMPETITION_SLUG
        and value.get("install_requirement") == PINNED_ARC_AGI
        and isinstance(records, dict)
    )
    recorder.check("wheel_lock.schema", valid, f"competition={value.get('competition')!r}")
    if not isinstance(records, dict):
        return
    for filename, digest in OFFICIAL_WHEELS.items():
        record = records.get(filename)
        ok = (
            isinstance(record, dict)
            and record.get("sha256") == digest
            and record.get("expected_sha256") == digest
            and isinstance(record.get("size"), int)
            and record["size"] > 0
        )
        recorder.check(f"wheel_lock.{filename}", ok, f"record={record!r}")


def _validate_bundle_runtime(root: Path, recorder: _Recorder) -> None:
    commands = _load_json(root / "setup_commands.json", recorder, "setup_commands")
    if isinstance(commands, list) and all(isinstance(item, str) for item in commands):
        code = "\n".join(commands)
        recorder.check(
            "setup_commands.gpu_attestation",
            code.count("ARC_GPU_ATTESTATION=") == 1
            and "--query-gpu=name,compute_cap" in code
            and "compute_capabilities == ['12.0']" in code,
            "one RTX PRO 6000 / compute-capability attestation marker",
        )
        recorder.check(
            "setup_commands.offline_wheelhouse",
            "requirements.lock" in code and "--no-index" in code,
            "locked offline installation",
        )
    elif commands is not None:
        recorder.fail("setup_commands.schema", "setup_commands.json must contain a string list")

    target_path = root / "deploy_target.pkl"
    if not recorder.check("deploy_target.exists", target_path.is_file(), str(target_path)):
        return
    try:
        operations = list(pickletools.genops(target_path.read_bytes()))
        runtime_value: float | None = None
        for index, (opcode, argument, _position) in enumerate(operations):
            if opcode.name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE"} and argument == "max_runtime_s":
                for next_opcode, next_argument, _next_position in operations[index + 1:index + 5]:
                    if next_opcode.name in {"BINFLOAT", "FLOAT", "BININT", "BININT1", "BININT2", "LONG1", "LONG4"}:
                        runtime_value = float(next_argument)
                        break
                break
    except Exception as exc:
        recorder.fail("deploy_target.pickle_structure", f"{type(exc).__name__}: {exc}")
        return
    recorder.check(
        "deploy_target.runtime_limit",
        runtime_value is not None and 0 < runtime_value <= SOFT_RUNTIME_LIMIT_S,
        f"max_runtime_s={runtime_value!r}",
    )


def _validate_official_wheels(wheels_dir: Path, recorder: _Recorder) -> None:
    recorder.check("official_wheels.directory", wheels_dir.is_dir(), str(wheels_dir))
    for filename, expected_hash in OFFICIAL_WHEELS.items():
        path = wheels_dir / filename
        if not recorder.check(f"official_wheels.{filename}.exists", path.is_file(), str(path)):
            continue
        recorder.check(f"official_wheels.{filename}.nonzero", path.stat().st_size > 0, f"size={path.stat().st_size}")
        actual = sha256_file(path)
        recorder.check(f"official_wheels.{filename}.sha256", actual == expected_hash, f"sha256={actual}")
        try:
            with zipfile.ZipFile(path) as archive:
                bad_member = archive.testzip()
                member_count = len(archive.infolist())
            recorder.check(
                f"official_wheels.{filename}.zip",
                bad_member is None and member_count > 0,
                f"members={member_count}, bad_member={bad_member!r}",
            )
        except (OSError, zipfile.BadZipFile) as exc:
            recorder.fail(f"official_wheels.{filename}.zip", f"{type(exc).__name__}: {exc}")


def _notebook_code(notebook: dict[str, Any]) -> tuple[list[str], str]:
    code_cells = []
    for cell in notebook.get("cells", []):
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            source = cell.get("source", "")
            code_cells.append("".join(source) if isinstance(source, list) else str(source))
    return code_cells, "\n\n".join(code_cells)


def _validate_notebook(notebook_path: Path, metadata: dict[str, Any], recorder: _Recorder) -> str | None:
    notebook = _load_json(notebook_path, recorder, "notebook")
    if not isinstance(notebook, dict):
        return None
    digest = sha256_file(notebook_path)
    cells = notebook.get("cells")
    if not isinstance(cells, list):
        recorder.fail("notebook.cells", "`cells` must be a list")
        return digest
    ids = [cell.get("id") for cell in cells if isinstance(cell, dict)]
    ids_valid = len(ids) == len(cells) and all(isinstance(item, str) and item for item in ids) and len(ids) == len(set(ids))
    recorder.check("notebook.unique_cell_ids", ids_valid, f"cells={len(cells)}, unique_ids={len(set(map(str, ids)))}")
    clean = all(
        cell.get("execution_count") is None and not cell.get("outputs", [])
        for cell in cells
        if isinstance(cell, dict) and cell.get("cell_type") == "code"
    )
    recorder.check("notebook.no_execution_residue", clean, "all code cells are unexecuted")
    accelerator = (notebook.get("metadata") or {}).get("accelerator")
    recorder.check("notebook.accelerator", accelerator == EXPECTED_MACHINE_SHAPE, f"accelerator={accelerator!r}")

    code_cells, code = _notebook_code(notebook)
    try:
        compile(code, str(notebook_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    except SyntaxError as exc:
        recorder.fail("notebook.compile", f"{exc.msg} at line {exc.lineno}")
    else:
        recorder.check("notebook.compile", bool(code_cells), f"compiled {len(code_cells)} code cells")
    recorder.check("notebook.arc_agi_pin", PINNED_ARC_AGI in code, PINNED_ARC_AGI)
    recorder.check("notebook.gateway", GATEWAY_URL in code, GATEWAY_URL)
    recorder.check(
        "notebook.asset_attestation",
        _ASSET_MARKER in code,
        _ASSET_MARKER,
    )
    runtime_markers = (
        "SOFT_RUNTIME_LIMIT_S = 29_700.0",
        "SOFT_DEADLINE_EPOCH = NOTEBOOK_START_EPOCH + SOFT_RUNTIME_LIMIT_S",
        "target.max_runtime_s = min(declared_runtime_s, SOFT_RUNTIME_LIMIT_S)",
        "soft_end = datetime.fromtimestamp(SOFT_DEADLINE_EPOCH)",
    )
    recorder.check(
        "notebook.soft_deadline",
        all(marker in code for marker in runtime_markers),
        f"limit_seconds={SOFT_RUNTIME_LIMIT_S:g}",
    )
    recorder.check(
        "notebook.metadata_binding",
        metadata.get("code_file") == notebook_path.name,
        f"code_file={metadata.get('code_file')!r}",
    )
    return digest


def _validate_metadata(notebook_dir: Path, recorder: _Recorder) -> tuple[dict[str, Any] | None, Path | None]:
    value = _load_json(notebook_dir / "kernel-metadata.json", recorder, "kernel_metadata")
    if not isinstance(value, dict):
        return None, None
    expectations = {
        "machine_shape": value.get("machine_shape") == EXPECTED_MACHINE_SHAPE,
        "enable_gpu": value.get("enable_gpu") is True,
        "enable_tpu": value.get("enable_tpu") is False,
        "enable_internet": value.get("enable_internet") is False,
        "competition_sources": value.get("competition_sources") == [COMPETITION_SLUG],
    }
    for name, ok in expectations.items():
        recorder.check(f"kernel_metadata.{name}", ok, repr(value.get(name)))
    code_file = value.get("code_file")
    safe_name = isinstance(code_file, str) and code_file == Path(code_file).name and code_file.endswith(".ipynb")
    recorder.check("kernel_metadata.code_file", safe_name, repr(code_file))
    return value, notebook_dir / code_file if safe_name else None


def _promotion_number(value: Any) -> float | None:
    try:
        output = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return output if math.isfinite(output) else None


def _promotion_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        output = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return output if output >= 0 else None


def _validate_promotion(
    path: Path | None,
    metrics_path: Path | None,
    family_registry_path: Path | None,
    notebook_sha256: str | None,
    notebook_metadata: dict[str, Any] | None,
    recorder: _Recorder,
) -> dict[str, Any] | None:
    if path is None:
        recorder.fail("promotion_report.exists", "--promotion-report is required for upload and later stages")
        return None
    value = _load_json(path, recorder, "promotion_report")
    if not isinstance(value, dict):
        return None
    thresholds = value.get("thresholds")
    gates = value.get("gates")
    minimum_mean = (
        _promotion_number(thresholds.get("minimum_mean_delta"))
        if isinstance(thresholds, dict)
        else None
    )
    minimum_lcb = (
        _promotion_number(thresholds.get("minimum_lcb90"))
        if isinstance(thresholds, dict)
        else None
    )
    folds = (
        _promotion_int(thresholds.get("folds"))
        if isinstance(thresholds, dict)
        else None
    )
    final_strength = (
        isinstance(thresholds, dict)
        and minimum_mean is not None
        and minimum_mean >= 0.50
        and minimum_lcb is not None
        and minimum_lcb >= 0.20
        and folds is not None
        and folds >= 5
        and thresholds.get("require_module_gates") is True
    )
    recorder.check(
        "promotion_report.kind",
        value.get("report_kind") == "paired_policy_promotion",
        repr(value.get("report_kind")),
    )
    recorder.check("promotion_report.final_thresholds", final_strength, f"thresholds={thresholds!r}")
    recorder.check(
        "promotion_report.gates",
        value.get("promote") is True and isinstance(gates, dict) and bool(gates) and all(item is True for item in gates.values()),
        f"promote={value.get('promote')!r}",
    )
    mean_delta = _promotion_number(value.get("mean_delta"))
    ci90 = value.get("cluster_bootstrap_90_ci")
    ci90_low = (
        _promotion_number(ci90[0])
        if isinstance(ci90, list) and len(ci90) == 2
        else None
    )
    recorder.check(
        "promotion_report.effect",
        mean_delta is not None
        and mean_delta >= 0.50
        and ci90_low is not None
        and ci90_low >= 0.20,
        f"mean_delta={value.get('mean_delta')!r}, ci90={value.get('cluster_bootstrap_90_ci')!r}",
    )
    paired_trials = _promotion_int(value.get("paired_trials"))
    mechanism_families = _promotion_int(value.get("mechanism_families"))
    recorder.check(
        "promotion_report.paired_design",
        paired_trials is not None
        and paired_trials >= 5
        and mechanism_families is not None
        and mechanism_families >= 5,
        f"paired_trials={paired_trials!r}, mechanism_families={mechanism_families!r}",
    )

    if metrics_path is None:
        recorder.fail(
            "promotion_metrics.exists",
            "--promotion-metrics is required for upload and later stages",
        )
        metrics_sha256 = None
    elif not recorder.check(
        "promotion_metrics.exists", metrics_path.is_file(), str(metrics_path)
    ):
        metrics_sha256 = None
    else:
        metrics_sha256 = sha256_file(metrics_path)

    family_registry_sha256 = None
    family_registry_value: dict[str, Any] | None = None
    if family_registry_path is None:
        recorder.fail(
            "family_registry.exists",
            "--family-registry is required for upload and later stages",
        )
    elif recorder.check(
        "family_registry.exists", family_registry_path.is_file(), str(family_registry_path)
    ):
        family_registry_sha256 = sha256_file(family_registry_path)
        loaded_registry = _load_json(
            family_registry_path, recorder, "family_registry"
        )
        if isinstance(loaded_registry, dict):
            family_registry_value = loaded_registry
            assignments = loaded_registry.get("assignments")
            families_value = loaded_registry.get("families")
            minimum_family_size = _promotion_int(
                loaded_registry.get("minimum_family_size")
            )
            source_manifest = loaded_registry.get("source_manifest")
            family_ids = {
                str(item.get("family_id"))
                for item in families_value
                if isinstance(item, dict) and str(item.get("family_id", "")).strip()
            } if isinstance(families_value, list) else set()
            registry_ok = (
                loaded_registry.get("report_kind")
                == "empirical_mechanism_family_registry"
                and isinstance(assignments, dict)
                and bool(assignments)
                and isinstance(families_value, list)
                and len(families_value) >= 5
                and len(family_ids) == len(families_value)
                and set(map(str, assignments.values())) == family_ids
                and minimum_family_size is not None
                and minimum_family_size >= 3
                and isinstance(source_manifest, dict)
                and source_manifest.get("hidden_data_used") is False
            )
            recorder.check(
                "family_registry.design",
                registry_ok,
                f"families={len(families_value) if isinstance(families_value, list) else None}, "
                f"minimum_family_size={minimum_family_size!r}",
            )
    report_metadata = value.get("metadata")
    candidate = value.get("candidate")
    expected_kernel_id = (
        notebook_metadata.get("id") if isinstance(notebook_metadata, dict) else None
    )
    provenance_ok = (
        isinstance(report_metadata, dict)
        and isinstance(candidate, str)
        and bool(candidate.strip())
        and report_metadata.get("candidate_variant") == candidate
        and report_metadata.get("candidate_kernel_id") == expected_kernel_id
        and report_metadata.get("candidate_notebook_sha256") == notebook_sha256
        and metrics_sha256 is not None
        and report_metadata.get("metrics_sha256") == metrics_sha256
        and family_registry_sha256 is not None
        and report_metadata.get("family_registry_sha256")
        == family_registry_sha256
    )
    recorder.check(
        "promotion_report.artifact_binding",
        provenance_ok,
        f"kernel_id={expected_kernel_id!r}, notebook_sha256={notebook_sha256!r}",
    )
    report_registry = value.get("family_registry")
    registry_summary_ok = (
        family_registry_value is not None
        and isinstance(report_registry, dict)
        and report_registry.get("report_kind")
        == family_registry_value.get("report_kind")
        and report_registry.get("family_count")
        == family_registry_value.get("family_count")
        and report_registry.get("minimum_family_size")
        == family_registry_value.get("minimum_family_size")
        and isinstance(family_registry_value.get("source_manifest"), dict)
        and report_registry.get("source_manifest_sha256")
        == family_registry_value["source_manifest"].get("sha256")
    )
    recorder.check(
        "promotion_report.family_registry_binding",
        registry_summary_ok,
        f"registry_sha256={family_registry_sha256!r}",
    )
    return value


def _validate_preregistration(path: Path | None, notebook_sha256: str | None, recorder: _Recorder) -> None:
    if path is None:
        recorder.fail("preregistration.exists", "--preregistration is required for upload and later stages")
        return
    value = _load_json(path, recorder, "preregistration")
    if not isinstance(value, dict):
        return
    required = ("experiment", "unique_change", "expected_direction", "failure_explanation", "stop_condition")
    recorder.check(
        "preregistration.causal_fields",
        all(isinstance(value.get(key), str) and value[key].strip() for key in required),
        f"required={required}",
    )
    metadata = value.get("metadata")
    bound = isinstance(metadata, dict) and metadata.get("notebook_sha256") == notebook_sha256
    recorder.check("preregistration.notebook_binding", bound, f"expected={notebook_sha256}")


def extract_json_marker(runtime_log: Path, marker: str) -> dict[str, Any]:
    markers: list[dict[str, Any]] = []
    for line in runtime_log.read_text(encoding="utf-8", errors="replace").splitlines():
        if marker not in line:
            continue
        raw = line.split(marker, 1)[1].strip()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            markers.append(value)
    if len(markers) != 1:
        raise ValueError(f"Expected exactly one {marker} JSON marker, found {len(markers)}.")
    return markers[0]


def extract_gpu_marker(runtime_log: Path) -> dict[str, Any]:
    return extract_json_marker(runtime_log, _GPU_MARKER)


def extract_asset_marker(runtime_log: Path) -> dict[str, Any]:
    return extract_json_marker(runtime_log, _ASSET_MARKER)


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _asset_marker_valid(
    marker: dict[str, Any], dataset_sources: Iterable[Any]
) -> tuple[bool, str]:
    assets = marker.get("assets")
    expected_refs = [str(item) for item in list(dataset_sources)[1:]]
    if marker.get("schema_version") != 1 or not isinstance(assets, list):
        return False, "schema_version/assets"
    references: list[str] = []
    for asset in assets:
        if not isinstance(asset, dict):
            return False, "asset_not_object"
        reference = asset.get("reference")
        references.append(str(reference))
        critical = asset.get("critical_files")
        if (
            not isinstance(reference, str)
            or not reference
            or _promotion_int(asset.get("file_count")) in {None, 0}
            or _promotion_int(asset.get("total_bytes")) in {None, 0}
            or not isinstance(asset.get("layout_sha256"), str)
            or _SHA256_HEX.fullmatch(asset["layout_sha256"]) is None
            or not isinstance(critical, list)
            or not critical
        ):
            return False, f"invalid_asset={reference!r}"
        for item in critical:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("path"), str)
                or not item["path"]
                or _promotion_int(item.get("size")) in {None, 0}
                or not isinstance(item.get("sha256"), str)
                or _SHA256_HEX.fullmatch(item["sha256"]) is None
            ):
                return False, f"invalid_critical_file={reference!r}"
    return references == expected_refs and bool(expected_refs), (
        f"references={references!r}, expected={expected_refs!r}"
    )


def create_gpu_attestation(
    *,
    notebook_dir: Path,
    runtime_log: Path,
    kernel_id: str,
    output: Path,
) -> dict[str, Any]:
    metadata = json.loads((notebook_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    notebook_path = notebook_dir / metadata["code_file"]
    marker = extract_gpu_marker(runtime_log)
    asset_marker = extract_asset_marker(runtime_log)
    payload = {
        "schema_version": 1,
        "kernel_id": kernel_id,
        "notebook_sha256": sha256_file(notebook_path),
        "kernel_metadata_sha256": sha256_file(notebook_dir / "kernel-metadata.json"),
        "runtime_log_sha256": sha256_file(runtime_log),
        "gpu_name": marker.get("gpu_name"),
        "compute_capability": str(marker.get("compute_capability", "")),
        "gpu_count": marker.get("gpu_count"),
        "asset_attestation": asset_marker,
        "asset_attestation_sha256": _canonical_json_sha256(asset_marker),
        "captured_at_utc": _utc_now(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _validate_attestation(
    path: Path | None,
    runtime_log: Path | None,
    metadata: dict[str, Any],
    notebook_sha256: str | None,
    notebook_dir: Path,
    recorder: _Recorder,
) -> None:
    if path is None or runtime_log is None:
        recorder.fail("gpu_attestation.inputs", "--gpu-attestation and --runtime-log are required")
        return
    value = _load_json(path, recorder, "gpu_attestation")
    if not isinstance(value, dict):
        return
    if not recorder.check("runtime_log.exists", runtime_log.is_file(), str(runtime_log)):
        return
    try:
        marker = extract_gpu_marker(runtime_log)
    except (OSError, ValueError) as exc:
        recorder.fail("runtime_log.gpu_marker", str(exc))
        marker = {}
    else:
        recorder.check("runtime_log.gpu_marker", True, repr(marker))
    try:
        asset_marker = extract_asset_marker(runtime_log)
    except (OSError, ValueError) as exc:
        recorder.fail("runtime_log.asset_marker", str(exc))
        asset_marker = {}
    else:
        asset_ok, asset_detail = _asset_marker_valid(
            asset_marker, metadata.get("dataset_sources", [])
        )
        recorder.check("runtime_log.asset_marker", asset_ok, asset_detail)
    expected_kernel = metadata.get("id")
    bindings_ok = (
        value.get("kernel_id") == expected_kernel
        and value.get("notebook_sha256") == notebook_sha256
        and value.get("kernel_metadata_sha256") == sha256_file(notebook_dir / "kernel-metadata.json")
        and value.get("runtime_log_sha256") == sha256_file(runtime_log)
    )
    recorder.check("gpu_attestation.bindings", bindings_ok, f"kernel_id={value.get('kernel_id')!r}")
    asset_binding_ok = (
        value.get("asset_attestation") == asset_marker
        and value.get("asset_attestation_sha256")
        == _canonical_json_sha256(asset_marker)
    )
    recorder.check(
        "gpu_attestation.asset_binding",
        asset_binding_ok,
        f"sha256={value.get('asset_attestation_sha256')!r}",
    )
    hardware_ok = (
        value.get("gpu_name") == EXPECTED_GPU_NAME
        and str(value.get("compute_capability")) == EXPECTED_COMPUTE_CAPABILITY
        and value.get("gpu_count") == 1
        and marker.get("gpu_name") == EXPECTED_GPU_NAME
        and str(marker.get("compute_capability")) == EXPECTED_COMPUTE_CAPABILITY
        and marker.get("gpu_count") == 1
    )
    recorder.check("gpu_attestation.hardware", hardware_ok, repr(marker))


def _validate_submission(path: Path | None, recorder: _Recorder) -> None:
    if path is None:
        recorder.fail("submission.exists", "--submission is required for submit stage")
        return
    if not recorder.check("submission.exists", path.is_file(), str(path)):
        return
    try:
        import pandas as pd

        frame = pd.read_parquet(path)
    except Exception as exc:
        recorder.fail("submission.parquet", f"{type(exc).__name__}: {exc}")
        return
    recorder.check("submission.parquet", True, f"rows={len(frame)}")
    columns = ["row_id", "game_id", "end_of_game", "score"]
    if not recorder.check("submission.columns", list(frame.columns) == columns, repr(list(frame.columns))):
        return
    recorder.check("submission.nonempty", len(frame) > 0, f"rows={len(frame)}")
    row_ids = frame["row_id"].tolist()
    game_ids = frame["game_id"].tolist()
    ends = frame["end_of_game"].tolist()
    scores = frame["score"].tolist()
    recorder.check(
        "submission.string_ids",
        all(isinstance(value, str) and value.strip() for value in row_ids + game_ids),
        "row_id/game_id must be nonempty strings",
    )
    recorder.check("submission.unique_row_ids", len(row_ids) == len(set(row_ids)), f"rows={len(row_ids)}")
    recorder.check("submission.boolean_end", all(isinstance(value, (bool,)) for value in ends), "end_of_game values")
    finite_scores = all(
        not isinstance(value, (bool,))
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        for value in scores
    )
    recorder.check("submission.finite_scores", finite_scores, "numeric finite score values")
    placeholder = (
        len(frame) == 1
        and row_ids == ["1_0"]
        and game_ids == ["1"]
        and ends == [True]
        and scores == [1]
    )
    recorder.check("submission.not_placeholder", not placeholder, "offline placeholder row is forbidden")


def run_preflight(
    *,
    stage: str,
    notebook_dir: Path,
    bundle_dir: Path,
    competition_wheels_dir: Path,
    promotion_report: Path | None = None,
    promotion_metrics: Path | None = None,
    family_registry: Path | None = None,
    preregistration: Path | None = None,
    gpu_attestation: Path | None = None,
    runtime_log: Path | None = None,
    submission: Path | None = None,
) -> PreflightReport:
    if stage not in STAGES:
        raise ValueError(f"Unknown preflight stage {stage!r}; expected one of {STAGES}.")
    notebook_dir = notebook_dir.resolve()
    bundle_dir = bundle_dir.resolve()
    competition_wheels_dir = competition_wheels_dir.resolve()
    recorder = _Recorder()

    metadata, notebook_path = _validate_metadata(notebook_dir, recorder)
    notebook_sha256 = None
    if metadata is not None and notebook_path is not None:
        notebook_sha256 = _validate_notebook(notebook_path, metadata, recorder)
    for check in validate_release_tree(bundle_dir):
        recorder.checks.append(check)
    _validate_manifest(bundle_dir, recorder)
    _validate_wheel_lock(bundle_dir, recorder)
    _validate_bundle_runtime(bundle_dir, recorder)
    _validate_official_wheels(competition_wheels_dir, recorder)

    if STAGES.index(stage) >= STAGES.index("upload"):
        _validate_promotion(
            promotion_report,
            promotion_metrics,
            family_registry,
            notebook_sha256,
            metadata,
            recorder,
        )
        _validate_preregistration(preregistration, notebook_sha256, recorder)
    if STAGES.index(stage) >= STAGES.index("post-upload") and metadata is not None:
        _validate_attestation(
            gpu_attestation,
            runtime_log,
            metadata,
            notebook_sha256,
            notebook_dir,
            recorder,
        )
    if STAGES.index(stage) >= STAGES.index("submit"):
        _validate_submission(submission, recorder)

    return PreflightReport(
        stage=stage,
        notebook_dir=str(notebook_dir),
        notebook_sha256=notebook_sha256,
        checks=recorder.checks,
        created_at_utc=_utc_now(),
    )


def _default_wheels_dir() -> Path:
    return Path(__file__).resolve().parent.parent / COMPETITION_SLUG / "arc_agi_3_wheels"


def _run_cli(args: argparse.Namespace) -> int:
    report = run_preflight(
        stage=args.stage,
        notebook_dir=args.notebook_dir,
        bundle_dir=args.bundle_dir,
        competition_wheels_dir=args.competition_wheels_dir,
        promotion_report=args.promotion_report,
        promotion_metrics=args.promotion_metrics,
        family_registry=args.family_registry,
        preregistration=args.preregistration,
        gpu_attestation=args.gpu_attestation,
        runtime_log=args.runtime_log,
        submission=args.submission,
    )
    rendered = json.dumps(report.as_dict(), indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report.passed else 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="Run a cumulative preflight stage.")
    check.add_argument("stage", choices=STAGES)
    check.add_argument("--notebook-dir", type=Path, required=True)
    check.add_argument("--bundle-dir", type=Path, required=True)
    check.add_argument("--competition-wheels-dir", type=Path, default=_default_wheels_dir())
    check.add_argument("--promotion-report", type=Path)
    check.add_argument("--promotion-metrics", type=Path)
    check.add_argument("--family-registry", type=Path)
    check.add_argument("--preregistration", type=Path)
    check.add_argument("--gpu-attestation", type=Path)
    check.add_argument("--runtime-log", type=Path)
    check.add_argument("--submission", type=Path)
    check.add_argument("--output", type=Path)

    attest = subparsers.add_parser("attest-gpu", help="Bind a runtime GPU marker to a notebook digest.")
    attest.add_argument("--notebook-dir", type=Path, required=True)
    attest.add_argument("--runtime-log", type=Path, required=True)
    attest.add_argument("--kernel-id", required=True)
    attest.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "attest-gpu":
        payload = create_gpu_attestation(
            notebook_dir=args.notebook_dir,
            runtime_log=args.runtime_log,
            kernel_id=args.kernel_id,
            output=args.output,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    sys.exit(_run_cli(args))


if __name__ == "__main__":
    main()

"""Build a validated, recoverable Kaggle source-dataset stage."""

from __future__ import annotations

import json
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Callable, TypeVar

from kaggle_preflight import (
    COMPETITION_SLUG,
    release_manifest,
    validate_release_tree,
    write_release_manifest,
    write_wheelhouse_lock,
)


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "bundle"
STAGE = ROOT / "dataset-stage"
COMPETITION_WHEELS = ROOT.parent / COMPETITION_SLUG / "arc_agi_3_wheels"
GENERATED_FILES = {
    "dataset-metadata.json",
    "manifest.json",
    "wheelhouse.lock.json",
}
CACHE_PATTERNS = ("__pycache__", ".pytest_cache", ".git", "*.pyc", "*.pyo")
_T = TypeVar("_T")

_OLD_GPU_CHECK = """    result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True)
    assert result.returncode == 0, f'nvidia-smi failed: {result.stderr.strip()}'
    gpu_names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert gpu_names, 'nvidia-smi did not report any CUDA GPUs.'"""
_NEW_GPU_CHECK = """    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f'nvidia-smi failed: {result.stderr.strip()}'
    gpu_records = [line.rsplit(',', 1) for line in result.stdout.splitlines() if line.strip()]
    assert all(len(record) == 2 for record in gpu_records), f'Unexpected nvidia-smi output: {result.stdout!r}'
    gpu_names = [record[0].strip() for record in gpu_records]
    compute_capabilities = [record[1].strip() for record in gpu_records]
    assert gpu_names, 'nvidia-smi did not report any CUDA GPUs.'"""
_OLD_GPU_SUCCESS = """    print(f'CUDA GPU check passed for {expected_gpu_type} x{expected_count}: {gpu_names}', flush=True)"""
_NEW_GPU_SUCCESS = """    if expected_gpu_type == 'rtx-pro-6000':
        assert compute_capabilities == ['12.0'], f'Expected compute capability 12.0, found {compute_capabilities}'
    attestation = {
        'gpu_name': gpu_names[0],
        'compute_capability': compute_capabilities[0],
        'gpu_count': len(gpu_names),
    }
    print(f'CUDA GPU check passed for {expected_gpu_type} x{expected_count}: {gpu_names}', flush=True)
    print('ARC_GPU_ATTESTATION=' + json.dumps(attestation, sort_keys=True), flush=True)"""


def _resolved_child(path: Path, root: Path, *, label: str) -> Path:
    resolved = path.resolve()
    resolved_root = root.resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise ValueError(f"{label} must be a strict child of {resolved_root}, got {resolved}")
    return resolved


def _retry_windows_fs(operation: Callable[[], _T], *, label: str, attempts: int = 12) -> _T:
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            return operation()
        except OSError as exc:
            last_error = exc
            if attempt + 1 == attempts:
                break
            time.sleep(min(2.0, 0.15 * (attempt + 1)))
    assert last_error is not None
    raise OSError(f"{label} failed after {attempts} attempts: {last_error}") from last_error


def _relative_files(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
        and ".git" not in path.parts
        and path.suffix.lower() not in {".pyc", ".pyo"}
    }


def _assert_no_stage_only_user_files(bundle: Path, stage: Path) -> None:
    if not stage.exists():
        return
    bundle_files = _relative_files(bundle)
    stage_files = _relative_files(stage)
    unexpected = sorted(stage_files - bundle_files - GENERATED_FILES)
    if unexpected:
        raise RuntimeError(
            "Refusing to replace dataset stage because it contains files not derived "
            f"from the bundle: {unexpected[:20]}"
        )


def _dataset_metadata() -> dict[str, object]:
    return {
        "title": "arc3-duck-gold-source",
        "id": "bingdongni/arc3-duck-gold-source",
        "licenses": [{"name": "other"}],
    }


def _apply_release_overrides(stage: Path) -> None:
    """Normalize generated snapshots without importing or executing pickles."""

    setup_path = stage / "setup_commands.json"
    commands = json.loads(setup_path.read_text(encoding="utf-8"))
    if not isinstance(commands, list) or not all(isinstance(item, str) for item in commands):
        raise RuntimeError("setup_commands.json must contain a string list.")
    first_matches = sum(item.count(_OLD_GPU_CHECK) for item in commands)
    second_matches = sum(item.count(_OLD_GPU_SUCCESS) for item in commands)
    already_patched = sum(item.count("ARC_GPU_ATTESTATION=") for item in commands)
    if already_patched == 0:
        if first_matches != 1 or second_matches != 1:
            raise RuntimeError(
                "GPU attestation release override drifted: "
                f"gpu_check={first_matches}, success={second_matches}"
            )
        commands = [
            item.replace(_OLD_GPU_CHECK, _NEW_GPU_CHECK).replace(_OLD_GPU_SUCCESS, _NEW_GPU_SUCCESS)
            for item in commands
        ]
        setup_path.write_text(json.dumps(commands, indent=1) + "\n", encoding="utf-8")
    elif already_patched != 1:
        raise RuntimeError(f"Expected one GPU attestation marker, found {already_patched}.")

    target_path = stage / "deploy_target.pkl"
    payload = target_path.read_bytes()
    key_offset = payload.find(b"max_runtime_s")
    if key_offset < 0:
        raise RuntimeError("deploy_target.pkl has no max_runtime_s field.")
    old_float = b"G" + struct.pack(">d", 32_400.0)
    new_float = b"G" + struct.pack(">d", 29_700.0)
    search_end = min(len(payload), key_offset + 96)
    old_offset = payload.find(old_float, key_offset, search_end)
    new_offset = payload.find(new_float, key_offset, search_end)
    if old_offset >= 0:
        payload = payload[:old_offset] + new_float + payload[old_offset + len(old_float):]
        target_path.write_bytes(payload)
    elif new_offset < 0:
        raise RuntimeError("deploy_target.pkl max_runtime_s is neither 32400 nor 29700 seconds.")


def package(
    *,
    bundle: Path = BUNDLE,
    stage: Path = STAGE,
    competition_wheels: Path = COMPETITION_WHEELS,
    root: Path = ROOT,
) -> Path:
    root = root.resolve()
    bundle = _resolved_child(bundle, root, label="bundle")
    stage = _resolved_child(stage, root, label="stage")
    competition_wheels = competition_wheels.resolve()
    if not bundle.is_dir():
        raise FileNotFoundError(f"Bundle does not exist: {bundle}")
    if bundle == stage:
        raise ValueError("Bundle and stage must be different directories.")
    _assert_no_stage_only_user_files(bundle, stage)

    temporary = Path(tempfile.mkdtemp(prefix=f".{stage.name}.build-", dir=root)).resolve()
    backup = stage.with_name(f".{stage.name}.previous")
    _resolved_child(temporary, root, label="temporary stage")
    _resolved_child(backup, root, label="stage backup")
    if backup.exists():
        raise RuntimeError(f"A previous stage backup still exists and needs inspection: {backup}")

    try:
        for item in bundle.iterdir():
            if item.name in {"__pycache__", ".pytest_cache", ".git"}:
                continue
            destination = temporary / item.name
            if item.is_dir():
                shutil.copytree(
                    item,
                    destination,
                    ignore=shutil.ignore_patterns(*CACHE_PATTERNS),
                )
            elif item.suffix.lower() not in {".pyc", ".pyo"}:
                shutil.copy2(item, destination)

        (temporary / "dataset-metadata.json").write_text(
            json.dumps(_dataset_metadata(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _apply_release_overrides(temporary)
        write_wheelhouse_lock(temporary, competition_wheels)
        write_release_manifest(temporary)

        release_checks = validate_release_tree(temporary)
        failures = [check for check in release_checks if not check.ok]
        if failures:
            rendered = "; ".join(f"{item.name}: {item.detail}" for item in failures)
            raise RuntimeError(f"Staged release hygiene failed: {rendered}")
        manifest_value = json.loads((temporary / "manifest.json").read_text(encoding="utf-8"))
        if manifest_value.get("files") != release_manifest(temporary):
            raise RuntimeError("Staged release manifest does not match staged files.")

        if stage.exists():
            _retry_windows_fs(lambda: stage.rename(backup), label="stage-to-backup rename")
        try:
            _retry_windows_fs(lambda: temporary.rename(stage), label="validated-stage promotion")
        except BaseException:
            if backup.exists() and not stage.exists():
                _retry_windows_fs(lambda: backup.rename(stage), label="stage rollback")
            raise
        if backup.exists():
            try:
                _retry_windows_fs(lambda: shutil.rmtree(backup), label="old-stage cleanup")
            except OSError as exc:
                print(f"warning: validated stage is active but old backup remains at {backup}: {exc}")
    finally:
        if temporary.exists():
            try:
                _retry_windows_fs(lambda: shutil.rmtree(temporary), label="temporary-stage cleanup")
            except OSError as exc:
                print(f"warning: preserving generated temporary stage for inspection at {temporary}: {exc}")

    total = sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
    print(f"staged {stage} ({total / 1e6:.1f} MB)")
    return stage


def main() -> None:
    package()


if __name__ == "__main__":
    main()

"""Recursively push the authoritative stage tree to the Kaggle source dataset.

Why this exists: kaggle-cli 1.7.4.5's `datasets version` walks only the TOP
level of -p (os.listdir) and skips directories unless --dir-mode zip/tar is
given. Two 2026-08-15 pushes with the default therefore replaced the dataset
file set with just the 11 top-level files, dropping the src/ tree and killing
the kernel at cell 4 (FileNotFoundError on bundle_dir/"src").

This script reuses the CLI's own upload/commit pipeline (blob tokens,
resumable context, version request) and only replaces the directory walk
with a recursive one that honors .kaggleignore patterns. The resulting
dataset keeps the real per-file src/ layout the notebook expects.

Usage (WSL):
    KAGGLE_API_TOKEN=... python3 push_dataset.py <stage_dir> "<version notes>"
"""
from __future__ import annotations

import fnmatch
import os
import sys
from pathlib import Path


def _ignore_matcher(folder: Path):
    patterns: list[str] = []
    ignore = folder / ".kaggleignore"
    if ignore.is_file():
        patterns = [
            line.strip()
            for line in ignore.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    def ignored(rel_posix: str) -> bool:
        parts = rel_posix.split("/")
        for pattern in patterns:
            if fnmatch.fnmatch(rel_posix, pattern) or fnmatch.fnmatch(
                Path(rel_posix).name, pattern
            ):
                return True
            # Also honor dir-level patterns against every ancestor.
            for depth in range(1, len(parts)):
                if fnmatch.fnmatch("/".join(parts[:depth]), pattern):
                    return True
        return False

    return ignored


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    folder = Path(sys.argv[1]).resolve()
    notes = sys.argv[2]
    if not (folder / "dataset-metadata.json").is_file():
        raise SystemExit(f"No dataset-metadata.json under {folder}")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    metadata_names = {
        api.DATASET_METADATA_FILE,
        getattr(api, "OLD_DATASET_METADATA_FILE", "dataset-metadata.json.old"),
    }
    ignored = _ignore_matcher(folder)

    def recursive_upload_files(
        self, request, resources, folder_arg, blob_type, upload_context, quiet=False, dir_mode="skip"
    ):
        # Sequential upload of ~1000 files outlasts blob-token TTL (the
        # 2026-08-15 first attempt took ~75 min and the commit was rejected
        # with 400). Parallelize with per-worker contexts so every token is
        # minutes old at commit time.
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from kaggle.api.kaggle_api_extended import ResumableUploadContext

        root = str(folder_arg)
        jobs: list[tuple[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in {"__pycache__", ".git", ".pytest_cache"}
                and not fnmatch.fnmatch(d, "*.egg-info")
            ]
            for filename in sorted(filenames):
                if filename in metadata_names or filename == ".kaggleignore":
                    continue
                full = os.path.join(dirpath, filename)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                if ignored(rel):
                    continue
                jobs.append((rel, full))

        print(f"uploading {len(jobs)} files with 8 workers...", flush=True)
        lock = threading.Lock()
        done = [0]
        errors: list[str] = []

        def work(job):
            rel, full = job
            # NOTE: with no_resume=True the context's __enter__ returns None
            # (upstream quirk), so construct it directly and skip the with-block.
            ctx = ResumableUploadContext(no_resume=True)
            upload_file = self._upload_file(rel, full, blob_type, ctx, True, resources)
            with lock:
                if upload_file is not None:
                    request.files.append(upload_file)
                else:
                    errors.append(rel)
                done[0] += 1
                if done[0] % 100 == 0:
                    print(f"uploaded {done[0]}/{len(jobs)}...", flush=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(work, jobs))
        print(f"recursive upload complete: {len(request.files)} files, {len(errors)} failed", flush=True)
        if errors:
            raise SystemExit("upload failures: " + ", ".join(errors[:10]))

    KaggleApi.upload_files = recursive_upload_files
    try:
        api.dataset_create_version(str(folder), notes, quiet=False)
    except Exception as exc:  # noqa: BLE001 - surface the server's rejection body
        body = getattr(getattr(exc, "response", None), "text", "")
        print(f"COMMIT FAILED: {type(exc).__name__}: {exc}", flush=True)
        if body:
            print(f"RESPONSE BODY: {body[:2000]}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

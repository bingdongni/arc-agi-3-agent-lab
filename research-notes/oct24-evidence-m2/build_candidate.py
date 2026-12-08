from __future__ import annotations

import base64
import bz2
import hashlib
import io
import json
import tarfile
import zlib
from pathlib import Path

BASE_DIR = Path("D:/Kaggle/arc3-final-research/nb/dfranzen_arc-agi-3-milestone-2-solution")
BASE_NOTEBOOK = BASE_DIR / "arc-agi-3-milestone-2-solution.ipynb"
BASE_KERNEL = BASE_DIR / "kernel-metadata.json"
OUT_DIR = Path("D:/Kaggle/arc3-evidence-m2-v1/experiment")
OUT_NOTEBOOK = OUT_DIR / "arc3-evidence-m2-v1.ipynb"
OUT_KERNEL = OUT_DIR / "kernel-metadata.json"
SOURCE_ROOT = Path("D:/Kaggle/arc3-evidence-source-v1/ARC3-Inference")

GPU_GUARD = (
    "\n_gpu_probe = subprocess.run(\n"
    "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],\n"
    "    capture_output=True, text=True, check=True, timeout=30,\n"
    ")\n"
    "print(f'evidence_m2: GPU={_gpu_probe.stdout.strip()}', flush=True)\n"
    "_gpu_name, _gpu_memory = [part.strip() for part in _gpu_probe.stdout.strip().split(',', 1)]\n"
    "_gpu_memory_mib = int(''.join(ch for ch in _gpu_memory if ch.isdigit()))\n"
    "if 'rtx' not in _gpu_name.lower() or '6000' not in _gpu_name or _gpu_memory_mib < 90000:\n"
    "    raise RuntimeError(f'Wrong GPU for this candidate: {_gpu_name} {_gpu_memory_mib} MiB')\n"
)

SOURCE_INSTALL = """# Replace the stock source with the complete dfranzen-M2 final source plus the
# lossless evidence layer. The source is embedded and verified, so no runtime
# harness patch or external source dataset is needed.
BUNDLE_DIR = Path('/kaggle/taaf-kaggle-source-share')
shutil.rmtree(BUNDLE_DIR, ignore_errors=True)
shutil.copytree(ORIG_BUNDLE_DIR, BUNDLE_DIR)
TARGET_SOURCE = BUNDLE_DIR / 'src' / 'ARC3-Inference'
_install_evidence_source(TARGET_SOURCE)
print(f'evidence_m2: embedded source installed at {TARGET_SOURCE}', flush=True)
"""

PREFLIGHT = """from pathlib import Path
import tempfile
import time
import inference.evidence_memory as _evidence
import inference.agent.python_tool_sandbox as _sandbox
from inference.agent.tool_agent import _build_system_prompt

_source_root = (BUNDLE_DIR / 'src' / 'ARC3-Inference').resolve()
_module_path = Path(_evidence.__file__).resolve()
if _source_root not in _module_path.parents:
    raise RuntimeError(f'Evidence module escaped installed source: {_module_path}')
if not _evidence.evidence_memory_enabled():
    raise RuntimeError('Evidence memory flag is not active')
if 'inspect_evidence' not in _sandbox._SANDBOX_BOOTSTRAP:
    raise RuntimeError('Sandbox evidence RPC is missing')
if 'Lossless episode evidence' not in _build_system_prompt(tool_output_tokens=3072):
    raise RuntimeError('Evidence prompt is missing')
with tempfile.TemporaryDirectory(dir=WORKING_DIR) as _tmp:
    with _evidence.EvidenceMemory(Path(_tmp) / 'smoke.sqlite', min_free_bytes=0) as _memory:
        _memory.record_initial(
            frames=[[[0, 1], [2, 3]]],
            level=1,
            attempt=0,
            status='NOT_FINISHED',
            available_actions=['ACTION1'],
            created_ns=time.time_ns(),
        )
        _memory.verify_integrity()
print('evidence_m2: preflight verified', flush=True)
"""

SUBMISSION_MODE_HELPERS = """def _configure_competition_run(benchmark, live_games):
    if not live_games:
        raise RuntimeError('Competition Arcade exposed zero live environments.')
    benchmark.games = live_games
    benchmark.n_passes = 1
    benchmark.game_weights = None
    return {'games': len(live_games), 'passes': 1}


def _clear_offline_submission_file(working_dir):
    submission_path = Path(working_dir) / 'submission.parquet'
    if submission_path.exists():
        if not submission_path.is_file():
            raise RuntimeError(f'Expected a submission file, found a non-file: {submission_path}')
        submission_path.unlink()
        return True
    return False


_clear_stale_submission_file = _clear_offline_submission_file
"""

COMPETITION_BLOCK = """if TRUE_SUBMISSION:
    # Real submission: play the live competition Arcade served by the Kaggle gateway.
    os.environ.setdefault("ARC_API_KEY", "test-key-123")
    os.environ.setdefault("ARC_BASE_URL", "http://gateway:8001/")
    # The gateway boots asynchronously; wait before swapping in its game list.
    _wait_for_gateway(os.environ["ARC_BASE_URL"])
    bm.games = _competition_games()
else:
    # Interactive run: play the bundled competition environments offline.
    # The competition's environment files ship alongside the wheelhouse in the competition dataset.
    competition_env_files = str(Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels").parent / "environment_files")
    bm.games = _offline_games(competition_env_files)
"""


def submission_mode_helpers_source() -> str:
    return SUBMISSION_MODE_HELPERS


def patch_submission_run_cell(source: str) -> str:
    marker = "print('Starting benchmark...')\n"
    if source.count(marker) != 1:
        raise RuntimeError("Benchmark run cell start marker changed")
    source = source.replace(marker, marker + "\n" + SUBMISSION_MODE_HELPERS + "\n", 1)

    try:
        competition_start = source.index(
            "if TRUE_SUBMISSION:\n", source.index("def _competition_games")
        )
        competition_end = source.index("# Outside a real submission", competition_start)
    except ValueError as exc:
        raise RuntimeError("dfranzen competition game-selection block changed") from exc
    replacement = """# Never let an earlier offline placeholder survive into a competition rerun.
_clear_offline_submission_file(WORKING_DIR)

if TRUE_SUBMISSION:
    # A scored run must use the live Kaggle gateway, not bundled public demo levels.
    os.environ.setdefault("ARC_API_KEY", "test-key-123")
    os.environ.setdefault("ARC_BASE_URL", "http://gateway:8001/")
    _wait_for_gateway(os.environ["ARC_BASE_URL"])
    _competition_run = _configure_competition_run(bm, _competition_games())
    print(
        f"competition run configuration: games={_competition_run['games']} "
        f"passes={_competition_run['passes']}",
        flush=True,
    )
else:
    # Interactive runs are diagnostics only; they never create a competition artifact.
    competition_env_files = str(Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels").parent / "environment_files")
    bm.games = _offline_games(competition_env_files)
"""
    source = source[:competition_start] + replacement + "\n\n" + source[competition_end:]

    benchmark_start = source.index("# Play the benchmark; teardown commands run even if the run raises.")
    source = source[:benchmark_start] + """# A normal notebook run is a fast commit pass that creates the required
# output artifact. The competition rerun is the only path that spends GPU time.
if TRUE_SUBMISSION:
    await bm.run(
        soft_end_time=soft_end,
        runtime_environment=target,
        minimal_diagnostics=True,
    )
else:
    import pandas as pd

    pd.DataFrame(
        [["1_0", "1", True, 1]],
        columns=["row_id", "game_id", "end_of_game", "score"],
    ).to_parquet(WORKING_DIR / "submission.parquet", index=False)
    print('commit-only placeholder created; competition rerun will replace it', flush=True)
"""

    if "submission.parquet" in source and "_clear_offline_submission_file" not in source:
        raise RuntimeError("Unreviewed submission artifact writer remains in the run cell")
    return source


def patch_server_startup_settings_cell(source: str) -> str:
    """Give model startup its own generous timeout."""
    timeout_marker = "SERVER_STARTUP_TIMEOUT = 12 * 60\n"
    if source.count(timeout_marker) != 1:
        raise RuntimeError("server startup timeout marker changed")
    return source.replace(
        timeout_marker,
        "SERVER_STARTUP_TIMEOUT = 2 * 60 * 60\n",
        1,
    )


def patch_server_startup_wait_cell(source: str) -> str:
    """Time health polling from launch and fail closed if it never succeeds."""
    old_loop = """url, t0 = f\"http://127.0.0.1:{SERVED_MODEL_PORT}/health\", time.time()
last_report = -30
while time.time() - NOTEBOOK_START_TIME < SERVER_STARTUP_TIMEOUT:
    if proc.poll() is not None:
        show_log_tail()
        break
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            if r.status == 200:
                print(f\"\\nREADY after {int(time.time()-t0)}s -> {url.replace('/health','/v1')}\")
                break
    except Exception:
        pass
    elapsed = int(time.time()-t0)
    if elapsed-last_report >= 30:
        print(f\"  {elapsed}s ...\", flush=True); last_report=elapsed
    time.sleep(3)
else:
    print(f\"\\nDEADLINE at {int(time.time()-NOTEBOOK_START_TIME)}s from notebook start; \"
          f\"releasing the benchmark with the server still loading\")
"""
    old_loop = old_loop.rstrip("\n")
    if source.count(old_loop) != 1:
        raise RuntimeError("server health wait block changed")
    new_loop = """url, t0 = f\"http://127.0.0.1:{SERVED_MODEL_PORT}/health\", time.time()
last_report = -30
server_health_ready = False
while time.time() - t0 < SERVER_STARTUP_TIMEOUT:
    if proc.poll() is not None:
        show_log_tail()
        break
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            if r.status == 200:
                server_health_ready = True
                print(f\"\\nREADY after {int(time.time()-t0)}s -> {url.replace('/health','/v1')}\")
                break
    except Exception:
        pass
    elapsed = int(time.time()-t0)
    if elapsed-last_report >= 30:
        print(f\"  {elapsed}s ...\", flush=True); last_report=elapsed
    time.sleep(3)

if not server_health_ready:
    raise RuntimeError(
        f\"Inference server did not become healthy within {SERVER_STARTUP_TIMEOUT}s\"
    )
"""
    return source.replace(old_loop, new_loop, 1)


def build_execution_driver(code_cell_sources: list[str]) -> str:
    if not code_cell_sources:
        raise RuntimeError("Candidate notebook has no executable code cells")
    packed_cells = zlib.compress(
        json.dumps(code_cell_sources, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        ),
        level=9,
    )
    cells_b85 = base64.b85encode(packed_cells).decode("ascii")
    return (
        "# Kaggle runs this same cell once for a fast commit and again for scoring.\n"
        "# The commit path creates only the required placeholder; scoring unpacks and\n"
        "# executes the full verified notebook cells against the live competition gateway.\n"
        "import base64\n"
        "import json\n"
        "import os\n"
        "import zlib\n"
        "from pathlib import Path\n"
        f"_CANDIDATE_CELLS_B85 = {cells_b85!r}\n"
        "_RERUN_FLAG = os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower()\n"
        "_KERNEL_RUN_TYPE = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '').strip().lower()\n"
        "_IS_COMPETITION_RERUN = _RERUN_FLAG in {'1', 'true'} or _KERNEL_RUN_TYPE == 'batch'\n"
        "if _IS_COMPETITION_RERUN:\n"
        "    # Some Kaggle scored runs report Batch without the legacy rerun flag.\n"
        "    # Normalize it before the embedded notebook cells inspect the flag.\n"
        "    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'\n"
        "print('arc3 run mode: ' + ('competition' if _IS_COMPETITION_RERUN else 'commit') + "
        "f' (kernel_type={_KERNEL_RUN_TYPE or \"unset\"})', flush=True)\n"
        "if not _IS_COMPETITION_RERUN:\n"
        "    import pandas as pd\n"
        "    _working_dir = Path('/kaggle/working')\n"
        "    _working_dir.mkdir(parents=True, exist_ok=True)\n"
        "    pd.DataFrame(\n"
        "        [[\"1_0\", \"1\", True, 1]],\n"
        "        columns=[\"row_id\", \"game_id\", \"end_of_game\", \"score\"],\n"
        "    ).to_parquet(_working_dir / 'submission.parquet', index=False)\n"
        "    print('commit-only placeholder created; scoring rerun will use the live competition gateway', flush=True)\n"
        "else:\n"
        "    _ip = get_ipython()\n"
        "    if _ip is None:\n"
        "        raise RuntimeError('Competition rerun requires the IPython notebook runtime')\n"
        "    _candidate_cells = json.loads(zlib.decompress(base64.b85decode(_CANDIDATE_CELLS_B85)))\n"
        "    print(f'Executing {len(_candidate_cells)} verified candidate cells in competition mode', flush=True)\n"
        "    for _cell_index, _cell_source in enumerate(_candidate_cells):\n"
        "        _result = _ip.run_cell(_cell_source, store_history=False)\n"
        "        if _result.error_before_exec is not None:\n"
        "            raise RuntimeError(f'Candidate cell {_cell_index} failed before execution') from _result.error_before_exec\n"
        "        if _result.error_in_exec is not None:\n"
        "            raise RuntimeError(f'Candidate cell {_cell_index} failed during execution') from _result.error_in_exec\n"
        "    print('All competition candidate cells completed', flush=True)\n"
    )


def source_archive() -> tuple[str, str]:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for path in sorted(p for p in SOURCE_ROOT.rglob("*") if p.is_file()):
            payload = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(SOURCE_ROOT).as_posix())
            info.size = len(payload)
            info.mode = 0o644
            info.mtime = 0
            archive.addfile(info, io.BytesIO(payload))
    compressed = bz2.compress(raw.getvalue(), compresslevel=9)
    return (
        base64.b85encode(compressed).decode("ascii"),
        hashlib.sha256(compressed).hexdigest(),
    )


def archive_cell(archive_b85: str, archive_sha256: str) -> str:
    return (
        "import base64\n"
        "import bz2\n"
        "import hashlib\n"
        "import io\n"
        "import shutil\n"
        "import tarfile\n"
        "from pathlib import Path\n"
        "\n"
        f"_EVIDENCE_SOURCE_ARCHIVE_B85 = {archive_b85!r}\n"
        f"_EVIDENCE_SOURCE_ARCHIVE_SHA256 = {archive_sha256!r}\n"
        "\n"
        "def _install_evidence_source(target: Path) -> None:\n"
        "    compressed = base64.b85decode(_EVIDENCE_SOURCE_ARCHIVE_B85)\n"
        "    if hashlib.sha256(compressed).hexdigest() != _EVIDENCE_SOURCE_ARCHIVE_SHA256:\n"
        "        raise RuntimeError('Embedded source archive hash mismatch')\n"
        "    payload = bz2.decompress(compressed)\n"
        "    shutil.rmtree(target, ignore_errors=True)\n"
        "    target.mkdir(parents=True)\n"
        "    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:') as archive:\n"
        "        archive.extractall(target, filter='data')\n"
        "    if not (target / 'inference/framework/solver.py').is_file():\n"
        "        raise RuntimeError('Embedded source tree is incomplete')\n"
    )


def strip_outputs(cell: dict) -> dict:
    cell = dict(cell)
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    return cell


def main() -> None:
    archive_b85, archive_sha256 = source_archive()
    notebook = json.loads(BASE_NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    if "git\", \"apply\"" not in "".join(cells[4]["source"]):
        raise RuntimeError("dfranzen harness setup cell changed")
    new_cells: list[dict] = []
    for index, cell in enumerate(cells):
        if index == 2:
            continue
        cell = strip_outputs(cell)
        source = "".join(cell.get("source", []))
        if index == 1:
            cell["source"] = (
                "## 0. Complete M2 source\n"
                "Install the full dfranzen-M2 final source tree from a dedicated dataset. "
                "The stock bundle is replaced rather than patched at runtime.\n"
            )
        if index == 4:
            source = source.replace(
                "import subprocess\n",
                "import shutil\nimport subprocess\n",
                1,
            )
            old_block = """# Apply harness patch
BUNDLE_DIR = Path('/kaggle/taaf-kaggle-source-share')
!rm -Rf $BUNDLE_DIR
!cp -a $ORIG_BUNDLE_DIR $BUNDLE_DIR
subprocess.run(["git", "apply", "--include=ARC3-Inference/*", "-v", "/kaggle/harness-changes.patch"], cwd=f"{BUNDLE_DIR}/src", check=True)
print('harness patch applied successfully')
"""
            if source.count(old_block) != 1:
                raise RuntimeError("dfranzen harness patch block changed")
            source = source.replace(old_block, SOURCE_INSTALL)
            source = source.replace(
                "    'EXPOSE_UNDO': 'on',\n}",
                "    'EXPOSE_UNDO': 'on',\n"
                "    'ARC3_EVIDENCE_MEMORY': '1',\n"
                "    'ARC3_EVIDENCE_MAX_DB_BYTES': str(64 * 1024 * 1024),\n"
                "    'ARC3_EVIDENCE_MIN_FREE_BYTES': str(1024 * 1024 * 1024),\n}",
            )
            source += GPU_GUARD
            source = patch_server_startup_settings_cell(source)
            cell["source"] = source
        if "url, t0 = f\"http://127.0.0.1:{SERVED_MODEL_PORT}/health\"" in source:
            cell["source"] = patch_server_startup_wait_cell(source)
        if "print('Starting benchmark...')" in source:
            cell["source"] = patch_submission_run_cell(source)
        new_cells.append(cell)
        if index == 3:
            new_cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "evidence-m2-source-archive",
                    "metadata": {},
                    "outputs": [],
                    "source": archive_cell(archive_b85, archive_sha256),
                }
            )
        if index == 10:
            new_cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "evidence-m2-preflight",
                    "metadata": {},
                    "outputs": [],
                    "source": PREFLIGHT,
                }
            )
    code_cell_sources = [
        "".join(cell.get("source", []))
        for cell in new_cells
        if cell.get("cell_type") == "code"
    ]
    driver_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "arc3-execution-driver",
        "metadata": {},
        "outputs": [],
        "source": build_execution_driver(code_cell_sources),
    }
    # Keep the narrative markdown visible, but execute only the guarded driver.
    notebook["cells"] = [
        cell for cell in new_cells if cell.get("cell_type") == "markdown"
    ] + [driver_cell]
    kaggle_metadata = notebook.setdefault("metadata", {}).setdefault("kaggle", {})
    kaggle_metadata["accelerator"] = "NvidiaRtxPro6000"
    kaggle_metadata["isGpuEnabled"] = True
    kaggle_metadata["isInternetEnabled"] = False
    notebook["metadata"]["arc3_evidence_m2"] = {
        "base": "dfranzen/arc-agi-3-milestone-2-solution",
        "source_archive_sha256": archive_sha256,
        "source_files": 51,
        "candidate_change": "lossless evidence layer; competition-only one-pass gateway execution; launch-relative two-hour model health gate; no offline submission placeholder",
        "control": "recent public dfranzen 4-pass offline run",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NOTEBOOK.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    kernel = json.loads(BASE_KERNEL.read_text(encoding="utf-8"))
    kernel.pop("id_no", None)
    dataset_sources = list(kernel.get("dataset_sources") or [])
    kernel.update(
        {
            "id": "bingdongni/arc3-evidence-m2-v1",
            "title": "arc3 evidence m2 v1",
            "code_file": OUT_NOTEBOOK.name,
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": False,
            "dataset_sources": dataset_sources,
            "machine_shape": "NvidiaRtxPro6000",
        }
    )
    OUT_KERNEL.write_text(
        json.dumps(kernel, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "notebook": str(OUT_NOTEBOOK),
                "cells": len(notebook["cells"]),
                "nested_code_cells": len(code_cell_sources),
                "bytes": OUT_NOTEBOOK.stat().st_size,
                "dataset_sources": dataset_sources,
                "model_sources": kernel.get("model_sources"),
                "docker_image": kernel.get("docker_image"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

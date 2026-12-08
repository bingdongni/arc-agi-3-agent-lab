import json
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

import build


def _generated(tmp_path):
    out = tmp_path / "dist"
    build.build_candidate(Path(__file__).parents[1], out)
    return out / build.NOTEBOOK_NAME


def _execute(path, tmp_path, extra):
    notebook = nbformat.read(path, as_version=4)
    notebook.cells.insert(0, nbformat.v4.new_code_cell(source=(
        "import os\n"
        "for key in ('KAGGLE_IS_COMPETITION_RERUN','ARC_BASE_URL','ARC3_RUN_MODE'):\n"
        "    os.environ.pop(key, None)\n"
        f"os.environ['ARC3_WORKING_DIR'] = {str(tmp_path / 'working')!r}\n"
    )))
    notebook.cells.extend(nbformat.v4.new_code_cell(source=source) for source in extra)
    client = NotebookClient(notebook, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}})
    client.execute()


def test_generated_candidate_runs_real_kernel_and_preserves_async_order(tmp_path):
    path = _generated(tmp_path)
    marker = tmp_path / "success.txt"
    _execute(path, tmp_path, [
        "events = []\nasync def synthetic():\n    import asyncio\n    await asyncio.sleep(0)\n    events.append('finished')\nawait execute_cells(['await synthetic()'], globals())",
        f"from pathlib import Path\nassert events == ['finished']\nPath(r'{marker}').write_text('next')",
    ])
    assert marker.read_text() == "next"


def test_generated_candidate_async_failure_stops_later_cell(tmp_path):
    path = _generated(tmp_path)
    marker = tmp_path / "should-not-exist.txt"
    with pytest.raises(CellExecutionError, match='synthetic failure'):
        _execute(path, tmp_path, [
            "async def failing_benchmark():\n    import asyncio\n    await asyncio.sleep(0)\n    raise RuntimeError('synthetic failure')\nawait execute_cells(['await failing_benchmark()'], globals())",
            f"Path(r'{marker}').write_text('bad')",
        ])
    assert not marker.exists()

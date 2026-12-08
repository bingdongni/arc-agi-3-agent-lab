from __future__ import annotations

import json
import sys
import tempfile
import unittest
import ast
import base64
import os
import zlib
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import build_candidate  # noqa: E402


class SubmissionModeTests(unittest.TestCase):
    @staticmethod
    def unpack_nested_sources(driver: str) -> list[str]:
        encoded_line = next(
            line
            for line in driver.splitlines()
            if line.startswith("_CANDIDATE_CELLS_B85 = ")
        )
        encoded = ast.literal_eval(encoded_line.split("= ", 1)[1])
        return json.loads(zlib.decompress(base64.b85decode(encoded)))

    def test_execution_driver_keeps_quick_commit_separate_from_full_scoring_cells(self) -> None:
        nested_sources = [
            "print('model setup')\n",
            "if TRUE_SUBMISSION:\n    bm.n_passes = 1\nawait bm.run()\n",
        ]
        driver = build_candidate.build_execution_driver(nested_sources)
        compile(driver, "execution-driver", "exec")

        self.assertEqual(self.unpack_nested_sources(driver), nested_sources)
        self.assertIn("if not _IS_COMPETITION_RERUN:", driver)
        self.assertIn("else:\n    _ip = get_ipython()", driver)
        self.assertIn("submission.parquet", driver)
        self.assertIn("_ip.run_cell(_cell_source, store_history=False)", driver)

    def test_batch_run_without_competition_flag_executes_live_cells(self) -> None:
        """A Kaggle Batch scoring rerun must not silently emit the commit placeholder."""
        nested_sources = [
            "calls.append('first')\n",
            "assert os.environ.get('KAGGLE_IS_COMPETITION_RERUN') == '1'\n"
            "calls.append('second')\n",
        ]
        driver = build_candidate.build_execution_driver(nested_sources)
        compile(driver, "execution-driver", "exec")

        with tempfile.TemporaryDirectory() as temporary_directory:
            working_dir = Path(temporary_directory)
            driver = driver.replace(
                "Path('/kaggle/working')",
                f"Path({str(working_dir)!r})",
            )
            # The fake only replaces parquet serialization in the wrong branch;
            # the driver and its run-mode decision remain real.
            class FakeFrame:
                def to_parquet(self, path, index=False):
                    Path(path).write_bytes(b"commit-placeholder")

            class FakePandas:
                @staticmethod
                def DataFrame(*args, **kwargs):
                    return FakeFrame()

            calls = []
            namespace = {"_fake_pd": FakePandas, "calls": calls}
            driver = driver.replace("    import pandas as pd\n", "    pd = _fake_pd\n")

            class FakeIPython:
                def run_cell(self, source, store_history=False):
                    try:
                        exec(source, namespace)
                    except Exception as exc:
                        return SimpleNamespace(error_before_exec=None, error_in_exec=exc)
                    return SimpleNamespace(error_before_exec=None, error_in_exec=None)

            old_rerun = os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
            old_run_type = os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
            os.environ["KAGGLE_KERNEL_RUN_TYPE"] = "Batch"
            namespace["get_ipython"] = lambda: FakeIPython()
            try:
                exec(driver, namespace)
            finally:
                if old_rerun is not None:
                    os.environ["KAGGLE_IS_COMPETITION_RERUN"] = old_rerun
                else:
                    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
                if old_run_type is None:
                    os.environ.pop("KAGGLE_KERNEL_RUN_TYPE", None)
                else:
                    os.environ["KAGGLE_KERNEL_RUN_TYPE"] = old_run_type

            self.assertEqual(calls, ["first", "second"])
            self.assertFalse((working_dir / "submission.parquet").exists())

    def test_generated_candidate_notebook_has_valid_code_cells_and_metadata(self) -> None:
        candidate = json.loads(
            build_candidate.OUT_NOTEBOOK.read_text(encoding="utf-8")
        )
        code_cells = [
            "".join(cell.get("source", []))
            for cell in candidate["cells"]
            if cell.get("cell_type") == "code"
        ]
        self.assertEqual(len(code_cells), 1)
        driver = code_cells[0]
        compile(driver, "candidate-execution-driver", "exec")
        nested_sources = self.unpack_nested_sources(driver)
        startup_settings = next(
            source
            for source in nested_sources
            if "SERVER_STARTUP_TIMEOUT = 2 * 60 * 60" in source
        )
        startup_wait = next(
            source
            for source in nested_sources
            if "server_health_ready = False" in source
        )
        self.assertIn("SERVER_STARTUP_TIMEOUT = 2 * 60 * 60", startup_settings)
        self.assertIn("while time.time() - t0 < SERVER_STARTUP_TIMEOUT:", startup_wait)
        self.assertIn("if not server_health_ready:", startup_wait)
        for index, source in enumerate(nested_sources):
            try:
                compile(source, f"nested-candidate-cell-{index}", "exec")
            except SyntaxError:
                if "await" not in source:
                    raise
                compile(
                    "async def _nested_candidate_cell():\n"
                    + "\n".join(f"    {line}" for line in source.splitlines()),
                    f"nested-async-candidate-cell-{index}",
                    "exec",
                )
        run_cell = next(
            source
            for source in nested_sources
            if "print('Starting benchmark...')" in source
        )
        self.assertIn("_configure_competition_run(bm, _competition_games())", run_cell)
        self.assertIn("benchmark.n_passes = 1", run_cell)
        self.assertIn("_clear_offline_submission_file(WORKING_DIR)", run_cell)
        self.assertIn('if TRUE_SUBMISSION:', run_cell)
        self.assertIn('if not TRUE_SUBMISSION:', run_cell)
        self.assertIn('to_parquet(WORKING_DIR / "submission.parquet"', run_cell)
        metadata = candidate["metadata"]["kaggle"]
        self.assertEqual(metadata["accelerator"], "NvidiaRtxPro6000")
        self.assertTrue(metadata["isGpuEnabled"])
        self.assertFalse(metadata["isInternetEnabled"])

    def test_competition_mode_forces_one_pass_over_the_live_game_list(self) -> None:
        self.assertTrue(
            hasattr(build_candidate, "submission_mode_helpers_source"),
            "the candidate needs tested helpers for competition run configuration",
        )
        namespace = {"Path": Path}
        exec(build_candidate.submission_mode_helpers_source(), namespace)
        benchmark = SimpleNamespace(
            games=["offline-a", "offline-b"],
            n_passes=4,
            game_weights={"offline-a": 1.0},
        )

        configured = namespace["_configure_competition_run"](
            benchmark, ["live-a", "live-b", "live-c"]
        )

        self.assertEqual(benchmark.games, ["live-a", "live-b", "live-c"])
        self.assertEqual(benchmark.n_passes, 1)
        self.assertIsNone(benchmark.game_weights)
        self.assertEqual(configured, {"games": 3, "passes": 1})

    def test_competition_mode_rejects_an_empty_live_game_list(self) -> None:
        self.assertTrue(hasattr(build_candidate, "submission_mode_helpers_source"))
        namespace = {"Path": Path}
        exec(build_candidate.submission_mode_helpers_source(), namespace)
        benchmark = SimpleNamespace(games=[], n_passes=4, game_weights=None)

        with self.assertRaisesRegex(RuntimeError, "zero live environments"):
            namespace["_configure_competition_run"](benchmark, [])

    def test_offline_run_removes_stale_submission_artifact_without_touching_other_files(self) -> None:
        self.assertTrue(hasattr(build_candidate, "submission_mode_helpers_source"))
        namespace = {"Path": Path}
        exec(build_candidate.submission_mode_helpers_source(), namespace)
        with tempfile.TemporaryDirectory() as temporary_directory:
            working_dir = Path(temporary_directory)
            placeholder = working_dir / "submission.parquet"
            unrelated = working_dir / "summary.txt"
            placeholder.write_bytes(b"stale placeholder")
            unrelated.write_text("offline diagnostics", encoding="utf-8")

            namespace["_clear_offline_submission_file"](working_dir)

            self.assertFalse(placeholder.exists())
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "offline diagnostics")

    def test_candidate_run_cell_never_writes_an_offline_placeholder(self) -> None:
        self.assertTrue(
            hasattr(build_candidate, "patch_submission_run_cell"),
            "the candidate builder needs an explicit, checked submission-mode patch",
        )
        base_notebook = json.loads(build_candidate.BASE_NOTEBOOK.read_text(encoding="utf-8"))
        run_cell = next(
            cell
            for cell in base_notebook["cells"]
            if "print('Starting benchmark...')" in "".join(cell.get("source", []))
        )

        patched_source = build_candidate.patch_submission_run_cell(
            "".join(run_cell["source"])
        )
        compile(
            "async def _candidate_run_cell():\n"
            + "\n".join(f"    {line}" for line in patched_source.splitlines()),
            "candidate-submission-run-cell",
            "exec",
        )

        self.assertIn("_configure_competition_run(bm, _competition_games())", patched_source)
        self.assertIn("_clear_offline_submission_file(WORKING_DIR)", patched_source)
        self.assertIn("if TRUE_SUBMISSION:", patched_source)
        self.assertIn("await bm.run(", patched_source)
        self.assertIn("if not TRUE_SUBMISSION:", patched_source)
        self.assertIn("to_parquet(WORKING_DIR / \"submission.parquet\"", patched_source)
        self.assertIn("commit-only placeholder created", patched_source)
        self.assertIn("competition run configuration: games=", patched_source)

    def test_server_health_wait_is_timed_from_launch_and_fails_closed(self) -> None:
        self.assertTrue(
            hasattr(build_candidate, "patch_server_startup_settings_cell"),
            "the candidate builder needs a checked server-readiness timeout patch",
        )
        self.assertTrue(hasattr(build_candidate, "patch_server_startup_wait_cell"))
        base_notebook = json.loads(
            build_candidate.BASE_NOTEBOOK.read_text(encoding="utf-8")
        )
        settings_cell = next(
            cell
            for cell in base_notebook["cells"]
            if "SERVER_STARTUP_TIMEOUT = 12 * 60" in "".join(cell.get("source", []))
        )
        wait_cell = next(
            cell
            for cell in base_notebook["cells"]
            if "url, t0 = f\"http://127.0.0.1:{SERVED_MODEL_PORT}/health\"" in "".join(
                cell.get("source", [])
            )
        )

        patched_settings = build_candidate.patch_server_startup_settings_cell(
            "".join(settings_cell["source"])
        )
        patched_wait = build_candidate.patch_server_startup_wait_cell(
            "".join(wait_cell["source"])
        )
        compile(patched_wait, "candidate-server-startup-wait", "exec")

        self.assertIn("SERVER_STARTUP_TIMEOUT = 2 * 60 * 60", patched_settings)
        self.assertIn("while time.time() - t0 < SERVER_STARTUP_TIMEOUT:", patched_wait)
        self.assertIn("server_health_ready = False", patched_wait)
        self.assertIn("server_health_ready = True", patched_wait)
        self.assertIn("if not server_health_ready:", patched_wait)
        self.assertIn("raise RuntimeError(", patched_wait)
        self.assertNotIn(
            "while time.time() - NOTEBOOK_START_TIME < SERVER_STARTUP_TIMEOUT:", patched_wait,
        )


if __name__ == "__main__":
    unittest.main()

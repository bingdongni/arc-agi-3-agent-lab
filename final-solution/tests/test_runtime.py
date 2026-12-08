import asyncio
import contextlib
import http.server
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from release import runtime


class ModeTests(unittest.TestCase):
    def test_batch_without_gateway_is_commit(self):
        self.assertEqual(runtime.detect_mode({'KAGGLE_KERNEL_RUN_TYPE': 'Batch'}, runtime.GatewayState.ABSENT), runtime.RunMode.COMMIT)

    def test_official_rerun_flag_selects_scoring(self):
        self.assertEqual(runtime.detect_mode({'KAGGLE_IS_COMPETITION_RERUN': 'true'}, runtime.GatewayState.ABSENT), runtime.RunMode.SCORING)

    def test_answering_gateway_selects_scoring(self):
        self.assertEqual(runtime.detect_mode({}, runtime.GatewayState.READY), runtime.RunMode.SCORING)

    def test_present_unready_gateway_cannot_create_placeholder(self):
        with self.assertRaisesRegex(RuntimeError, 'gateway.*ready'):
            runtime.detect_mode({}, runtime.GatewayState.UNREADY)

    def test_diagnostic_is_explicit(self):
        self.assertEqual(runtime.detect_mode({'ARC3_RUN_MODE': 'diagnostic'}, runtime.GatewayState.ABSENT), runtime.RunMode.DIAGNOSTIC)


@contextlib.contextmanager
def gateway(status=200, payload=b'[{"game_id": "fixture"}]'):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status if self.path == '/api/games' else 404)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_answering_games_endpoint_is_ready(self):
        with gateway() as url:
            self.assertEqual(await runtime.wait_for_gateway(url, timeout_s=0.1), runtime.GatewayState.READY)

    async def test_real_present_unready_endpoint_fails_instead_of_placeholder(self):
        with gateway(status=503) as url:
            self.assertEqual(runtime.probe_gateway(url), runtime.GatewayState.UNREADY)
            with self.assertRaisesRegex(RuntimeError, 'gateway.*ready'):
                await runtime.wait_for_gateway(url, timeout_s=0.02, interval_s=0.005)


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_await_finishes_before_next_cell(self):
        namespace = {}
        await runtime.execute_cells([
            'import asyncio\nevents = []\nasync def benchmark():\n    await asyncio.sleep(0)\n    events.append("finished")\nawait benchmark()',
            'events.append("next")',
        ], namespace)
        self.assertEqual(namespace['events'], ['finished', 'next'])

    async def test_async_error_aborts_later_cells(self):
        namespace = {}
        with self.assertRaisesRegex(ValueError, 'benchmark failed'):
            await runtime.execute_cells([
                'import asyncio\nevents = []\nasync def benchmark():\n    await asyncio.sleep(0)\n    raise ValueError("benchmark failed")\nawait benchmark()',
                'events.append("must not run")',
            ], namespace)
        self.assertEqual(namespace['events'], [])

    async def test_warmup_runs_while_server_loads(self):
        events = []
        healthy = False

        async def benchmark():
            nonlocal healthy
            events.append('benchmark RESET')
            await asyncio.sleep(0.02)
            healthy = True
            await asyncio.sleep(0.02)
            return 'complete'

        result = await runtime.run_with_server_watchdog(benchmark(), SimpleNamespace(poll=lambda: None), lambda: healthy, startup_timeout_s=1, check_interval_s=0.005)
        self.assertEqual(result, 'complete')
        self.assertEqual(events, ['benchmark RESET'])

    async def test_process_failure_aborts_benchmark(self):
        cancelled = asyncio.Event()

        async def benchmark():
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

        with self.assertRaisesRegex(RuntimeError, 'process.*7'):
            await runtime.run_with_server_watchdog(benchmark(), SimpleNamespace(poll=lambda: 7), lambda: False, startup_timeout_s=1, check_interval_s=0.005)
        self.assertTrue(cancelled.is_set())

    async def test_model_readiness_deadline_aborts_benchmark(self):
        with self.assertRaisesRegex(RuntimeError, 'healthy'):
            await runtime.run_with_server_watchdog(asyncio.sleep(10), SimpleNamespace(poll=lambda: None), lambda: False, startup_timeout_s=0.02, check_interval_s=0.005)

    async def test_benchmark_cannot_succeed_without_model_readiness(self):
        with self.assertRaisesRegex(RuntimeError, 'before.*healthy'):
            await runtime.run_with_server_watchdog(asyncio.sleep(0), SimpleNamespace(poll=lambda: None), lambda: False, startup_timeout_s=1, check_interval_s=0.005)


class ScoringTests(unittest.TestCase):
    def test_score_setup_preserves_gateway_output_and_forces_live_one_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'submission.parquet'
            artifact.write_bytes(b'old placeholder')
            benchmark = SimpleNamespace(games=['offline'], n_passes=4, game_weights=[1])
            live = [object(), object()]
            result = runtime.prepare_scoring(benchmark, live, directory)
            self.assertEqual(artifact.read_bytes(), b'old placeholder')
            self.assertEqual(benchmark.games, live)
            self.assertEqual(benchmark.n_passes, 1)
            self.assertIsNone(benchmark.game_weights)
            self.assertEqual(result, {'games': 2, 'passes': 1})
            with self.assertRaisesRegex(RuntimeError, 'submission'):
                runtime.validate_submission(directory)
            pd.DataFrame([['g_0', 'g', True, 0.0]], columns=['row_id', 'game_id', 'end_of_game', 'score']).to_parquet(artifact, index=False)
            self.assertEqual(runtime.validate_submission(directory), artifact)

    def test_empty_live_games_fail_without_touching_gateway_output(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'submission.parquet'
            artifact.write_bytes(b'old placeholder')
            with self.assertRaisesRegex(RuntimeError, 'zero live'):
                runtime.prepare_scoring(SimpleNamespace(), [], directory)
            self.assertEqual(artifact.read_bytes(), b'old placeholder')

    def test_gateway_can_hold_its_writer_open_during_scoring_setup(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory)/'submission.parquet'
            table = pa.table({'row_id':['g_0'], 'game_id':['g'],
                              'end_of_game':[True], 'score':[10.0]})
            with pq.ParquetWriter(artifact,table.schema) as writer:
                runtime.prepare_scoring(SimpleNamespace(), [object()], directory)
                runtime.observe_gateway_output(directory)
                writer.write_table(table)
            self.assertEqual(pq.read_table(artifact).to_pydict(),table.to_pydict())

    def test_gateway_output_need_not_be_visible_inside_notebook(self):
        with tempfile.TemporaryDirectory() as directory:
            result = runtime.observe_gateway_output(directory)
            self.assertFalse(result['visible_in_notebook'])
            self.assertFalse(result['validated_in_notebook'])
            self.assertFalse((Path(directory)/'submission.parquet').exists())

    def test_empty_artifact_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'submission.parquet').touch()
            with self.assertRaisesRegex(RuntimeError, 'nonempty'):
                runtime.validate_submission(directory)

    def test_zero_row_parquet_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'submission.parquet'
            pd.DataFrame({
                'row_id': pd.Series([], dtype='string'),
                'game_id': pd.Series([], dtype='string'),
                'end_of_game': pd.Series([], dtype='bool'),
                'score': pd.Series([], dtype='float64'),
            }).to_parquet(artifact, index=False)
            with self.assertRaisesRegex(RuntimeError, 'zero rows'):
                runtime.validate_submission(directory)

    def test_null_score_fails_without_placeholder_type_error(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'submission.parquet'
            pd.DataFrame([['1_0', '1', True, None]], columns=['row_id', 'game_id', 'end_of_game', 'score']).to_parquet(artifact, index=False)
            with self.assertRaisesRegex(RuntimeError, 'numeric'):
                runtime.validate_submission(directory)


if __name__ == '__main__':
    unittest.main()

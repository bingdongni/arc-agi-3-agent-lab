"""Run the generated scoring cells against the actual SDK on toy games.

The inference server and Kaggle-owned parquet writer are emulated. Arcade,
competition REST transport, GameAPI, Benchmark, native await and progress
validation are real. This is an integration test, not a policy score.
"""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import arcengine
import pandas as pd
import pytest
import requests
from taaf.benchmark import Benchmark
from taaf.competition_arcade import CompetitionArcadeServer
from taaf.solver import Solver

import build
from release import runtime


TOY_GAME = '''from arcengine import ARCBaseGame, Level, Sprite, GameAction

class Zz00(ARCBaseGame):
    def __init__(self):
        super().__init__(game_id="zz00", levels=[Level(
            sprites=[Sprite([[1]], name="piece", x=1, y=1)], grid_size=(8, 8)
        )], available_actions=[1])

    def step(self):
        if self.action.id != GameAction.RESET:
            self.next_level()
        self.complete_action()
'''


class OneActionSolver(Solver):
    async def _run_games(self, games):
        for game in games:
            game.execute_action(arcengine.ActionInput(id=arcengine.GameAction.ACTION1),
                                generated_tokens=0, uncached_input_tokens=0)
            await asyncio.sleep(0)


class BrokenSolver(Solver):
    async def _run_games(self, games):
        raise RuntimeError('deliberate setup regression')


class GatewayWriterBenchmark(Benchmark):
    async def run(self, *args, **kwargs):
        await super().run(*args, **kwargs)
        # Emulate only the Kaggle gateway's external parquet sink, never a
        # policy prediction or a hidden-game result. Entries derive from runs.
        rows = [[f'{run.game_id}_0', run.game_id, True, 0.0] for run in self.game_runs]
        pd.DataFrame(rows, columns=['row_id', 'game_id', 'end_of_game', 'score']).to_parquet(
            self.job_dir / 'submission.parquet', index=False)


def toy_environment(root):
    directory = root / 'envs' / 'zz00' / 'test'
    directory.mkdir(parents=True)
    (directory / 'zz00.py').write_text(TOY_GAME, encoding='utf-8')
    (directory / 'metadata.json').write_text(json.dumps({
        'game_id': 'zz00-test', 'title': 'Toy test only', 'class_name': 'Zz00',
        'baseline_actions': [1], 'tags': [],
    }), encoding='utf-8')
    return root / 'envs'


def exercise_generated_scoring(tmp_path, monkeypatch, solver):
    envs = toy_environment(tmp_path)
    out = tmp_path / 'generated'
    build.build_candidate(output_dir=out)
    notebook = json.loads((out / build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    sources = {cell.get('id'): ''.join(cell['source']) for cell in notebook['cells']}
    working = tmp_path / 'working'
    working.mkdir()
    (working / 'submission.parquet').write_bytes(b'stale commit placeholder')
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'git_status.txt').write_text('fixture', encoding='utf-8')
    benchmark = GatewayWriterBenchmark(games=['offline sentinel'], n_passes=4,
                                       solver=solver, job_dir=working)
    with CompetitionArcadeServer(game_ids=['zz00'], total_runs=2, environments_dir=str(envs)) as server:
        errors = []
        original_send = requests.Session.send
        def record_gateway_error(session, *args, **kwargs):
            response = original_send(session, *args, **kwargs)
            if response.status_code >= 400:
                errors.append(response.text[:2000])
            return response
        monkeypatch.setattr(requests.Session, 'send', record_gateway_error)
        for key in ['OPERATION_MODE', 'ENVIRONMENTS_DIR', 'ARC3_RUN_MODE']:
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'true')
        monkeypatch.setenv('ARC_BASE_URL', server.base_url)
        monkeypatch.setenv('ARC_API_KEY', 'test-key-123')
        monkeypatch.setenv('ARC3_WORKING_DIR', str(working))
        monkeypatch.setenv('RECORDINGS_DIR', str(tmp_path / 'recordings'))
        namespace = {'__name__': '__scoring_integration__'}
        exec(sources['arc3-runtime'], namespace)
        namespace.update(
            BUNDLE_DIR=bundle, bm=benchmark,
            target=SimpleNamespace(max_runtime_s=120), NOTEBOOK_START_EPOCH=time.time(),
            proc=SimpleNamespace(poll=lambda: None), SERVER_STARTUP_TIMEOUT=2,
            SERVED_MODEL_PORT=1, server_healthy=lambda url: True,
        )
        async def execute():
            await runtime.execute_cells([sources['arc3-mode-selection']], namespace)
            assert namespace['RUN_MODE'] is namespace['RunMode'].SCORING
            assert (working / 'submission.parquet').read_bytes() == b'stale commit placeholder'
            await runtime.execute_cells([sources['arc3-original-20']], namespace)
        try:
            asyncio.run(execute())
        except RuntimeError as exc:
            if errors:
                raise RuntimeError(f'{exc}; gateway_errors={errors}') from exc
            raise
    return benchmark, working


def test_generated_scoring_uses_actual_live_sdk_and_one_pass(tmp_path, monkeypatch):
    benchmark, working = exercise_generated_scoring(tmp_path, monkeypatch, OneActionSolver())
    assert benchmark.n_passes == 1
    assert len(benchmark.game_runs) == 2
    assert sum(len(run.history) for run in benchmark.game_runs) == 2
    assert all(run.state == 'won' for run in benchmark.game_runs)
    assert pd.read_parquet(working / 'submission.parquet').shape[0] == 2


def test_swallowed_solver_failure_fails_the_generated_scoring_path(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match='zero non-RESET actions'):
        exercise_generated_scoring(tmp_path, monkeypatch, BrokenSolver())

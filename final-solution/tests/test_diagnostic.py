import asyncio
import json
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from taaf.benchmark import Benchmark

import build
import diagnostic
import full_validation
from release import runtime
from test_scoring_path import OneActionSolver, TOY_GAME


@pytest.mark.parametrize('kind', ['paired', 'full'])
def test_diagnostic_runs_real_offline_games(tmp_path, monkeypatch, kind):
    for key in ['OPERATION_MODE', 'ENVIRONMENTS_DIR', 'ARC_BASE_URL', 'KAGGLE_IS_COMPETITION_RERUN']:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('RECORDINGS_DIR', str(tmp_path / 'recordings'))
    for key in ('ARC3_MODEL_CHECKS', 'ARC3_ACTION_EVIDENCE', 'ARC3_EPISODE_NOTEBOOK',
                'TAAF_MINIMAL_DIAGNOSTICS', 'TAAF_RUN_AS_SUBMISSION'):
        monkeypatch.setenv(key, '0')
    # HTML rendering is outside this transport/driver test. The upstream
    # renderer uses the Windows locale encoding; Kaggle runs UTF-8 Linux.
    monkeypatch.setattr(Benchmark, '_generate_diagnostics', lambda self: None)
    envs = tmp_path / 'envs'
    game_count = 6 if kind == 'paired' else 25
    for number in range(game_count):
        directory = envs / f'zz{number:02d}' / 'test'
        directory.mkdir(parents=True)
        (directory / 'zz00.py').write_text(TOY_GAME, encoding='utf-8')
        (directory / 'metadata.json').write_text(json.dumps({
            'game_id': f'zz{number:02d}-test', 'title': 'Diagnostic toy',
            'class_name': 'Zz00', 'baseline_actions': [1], 'tags': [],
        }), encoding='utf-8')
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    with (bundle / 'benchmark_initial.pkl').open('wb') as stream:
        pickle.dump(Benchmark(solver=OneActionSolver()), stream)
    working = tmp_path / 'working'
    working.mkdir()
    cleanup = []
    namespace = dict(vars(runtime))
    frozen = json.loads((build.ROOT / 'frozen' / 'base.ipynb').read_text(encoding='utf-8'))
    raw = ''.join(frozen['cells'][20]['source'])
    definitions = raw[raw.index('def _competition_games():'):raw.index('# The gateway can take a while')]
    exec(definitions, namespace)
    actual_offline = namespace['_offline_games']
    namespace['demo_excluded_games'] = []
    namespace.update(
        _offline_games=lambda ignored: actual_offline(str(envs)),
        RUN_MODE=runtime.RunMode.DIAGNOSTIC, WORKING_DIR=working, BUNDLE_DIR=bundle,
        _DIAG_START=time.time(), target=SimpleNamespace(max_runtime_s=3600),
        SERVED_MODEL_PORT=1, server_healthy=lambda url: True,
        proc=SimpleNamespace(poll=lambda: None, terminate=lambda: cleanup.append('terminate'),
                             wait=lambda timeout: None, kill=lambda: cleanup.append('kill')),
        _DIAG_TIMER=SimpleNamespace(cancel=lambda: cleanup.append('cancel')),
    )
    driver = diagnostic.RUN_COMPARISON if kind == 'paired' else full_validation.RUN
    asyncio.run(runtime.execute_cells([driver], namespace))
    if kind == 'paired':
        result = json.loads((working / 'diagnostic-summary.json').read_text(encoding='utf-8'))
        assert [r['arm'] for r in result['records']] == ['control', 'action_evidence']
        assert [g['game_id'] for g in result['records'][0]['games']] == [g['game_id'] for g in result['records'][1]['games']]
        assert all(len(r['games']) == 6 for r in result['records'])
        rows = [g for r in result['records'] for g in r['games']]
    else:
        result = json.loads((working / 'full-validation-summary.json').read_text(encoding='utf-8'))
        assert result['policy_budget_seconds'] == 7200
        assert result['policy_features'] == {'action_evidence': True, 'model_checks': False}
        rows = result['games']
        assert len(rows) == 25
        assert result['mean_public_score'] == 100.0
    assert all(g['state'] == 'won' and g['actions'] == 1 for g in rows)
    assert cleanup == ['cancel', 'terminate']
    assert (working / 'submission.parquet').is_file()

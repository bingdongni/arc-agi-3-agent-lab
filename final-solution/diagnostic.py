"""Build one private, bounded GPU comparison; never submit this notebook."""
from __future__ import annotations

import ast
import hashlib
import json
import tempfile
from pathlib import Path

import build


DIAGNOSTIC_ID = 'bingdongni/arc3-action-evidence-probe-20261030'
DIAGNOSTIC_NAME = 'arc3-action-evidence-probe.ipynb'

INITIALIZE = '''import os, time, threading
_DIAG_START = time.time()
os.environ['ARC3_RUN_MODE'] = 'diagnostic'
if os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '').lower() in {'1', 'true'}:
    raise RuntimeError('Diagnostic notebooks must never be submitted to the competition')
def _diagnostic_hard_stop():
    print('Diagnostic hard deadline reached (3600 seconds)', flush=True)
    server = globals().get('proc')
    if server is not None:
        server.terminate()
    os._exit(124)
_DIAG_TIMER = threading.Timer(3600, _diagnostic_hard_stop)
_DIAG_TIMER.daemon = True
_DIAG_TIMER.start()
'''

RUN_COMPARISON = '''import asyncio, hashlib, json, os, pickle, time
from datetime import datetime, timedelta

assert RUN_MODE is RunMode.DIAGNOSTIC
environment_dir = '/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files'
demo_excluded_games = []
all_games = _offline_games(environment_dir)
# Select without scores or manual knowledge of a game's mechanics.
all_games.sort(key=lambda game: hashlib.sha256(game.env_name.encode()).hexdigest())
selected_ids = [game.env_name for game in all_games[:6]]
if len(selected_ids) != 6:
    raise RuntimeError(f'Expected at least six public games, found {len(selected_ids)}')
print(f'Diagnostic public game identities: {selected_ids}', flush=True)
global_end_epoch = _DIAG_START + 3480

async def _wait_for_diagnostic_model():
    deadline = min(time.time() + 1800, global_end_epoch - 1320)
    while time.time() < deadline:
        if proc.poll() is not None:
            show_log_tail()
            raise RuntimeError(f'Diagnostic model process exited: {proc.returncode}')
        if await asyncio.to_thread(server_healthy, f'http://127.0.0.1:{SERVED_MODEL_PORT}/health'):
            return
        await asyncio.sleep(3)
    show_log_tail()
    raise RuntimeError('Diagnostic model readiness deadline exceeded; no policy result exists')

records = []
try:
    await _wait_for_diagnostic_model()
    # Both arms use the same model, budget, game IDs and retained episode memory.
    # The only algorithm switch is automatic observed-action evidence.
    for arm, evidence in [('control', '0'), ('action_evidence', '1')]:
        if time.time() + 660 > global_end_epoch:
            raise RuntimeError('Insufficient time remains for a complete matched diagnostic arm')
        os.environ['ARC3_MODEL_CHECKS'] = '0'
        os.environ['ARC3_ACTION_EVIDENCE'] = evidence
        os.environ['ARC3_EPISODE_NOTEBOOK'] = '1'
        os.environ['TAAF_MINIMAL_DIAGNOSTICS'] = '0'
        os.environ['TAAF_RUN_AS_SUBMISSION'] = '0'
        os.environ['RECORDINGS_DIR'] = str(WORKING_DIR / arm / 'recordings')
        with open(BUNDLE_DIR / 'benchmark_initial.pkl', 'rb') as stream:
            trial = pickle.load(stream)
        trial.label = arm
        available = {game.env_name: game for game in _offline_games(environment_dir)}
        trial.games = [available[identity] for identity in selected_ids]
        trial.n_passes = 1
        trial.game_weights = None
        trial.job_dir = WORKING_DIR / arm
        trial.job_dir.mkdir(parents=True, exist_ok=True)
        trial.solver.concurrency = 6
        trial.solver.max_runtime_s_per_game = 600
        trial.solver.max_actions_per_game = None
        trial.solver.save_request_logs = False
        trial.solver.analyzer_timeout = 900
        started = time.time()
        await run_with_server_watchdog(
            trial.run(soft_end_time=datetime.now() + timedelta(seconds=600),
                      runtime_environment=target, minimal_diagnostics=False),
            proc, lambda: server_healthy(f'http://127.0.0.1:{SERVED_MODEL_PORT}/health'),
            startup_timeout_s=10,
        )
        progress = validate_benchmark_progress(trial)
        game_rows = []
        for run in trial.game_runs:
            game_rows.append({
                'game_id': run.game_id, 'state': run.state,
                'levels': run.levels_completed, 'total_levels': run.number_of_levels,
                'actions': len(run.history), 'actions_per_level': run.actions_per_level,
                'score': run.final_score, 'solver_note': run.solver_note,
                'generated_tokens': sum(record.generated_tokens for record in run.history) + run.final_generated_tokens,
            })
        records.append({'arm': arm, 'elapsed_seconds': time.time()-started,
                        'progress': progress, 'games': game_rows})
        (WORKING_DIR / 'diagnostic-summary.json').write_text(json.dumps({
            'kind': 'short_public_screen_not_private_validation',
            'selection': 'six smallest SHA256(public game ID); one unpaired stochastic draw per arm',
            'algorithm_switch': 'ARC3_ACTION_EVIDENCE', 'analyzer_timeout_seconds': 900,
            'seconds_per_arm': 600, 'records': records,
        }, indent=2), encoding='utf-8')
        print(f'Diagnostic completed arm: {arm}; games={game_rows}', flush=True)
finally:
    _DIAG_TIMER.cancel()
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    write_commit_placeholder(WORKING_DIR)
'''


def build_diagnostic(output_dir=None):
    output = Path(output_dir or build.ROOT / 'experiments' / 'action-evidence-probe')
    with tempfile.TemporaryDirectory() as directory:
        report = build.build_candidate(output_dir=directory, kernel_id=DIAGNOSTIC_ID)
        notebook = json.loads((Path(directory) / build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
        kernel = json.loads((Path(directory) / 'kernel-metadata.json').read_text(encoding='utf-8'))
    notebook['cells'].insert(1, build.code_cell(INITIALIZE, 'diagnostic-initialize'))
    frozen = json.loads((build.ROOT / 'frozen' / 'base.ipynb').read_text(encoding='utf-8'))
    raw_run = ''.join(frozen['cells'][20]['source'])
    definitions = raw_run[raw_run.index('def _competition_games():'):raw_run.index('# The gateway can take a while')]
    cells = []
    for cell in notebook['cells']:
        identity = cell.get('id')
        if identity == 'arc3-original-16':
            continue
        if identity == 'arc3-original-20':
            cell = build.code_cell(definitions + RUN_COMPARISON, 'diagnostic-comparison')
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), identity, 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        cells.append(cell)
    notebook['cells'] = cells
    kernel.update(id=DIAGNOSTIC_ID, title='ARC3 action evidence probe 20261030', code_file=DIAGNOSTIC_NAME)
    output.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(notebook, ensure_ascii=False, indent=1) + '\n').encode('utf-8')
    (output / DIAGNOSTIC_NAME).write_bytes(payload)
    build.write_stable_json(output / 'kernel-metadata.json', kernel)
    receipt = {'kind': 'diagnostic_only', 'kernel_id': DIAGNOSTIC_ID,
               'notebook_sha256': hashlib.sha256(payload).hexdigest(),
               'source_archive_sha256': report['source_archive_sha256'],
               'hard_deadline_seconds': 3600, 'games_per_arm': 6, 'seconds_per_arm': 600}
    build.write_stable_json(output / 'diagnostic-build.json', receipt)
    return receipt


if __name__ == '__main__':
    print(json.dumps(build_diagnostic(), indent=2))

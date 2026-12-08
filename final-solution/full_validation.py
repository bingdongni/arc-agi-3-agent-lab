"""Build a single offline 25-game stability run, capped at 2.5 GPU hours.

This is a public-set resource/stability check, never a competition submission.
Its 7,200-second policy budget approximates 25/110 of the competition budget.
"""
from __future__ import annotations

import ast
import hashlib
import json
import tempfile
from pathlib import Path

import build
import diagnostic


KERNEL_ID = 'bingdongni/arc3-full-evidence-validation-20261030'
NOTEBOOK_NAME = 'arc3-full-evidence-validation.ipynb'
INITIALIZE = diagnostic.INITIALIZE.replace('3600', '9000')

RUN = '''import asyncio, hashlib, json, os, pickle, time
from datetime import datetime, timedelta

assert RUN_MODE is RunMode.DIAGNOSTIC
os.environ['ARC3_MODEL_CHECKS'] = '0'
os.environ['ARC3_ACTION_EVIDENCE'] = '1'
os.environ['ARC3_EPISODE_NOTEBOOK'] = '1'
os.environ['TAAF_MINIMAL_DIAGNOSTICS'] = '1'
os.environ['TAAF_RUN_AS_SUBMISSION'] = '0'
os.environ['RECORDINGS_DIR'] = str(WORKING_DIR / 'full_validation' / 'recordings')
environment_dir = '/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files'
demo_excluded_games = []
selected_games = _offline_games(environment_dir)
selected_games.sort(key=lambda game: hashlib.sha256(game.env_name.encode()).hexdigest())
if len(selected_games) != 25:
    raise RuntimeError(f'Expected all 25 public games, got {len(selected_games)}')
print('Full validation game identities:', [g.env_name for g in selected_games], flush=True)

async def _wait_for_full_model():
    deadline = _DIAG_START + 1500
    while time.time() < deadline:
        if proc.poll() is not None:
            show_log_tail()
            raise RuntimeError(f'Full-validation model process exited: {proc.returncode}')
        if await asyncio.to_thread(server_healthy, f'http://127.0.0.1:{SERVED_MODEL_PORT}/health'):
            return
        await asyncio.sleep(3)
    show_log_tail()
    raise RuntimeError('Full-validation readiness deadline exceeded')

try:
    await _wait_for_full_model()
    with open(BUNDLE_DIR / 'benchmark_initial.pkl', 'rb') as stream:
        trial = pickle.load(stream)
    trial.label = 'full_action_evidence'
    trial.games = selected_games
    trial.n_passes = 1
    trial.game_weights = None
    trial.job_dir = WORKING_DIR / 'full_validation'
    trial.job_dir.mkdir(parents=True, exist_ok=True)
    trial.solver.concurrency = 25
    trial.solver.max_runtime_s_per_game = 7200
    trial.solver.max_actions_per_game = None
    trial.solver.save_request_logs = False
    trial.solver.analyzer_timeout = 900
    started = time.time()
    await run_with_server_watchdog(
        trial.run(soft_end_time=datetime.now() + timedelta(seconds=7200),
                  runtime_environment=target, minimal_diagnostics=True),
        proc, lambda: server_healthy(f'http://127.0.0.1:{SERVED_MODEL_PORT}/health'),
        startup_timeout_s=10,
    )
    progress = validate_benchmark_progress(trial)
    rows = [{
        'game_id': run.game_id, 'state': run.state, 'levels': run.levels_completed,
        'total_levels': run.number_of_levels, 'actions': len(run.history),
        'actions_per_level': run.actions_per_level,
        'score': run.final_score if run.final_score is not None else run._compute_final_score(),
        'solver_note': run.solver_note,
        'generated_tokens': sum(r.generated_tokens for r in run.history) + run.final_generated_tokens,
    } for run in trial.game_runs]
    summary = {
        'kind': 'single_public_stability_run_not_private_validation',
        'policy_budget_seconds': 7200, 'elapsed_seconds': time.time()-started,
        'progress': progress, 'games': rows,
        'mean_public_score': sum(float(r['score']) for r in rows) / len(rows),
        'completed_levels': sum(r['levels'] for r in rows),
        'policy_features': {'action_evidence': True, 'model_checks': False},
    }
    (WORKING_DIR / 'full-validation-summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')
    print('Full public validation result:', summary, flush=True)
finally:
    _DIAG_TIMER.cancel()
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    write_commit_placeholder(WORKING_DIR)
'''


def build_full_validation(output_dir=None):
    output = Path(output_dir or build.ROOT / 'experiments/full-validation')
    with tempfile.TemporaryDirectory() as directory:
        report = build.build_candidate(output_dir=directory, kernel_id=KERNEL_ID, action_evidence=True)
        notebook = json.loads((Path(directory) / build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
        kernel = json.loads((Path(directory) / 'kernel-metadata.json').read_text(encoding='utf-8'))
    notebook['cells'].insert(1, build.code_cell(INITIALIZE, 'full-validation-initialize'))
    frozen = json.loads((build.ROOT / 'frozen/base.ipynb').read_text(encoding='utf-8'))
    raw_run = ''.join(frozen['cells'][20]['source'])
    definitions = raw_run[raw_run.index('def _competition_games():'):raw_run.index('# The gateway can take a while')]
    cells = []
    for cell in notebook['cells']:
        identity = cell.get('id')
        if identity == 'arc3-original-16':
            continue
        if identity == 'arc3-original-20':
            cell = build.code_cell(definitions + RUN, 'full-validation-run')
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), identity, 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        cells.append(cell)
    notebook['cells'] = cells
    kernel.update(id=KERNEL_ID, title='ARC3 full evidence validation 20261030', code_file=NOTEBOOK_NAME)
    output.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(notebook, ensure_ascii=False, indent=1) + '\n').encode('utf-8')
    (output / NOTEBOOK_NAME).write_bytes(payload)
    build.write_stable_json(output / 'kernel-metadata.json', kernel)
    receipt = {'kind': 'public_stability_validation_only', 'kernel_id': KERNEL_ID,
               'notebook_sha256': hashlib.sha256(payload).hexdigest(),
               'source_archive_sha256': report['source_archive_sha256'],
               'hard_deadline_seconds': 9000, 'policy_budget_seconds': 7200,
               'games': 25, 'passes': 1}
    build.write_stable_json(output / 'validation-build.json', receipt)
    return receipt


if __name__ == '__main__':
    print(json.dumps(build_full_validation(), indent=2))

"""Build a bounded real-model cold-start check; never a competition submission.

Uses the real production mode/setup/server/run path and competition REST on two
public environments. The real Kaggle sidecar and its Parquet sink are absent.
The Parquet assertion is explicitly omitted; no formal-score claim is possible.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import tempfile
from pathlib import Path

import build

KERNEL_ID = 'bingdongni/do-not-submit-arc3-cold-start-recovery'
NOTEBOOK_NAME = 'arc3-cold-start-recovery.ipynb'


def attach_gateway_recorder(app, event):
    """Wrap WSGI without registering Flask hooks after the health check."""
    original = app.wsgi_app

    def record(environ, start_response):
        def response_started(status, headers, exc_info=None):
            path = environ.get('PATH_INFO', '')
            if '/api/cmd/' in path:
                event('gateway_action', path=path, status=int(status.split()[0]))
            elif '/scorecard/' in path:
                event('scorecard', path=path, status=int(status.split()[0]))
            return start_response(status, headers, exc_info)
        return original(environ, response_started)

    app.wsgi_app = record


BOOTSTRAP = '''import os, sys, time, json, hashlib, threading, types, subprocess
from pathlib import Path
if os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() in {'1', 'true'}:
    raise RuntimeError('PUBLIC COLD-START DIAGNOSTIC: forbidden as a competition submission')
_PROBE_START = time.time()
_PROBE_LOCK = threading.Lock()
_PROBE_EVENTS = []
_PROBE_MODEL_CALLS = []
_PROBE_COUNTS = {}
_PROBE_ERROR = None
_PROBE_OUT = Path('/kaggle/working')
_PROBE_OUT.mkdir(parents=True, exist_ok=True)

def _probe_event(kind, **payload):
    with _PROBE_LOCK:
        _PROBE_COUNTS[kind] = _PROBE_COUNTS.get(kind, 0) + 1
        _PROBE_EVENTS.append({'t': time.time()-_PROBE_START, 'kind': kind, **payload})
        if len(_PROBE_EVENTS) > 3000:
            del _PROBE_EVENTS[:1000]

def _probe_hard_stop():
    (_PROBE_OUT / 'cold-start-failure.json').write_text(json.dumps({
        'state': 'HARD_DEADLINE', 'hard_cap_seconds': 3600,
        'events': _PROBE_EVENTS, 'counts': _PROBE_COUNTS,
    }, indent=2), encoding='utf-8')
    _server_process = globals().get('proc')
    if _server_process is not None:
        _server_process.terminate()
    os._exit(124)

_PROBE_TIMER = threading.Timer(3600, _probe_hard_stop)
_PROBE_TIMER.daemon = True
_PROBE_TIMER.start()
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-index',
    '--find-links', '/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels',
    'arc-agi'], stdout=subprocess.DEVNULL)
sys.path.insert(0, '/kaggle/input/datasets/dfranzen/taaf-kaggle-source-bundle-copy/src/tufa-arc-agi-framework/src')
_gateway_module = types.ModuleType('_arc3_probe_gateway')
sys.modules[_gateway_module.__name__] = _gateway_module
exec(_GATEWAY_SOURCE, _gateway_module.__dict__)
import arc_agi
_public_dir = '/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files'
_catalog = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE, environments_dir=_public_dir)
_public_ids = sorted((e.game_id for e in _catalog.available_environments),
                     key=lambda s: hashlib.sha256(s.encode()).hexdigest())[:2]
assert len(_public_ids) == 2
_probe_gateway = _gateway_module.CompetitionArcadeServer(
    game_ids=_public_ids, total_runs=2, environments_dir=_public_dir).start()
attach_gateway_recorder(_probe_gateway._app, _probe_event)

os.environ['ARC_BASE_URL'] = _probe_gateway.base_url
os.environ['ARC_API_KEY'] = 'test-key-123'  # local simulator's public dummy key
os.environ['ARC3_RUN_MODE'] = 'scoring'
_probe_event('gateway_ready', public_sources=_public_ids)
print('COLD START PROBE: local competition REST, two public sources', _public_ids, flush=True)
'''

INSTRUMENT = '''from inference.agent.tool_agent import ToolAgent as _ProbeAgent
_original_completion = _ProbeAgent._chat_completion

def _probe_completion(self, messages, **kwargs):
    ready = server_healthy(f'http://127.0.0.1:{SERVED_MODEL_PORT}/health')
    with _PROBE_LOCK:
        _PROBE_MODEL_CALLS.append({'t': time.time()-_PROBE_START, 'ready': ready})
    _probe_event('model_request', ready=ready)
    return _original_completion(self, messages, **kwargs)

_ProbeAgent._chat_completion = _probe_completion
_probe_event('benchmark_admitted')
'''

FINALIZE = '''
    _rows = [{
        'game_id': r.game_id, 'state': r.state, 'levels': r.levels_completed,
        'total_levels': r.number_of_levels, 'actions': len(r.history),
        'non_reset_actions': sum(a.action.id.name != 'RESET' for a in r.history),
        'solver_note': r.solver_note,
        'generated_tokens': sum(a.generated_tokens for a in r.history) + r.final_generated_tokens,
    } for r in bm.game_runs]
    _passed = (len(_rows) == 2 and all(r['non_reset_actions'] > 0 for r in _rows)
               and all(r['state'] in {'won', 'cancelled', 'gave_up'} for r in _rows)
               and not any('error:' in (r['solver_note'] or '') for r in _rows)
               and bool(_PROBE_MODEL_CALLS) and all(r['ready'] for r in _PROBE_MODEL_CALLS))
    _result = {
        'kind': 'real_model_public_competition_REST_cold_start_not_formal_score',
        'state': 'PASS' if _passed else 'FAIL',
        'elapsed_seconds': time.time()-_PROBE_START, 'games': _rows,
        'public_source_games': _public_ids, 'source_archive_sha256': _SOURCE_BUNDLE['archive_sha256'],
        'requests_before_health_ready': sum(not r['ready'] for r in _PROBE_MODEL_CALLS),
        'first_model_request_seconds': _PROBE_MODEL_CALLS[0]['t'] if _PROBE_MODEL_CALLS else None,
        'model_requests': len(_PROBE_MODEL_CALLS), 'counts': _PROBE_COUNTS, 'events': _PROBE_EVENTS,
        'limitations': ['two public environments, not hidden games',
            'Kaggle sidecar/output-file ownership is NOT tested; Parquet assertion omitted',
            'no private-score, formal-score or medal estimate'],
    }
    (_PROBE_OUT / 'cold-start-summary.json').write_text(json.dumps(_result, indent=2), encoding='utf-8')
    print('COLD START RESULT', json.dumps({k:v for k,v in _result.items() if k != 'events'}), flush=True)
    if not _passed:
        raise RuntimeError('Cold-start diagnostic failed its progress/readiness criteria')
except BaseException as _probe_exc:
    (_PROBE_OUT / 'cold-start-failure.json').write_text(json.dumps({
        'type': type(_probe_exc).__name__, 'message': str(_probe_exc)[:1000],
        'elapsed_seconds': time.time()-_PROBE_START, 'events': _PROBE_EVENTS,
        'counts': _PROBE_COUNTS,
    }, indent=2), encoding='utf-8')
    raise
finally:
    _PROBE_TIMER.cancel()
    _ProbeAgent._chat_completion = _original_completion
    _probe_gateway.stop()
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
'''


def build_probe(output_dir=None):
    output = Path(output_dir or build.ROOT / 'experiments/cold-start-recovery')
    with tempfile.TemporaryDirectory() as folder:
        report = build.build_candidate(output_dir=folder, kernel_id=KERNEL_ID, action_evidence=True)
        nb = json.loads((Path(folder) / build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
        kernel = json.loads((Path(folder) / 'kernel-metadata.json').read_text(encoding='utf-8'))
    gateway_source = (build.ROOT / 'frozen/competition_arcade.py').read_text(encoding='utf-8')
    nb['cells'].insert(1, build.code_cell('_GATEWAY_SOURCE = ' + repr(gateway_source) + '\n'
                                        + inspect.getsource(attach_gateway_recorder) + '\n' + BOOTSTRAP,
                                        'cold-start-bootstrap'))
    raw_run = next(s for i,s in build.transformed_sources(
        json.loads((build.ROOT/'frozen/base.ipynb').read_text(encoding='utf-8')), action_evidence=True) if i == 20)
    raw_run = build.replace_once(raw_run,
        'soft_end = notebook_soft_deadline(NOTEBOOK_START_EPOCH, target)',
        'soft_end = datetime.fromtimestamp(_PROBE_START) + timedelta(seconds=2400)', 'diagnostic deadline')
    raw_run = build.replace_once(raw_run, '    observe_gateway_output(WORKING_DIR)\n',
        "    print('DIAGNOSTIC: real Kaggle Parquet sink is absent; file ownership NOT tested', flush=True)\n",
        'absent external Parquet sink')
    raw_run = build.replace_once(raw_run, "    print('Live actions verified; final output belongs to the Kaggle gateway', flush=True)",
        "    print('Public simulator action progress verified', flush=True)", 'diagnostic message')
    wrapped = INSTRUMENT + '\ntry:\n' + '\n'.join('    '+line for line in raw_run.splitlines()) + FINALIZE
    for i,c in enumerate(nb['cells']):
        if c.get('id') == 'arc3-original-20':
            nb['cells'][i] = build.code_cell(wrapped, 'cold-start-run')
    kernel.update(id=KERNEL_ID, title='DO NOT SUBMIT - ARC3 cold start recovery', code_file=NOTEBOOK_NAME)
    nb['metadata']['arc3_diagnostic_only'] = True
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell.get('id','probe'), 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    payload = (json.dumps(nb, ensure_ascii=False, indent=1)+'\n').encode('utf-8')
    output.mkdir(parents=True, exist_ok=True)
    (output/NOTEBOOK_NAME).write_bytes(payload)
    build.write_stable_json(output/'kernel-metadata.json', kernel)
    receipt = {'kind':'diagnostic_only_no_submission', 'kernel_id':KERNEL_ID,
        'notebook_sha256':hashlib.sha256(payload).hexdigest(),
        'source_archive_sha256':report['source_archive_sha256'],
        'gateway_helper_sha256':hashlib.sha256(gateway_source.encode()).hexdigest(),
        'hard_deadline_seconds':3600, 'benchmark_deadline_seconds':2400,
        'public_games':2, 'passes':1, 'parquet_sink_tested':False}
    build.write_stable_json(output/'diagnostic-build.json', receipt)
    return receipt


if __name__ == '__main__':
    print(json.dumps(build_probe(),indent=2))

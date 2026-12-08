"""Counterbalanced, isolated-process feature comparison. Never submit it."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import build

KERNEL_ID = 'bingdongni/arc3-mask-evidence-comparison-20261031'
NOTEBOOK_NAME = 'arc3-mask-evidence-comparison.ipynb'
ARM_ORDER = ('control_1','masks_1','masks_2','control_2')
ARM_SECONDS = 5400
HARD_SECONDS = 27000


def wait_idle(base_url, *, timeout_s=240, interval_s=3):
    """Pinned SGLang returns 200 only if cache flush succeeds with no requests."""
    end = time.monotonic()+timeout_s
    while True:
        try:
            with urlopen(Request(base_url.rstrip('/')+'/flush_cache', method='POST'),timeout=5) as r:
                if r.status == 200 and r.read(200).startswith(b'Cache flushed.'):
                    return
                raise RuntimeError('Unexpected cache flush response')
        except HTTPError as exc:
            if exc.code != 400:
                raise
        if time.monotonic() >= end:
            raise TimeoutError('Model is not idle between experimental arms')
        time.sleep(min(interval_s,max(0,end-time.monotonic())))


def kill_child(child):
    if child is None or child.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(child.pid,signal.SIGKILL)
        else:
            child.kill()
    except ProcessLookupError:
        pass
    child.wait(timeout=10)


def augmented_effect(before,after):
    text,feature = _BASE_EFFECT(before,after)
    if feature[0] != 'changed':
        return text,feature
    try:
        shifts = _NOVEL_MASKS(before,after,feature)[:2]
    except Exception:
        _MASK_COUNTS['errors'] = _MASK_COUNTS.get('errors',0)+1
        raise
    _MASK_COUNTS['calls'] += 1
    if not shifts:
        return text,feature
    _MASK_COUNTS['augmented'] += 1
    _MASK_COUNTS['correspondences'] += len(shifts)
    details = [f'{_COLORS[s.before.color]} pattern n={len(s.before.shape)} '
               f'origin(row,col)={s.before.origin}->{s.after.origin}, shift={s.delta}' for s in shifts]
    text += '; unique connected patterns (identity unresolved): '+'; '.join(details)
    key = tuple((s.before.color,s.before.shape,s.delta) for s in shifts)
    return text,feature+(('unique_masks',key),)


CHILD = '''import asyncio, hashlib, json, os, pickle, sys, time
from datetime import datetime,timedelta
from pathlib import Path
from collections import Counter
arm=sys.argv[1]
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
budget=int(sys.argv[3])
bundle=Path(os.environ['ARC3_COMPARISON_BUNDLE'])
os.environ['ARC3_MODEL_CHECKS']='0'
os.environ['ARC3_ACTION_EVIDENCE']='1'
os.environ['ARC3_EPISODE_NOTEBOOK']='1'
os.environ['TAAF_MINIMAL_DIAGNOSTICS']='1'
os.environ['TAAF_RUN_AS_SUBMISSION']='0'
os.environ['RECORDINGS_DIR']=str(out/'recordings')
sys.path.insert(0,str(Path(__file__).parent))
import arc_agi
from taaf.game_api import ArcadeSpec,GameAPI
import inference.agent.action_evidence as _effect_module
from inference.utils.grid_utils import ARC_COLOR_CHARS as _COLORS
from component_evidence_research import novel_mask_shifts as _NOVEL_MASKS
_BASE_EFFECT=_effect_module.describe_effect
_MASK_COUNTS={'calls':0,'augmented':0,'correspondences':0,'errors':0}
__AUGMENT_FUNCTION__
if arm.startswith('masks'):
    _effect_module.describe_effect=augmented_effect
with (bundle/'benchmark_initial.pkl').open('rb') as f:bm=pickle.load(f)
with (bundle/'deploy_target.pkl').open('rb') as f:target=pickle.load(f)
target.actual_run_as_submission=False;target.is_competition_rerun=False
env_dir='/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files'
catalog=arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,environments_dir=env_dir)
ids=sorted((e.game_id for e in catalog.available_environments),key=lambda s:hashlib.sha256(s.encode()).hexdigest())
assert len(ids)==25
spec=ArcadeSpec(operation_mode=arc_agi.OperationMode.OFFLINE,environments_dir=env_dir)
bm.games=[GameAPI(env_name=g,arcade_spec=spec) for g in ids]
bm.label=arm;bm.n_passes=1;bm.game_weights=None;bm.job_dir=out
bm.solver.concurrency=25;bm.solver.max_runtime_s_per_game=budget
bm.solver.analyzer_timeout=900;bm.solver.max_actions_per_game=None
bm.solver.save_request_logs=False
started=time.time()
asyncio.run(bm.run(soft_end_time=datetime.now()+timedelta(seconds=budget),runtime_environment=target,minimal_diagnostics=True))
rows=[{'game_id':r.game_id,'state':r.state,'levels':r.levels_completed,
       'total_levels':r.number_of_levels,'actions':len(r.history),
       'non_reset_actions':sum(a.action.id.name!='RESET' for a in r.history),
       'score':r.final_score if r.final_score is not None else r._compute_final_score(),
       'recorded_generated_tokens':sum(a.generated_tokens for a in r.history)+r.final_generated_tokens,
       'solver_note':r.solver_note} for r in bm.game_runs]
passed=(len(rows)==25 and all(r['non_reset_actions']>0 for r in rows)
        and all(r['state'] in {'won','cancelled','gave_up'} for r in rows)
        and not any('error:' in (r['solver_note'] or '') or 'analyzer failed' in (r['solver_note'] or '') for r in rows))
if arm.startswith('masks') and (_MASK_COUNTS['augmented']==0 or _MASK_COUNTS['errors']>0):passed=False
result={'arm':arm,'state':'PASS' if passed else 'FAIL','policy_budget_seconds':budget,
        'elapsed_seconds':time.time()-started,'games':rows,'mask_counts':_MASK_COUNTS,
        'mean_public_score':sum(r['score'] for r in rows)/25,
        'game_states':dict(Counter(r['state'] for r in rows))}
(out/'arm-summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='games'}),flush=True)
if not passed:raise RuntimeError('Feature-comparison arm failed action/error criteria')
'''

INITIALIZE = '''import os,time,threading,json
from pathlib import Path
if os.environ.get('KAGGLE_IS_COMPETITION_RERUN','').strip().lower() in {'1','true'}:
    raise RuntimeError('Public feature experiment must NEVER be submitted')
os.environ['ARC3_RUN_MODE']='diagnostic'
_COMPARISON_START=time.time()
_CHILD=None
def _comparison_hard_stop():
    try:
        Path('/kaggle/working/comparison-hard-stop.json').write_text(json.dumps({'state':'HARD_DEADLINE','seconds':27000}))
    finally:
        try:
            kill_child(globals().get('_CHILD'))
        finally:
            server=globals().get('proc')
            try:
                if server is not None:server.kill()
            finally:
                os._exit(124)
_COMPARISON_TIMER=threading.Timer(27000,_comparison_hard_stop)
_COMPARISON_TIMER.daemon=True
_COMPARISON_TIMER.start()
'''

RUN = '''import os,sys,time,json,subprocess,signal
from pathlib import Path
assert RUN_MODE is RunMode.DIAGNOSTIC
_experiment=Path('/tmp/arc3-mask-evidence-experiment');_experiment.mkdir(parents=True,exist_ok=True)
(_experiment/'component_evidence_research.py').write_text(_PROTOTYPE_SOURCE,encoding='utf-8')
(_experiment/'child.py').write_text(_CHILD_SOURCE,encoding='utf-8')
os.environ['ARC3_COMPARISON_BUNDLE']=str(BUNDLE_DIR)
records=[]
try:
    deadline=_COMPARISON_START+2700
    while not server_healthy(f'http://127.0.0.1:{SERVED_MODEL_PORT}/health'):
        if proc.poll() is not None:raise RuntimeError('Model server died before comparison')
        if time.time()>deadline:raise TimeoutError('Model did not load within 45 minutes')
        time.sleep(3)
    for arm in ('control_1','masks_1','masks_2','control_2'):
        wait_idle(f'http://127.0.0.1:{SERVED_MODEL_PORT}')
        output=WORKING_DIR/arm;output.mkdir(parents=True,exist_ok=True)
        with (output/'child.log').open('wb') as log:
            _CHILD=subprocess.Popen([sys.executable,str(_experiment/'child.py'),arm,str(output),'5400'],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            expires=time.monotonic()+5640
            while _CHILD.poll() is None:
                if proc.poll() is not None:raise RuntimeError('Model server died during comparison')
                if time.monotonic()>expires:raise TimeoutError('Policy subprocess did not finish/drain')
                time.sleep(3)
        if _CHILD.returncode!=0:raise RuntimeError(f'{arm} subprocess exited {_CHILD.returncode}')
        record=json.loads((output/'arm-summary.json').read_text())
        if record['state']!='PASS':raise RuntimeError(f'{arm} did not pass')
        records.append(record)
        (WORKING_DIR/'mask-comparison-summary.json').write_text(json.dumps({
            'kind':'isolated_process_public_feature_comparison_not_private_score','state':'RUNNING',
            'source_archive_sha256':_SOURCE_BUNDLE['archive_sha256'],
            'prototype_sha256':_PROTOTYPE_SHA,'records':records},indent=2),encoding='utf-8')
        print('Completed comparison arm',arm,record['mean_public_score'],flush=True)
    wait_idle(f'http://127.0.0.1:{SERVED_MODEL_PORT}')
    final={'kind':'isolated_process_public_feature_comparison_not_private_score','state':'COMPLETE',
           'source_archive_sha256':_SOURCE_BUNDLE['archive_sha256'],'prototype_sha256':_PROTOTYPE_SHA,
           'elapsed_seconds':time.time()-_COMPARISON_START,'records':records,
           'order':['control_1','masks_1','masks_2','control_2'],
           'limitations':['25 public games, no private-score estimate',
             'equal wall budgets, not equal generated tokens',
             'two runs per arm do not establish full run-to-run uncertainty',
             'prototype patch is experimental and not in a submitted candidate']}
    (WORKING_DIR/'mask-comparison-summary.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
except BaseException as exc:
    (WORKING_DIR/'mask-comparison-failure.json').write_text(json.dumps({
        'type':type(exc).__name__,'message':str(exc)[:1000],'records':records},indent=2),encoding='utf-8')
    raise
finally:
    try:
        kill_child(_CHILD)
    finally:
        _COMPARISON_TIMER.cancel()
        proc.terminate()
        try:proc.wait(timeout=20)
        except Exception:proc.kill()
'''


def build_probe(output_dir=None):
    output=Path(output_dir or build.ROOT/'experiments/mask-evidence-comparison')
    with tempfile.TemporaryDirectory() as folder:
        report=build.build_candidate(output_dir=folder,kernel_id=KERNEL_ID,action_evidence=True)
        notebook=json.loads((Path(folder)/build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
        meta=json.loads((Path(folder)/'kernel-metadata.json').read_text(encoding='utf-8'))
    prototype=(build.ROOT/'component_evidence_research.py').read_text(encoding='utf-8')
    prototype_sha=hashlib.sha256(prototype.encode()).hexdigest()
    child=CHILD.replace('__AUGMENT_FUNCTION__',inspect.getsource(augmented_effect))
    compile(child,'<mask-comparison-child>','exec')
    helpers=inspect.getsource(wait_idle)+'\n'+inspect.getsource(kill_child)
    prelude='import os,signal,time\nfrom urllib.error import HTTPError\nfrom urllib.request import Request,urlopen\n'+helpers+'\n'+INITIALIZE
    notebook['cells'].insert(1,build.code_cell(prelude,'mask-comparison-initialize'))
    cells=[]
    for c in notebook['cells']:
        if c.get('id')=='arc3-original-16':continue
        if c.get('id')=='arc3-original-20':
            c=build.code_cell('_PROTOTYPE_SOURCE='+repr(prototype)+'\n_PROTOTYPE_SHA='+repr(prototype_sha)
                +'\n_CHILD_SOURCE='+repr(child)+'\n'+RUN,'mask-comparison-run')
        if c['cell_type']=='code':compile(''.join(c['source']),'<mask-comparison>','exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        cells.append(c)
    notebook['cells']=cells;notebook['metadata']['arc3_diagnostic_only']=True
    meta.update(id=KERNEL_ID,title='arc3-mask-evidence-comparison-20261031',code_file=NOTEBOOK_NAME)
    payload=(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n').encode('utf-8')
    output.mkdir(parents=True,exist_ok=True);(output/NOTEBOOK_NAME).write_bytes(payload)
    build.write_stable_json(output/'kernel-metadata.json',meta)
    receipt={'kind':'experimental_only_never_submit','kernel_id':KERNEL_ID,
        'notebook_sha256':hashlib.sha256(payload).hexdigest(),'source_archive_sha256':report['source_archive_sha256'],
        'kernel_metadata_sha256':hashlib.sha256((output/'kernel-metadata.json').read_bytes()).hexdigest(),
        'prototype_sha256':prototype_sha,'controller_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'hard_deadline_seconds':HARD_SECONDS,'arm_policy_seconds':ARM_SECONDS,'order':list(ARM_ORDER),
        'fresh_policy_process_per_arm':True,'idle_cache_flush_before_arm':True,'public_games':25}
    build.write_stable_json(output/'diagnostic-build.json',receipt)
    return receipt


if __name__=='__main__':
    print(json.dumps(build_probe(),indent=2))

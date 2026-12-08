"""Preregistered six-arm data-workspace experiment; NEVER submit this Notebook."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import tempfile
from pathlib import Path

import build
from mask_probe import wait_idle, kill_child

KERNEL_ID = 'bingdongni/arc3-data-workspace-research-20261101'
NOTEBOOK_NAME = 'arc3-data-workspace-research.ipynb'
ARM_ORDER = ('control_1', 'data_1', 'data_2', 'control_2', 'control_3', 'data_3')
PAIR_ORDER = (('control_1','data_1'), ('control_2','data_2'), ('control_3','data_3'))
ARM_SECONDS = 5400
HARD_SECONDS = 39600

CHILD = r'''import ast, asyncio, hashlib, json, os, pickle, re, sys, threading, time
from datetime import datetime, timedelta
from pathlib import Path
from collections import Counter
arm=sys.argv[1];out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
budget=int(sys.argv[3]);enabled=arm.startswith('data_')
bundle=Path(os.environ['ARC3_COMPARISON_BUNDLE'])
os.environ['ARC3_MODEL_CHECKS']='0'
os.environ['ARC3_ACTION_EVIDENCE']='1'
os.environ['ARC3_EPISODE_NOTEBOOK']='1'
os.environ['ARC3_PERSISTENT_DATA']='1' if enabled else '0'
os.environ['TAAF_MINIMAL_DIAGNOSTICS']='1'
os.environ['TAAF_RUN_AS_SUBMISSION']='0'
os.environ['RECORDINGS_DIR']=str(out/'recordings')
import arc_agi
from taaf.game_api import ArcadeSpec,GameAPI
import inference.agent.tool_agent as agent_module
import inference.agent.python_tool_sandbox as sandbox_module
import inference.utils.retained_data as data_module
expected_source=json.loads(os.environ['ARC3_EXPECTED_RESEARCH_SOURCES'])
loaded_source={key:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() for key,module in (
    ('inference/agent/tool_agent.py',agent_module),
    ('inference/agent/python_tool_sandbox.py',sandbox_module),
    ('inference/utils/retained_data.py',data_module))}
if loaded_source!=expected_source:raise RuntimeError('Actual imported research source does not match the sealed archive')
counts=Counter();errors=Counter();drops=Counter();lock=threading.Lock()
original_init=agent_module.ToolAgent.__init__
original_python=agent_module.ToolAgent._run_python_tool

def measured_init(self,*args,**kwargs):
    original_init(self,*args,**kwargs)
    actual=agent_module._get_env_bool('ARC3_PERSISTENT_DATA',False)
    with lock:
        counts['agents']+=1
        counts['feature_flag_mismatch']+=int(actual!=enabled)
        counts['feature_prompt_mismatch']+=int(('Data workspace:' in self._system_prompt)!=enabled)

def measured_python(self,state_path,arguments):
    before=set(getattr(self,'_scratch_data',{}).get('roots',{}))
    syntactic=set()
    try:
        syntactic={n.id for n in ast.walk(ast.parse(str(arguments.get('code',''))))
                   if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)} & before
    except SyntaxError:
        pass
    result=original_python(self,state_path,arguments)
    payload=json.loads(result.content)
    workspace=payload.get('retained_data_workspace')
    with lock:
        counts['python_calls']+=1
        counts['calls_with_prior_names']+=bool(before)
        counts['calls_syntactically_referencing_prior_names']+=bool(syntactic)
        counts['syntactically_referenced_prior_names']+=len(syntactic)
        counts['workspace_payloads']+=isinstance(workspace,dict)
        if isinstance(workspace,dict):
            counts['calls_retaining_names']+=bool(workspace['names'])
            counts['sum_retained_name_counts']+=len(workspace['names'])
            counts['reported_drops']+=workspace['dropped_count']
            for entry in workspace['dropped']:
                reason=entry.get('reason','unknown');drops[reason]+=1
                if ('serialization failed' in reason or 'invalid retained data' in reason):
                    counts['namespace_internal_errors']+=1
        error=str(payload.get('error',''))
        matches=re.findall(r'^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)): ',error,re.M)
        if error:
            errors[matches[-1] if matches else 'unclassified_python_error']+=1
    return result

agent_module.ToolAgent.__init__=measured_init
agent_module.ToolAgent._run_python_tool=measured_python
with (bundle/'benchmark_initial.pkl').open('rb') as f:bm=pickle.load(f)
with (bundle/'deploy_target.pkl').open('rb') as f:target=pickle.load(f)
target.actual_run_as_submission=False;target.is_competition_rerun=False
env_dir='/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files'
catalog=arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE,environments_dir=env_dir)
ids=sorted((e.game_id for e in catalog.available_environments),key=lambda s:hashlib.sha256(s.encode()).hexdigest())
assert len(ids)==25 and len(set(ids))==25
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
        and not any('error:' in (r['solver_note'] or '') or 'analyzer failed' in (r['solver_note'] or '') for r in rows)
        and counts['agents']==25 and counts['feature_flag_mismatch']==0 and counts['feature_prompt_mismatch']==0
        and counts['namespace_internal_errors']==0)
if enabled and (counts['workspace_payloads']==0 or counts['calls_retaining_names']==0):passed=False
if not enabled and counts['workspace_payloads']!=0:passed=False
result={'arm':arm,'state':'PASS' if passed else 'FAIL','enabled':enabled,
        'loaded_source_sha256':loaded_source,
        'policy_budget_seconds':budget,'elapsed_seconds':time.time()-started,'games':rows,
        'workspace_counts':dict(counts),'python_error_counts':dict(errors),'drop_reasons':dict(drops),
        'mean_public_score':sum(r['score'] for r in rows)/25,
        'game_states':dict(Counter(r['state'] for r in rows)),
        'measurement_limit':'syntactic references are not proof of executed reads or model belief adoption'}
(out/'arm-summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='games'}),flush=True)
if not passed:raise RuntimeError('Data-workspace comparison failed action/feature/error criteria')
'''

INITIALIZE = r'''import os,time,threading,json
from pathlib import Path
if os.environ.get('KAGGLE_IS_COMPETITION_RERUN','').strip().lower() in {'1','true'}:
    raise RuntimeError('PUBLIC DATA RESEARCH: NEVER SUBMIT')
os.environ['ARC3_RUN_MODE']='diagnostic'
_COMPARISON_START=time.time();_CHILD=None
def _comparison_hard_stop():
    try:
        Path('/kaggle/working/data-comparison-hard-stop.json').write_text(json.dumps({'state':'HARD_DEADLINE','seconds':39600}))
    finally:
        try:kill_child(globals().get('_CHILD'))
        finally:
            server=globals().get('proc')
            try:
                if server is not None:server.kill()
            finally:os._exit(124)
_COMPARISON_TIMER=threading.Timer(39600,_comparison_hard_stop)
_COMPARISON_TIMER.daemon=True;_COMPARISON_TIMER.start()
'''

RUN = r'''import os,sys,time,json,subprocess
from pathlib import Path
assert RUN_MODE is RunMode.DIAGNOSTIC
_experiment=Path('/tmp/arc3-data-workspace-experiment');_experiment.mkdir(parents=True,exist_ok=True)
(_experiment/'child.py').write_text(_CHILD_SOURCE,encoding='utf-8')
os.environ['ARC3_COMPARISON_BUNDLE']=str(BUNDLE_DIR)
os.environ['ARC3_EXPECTED_RESEARCH_SOURCES']=json.dumps({key:_SOURCE_BUNDLE['files'][key] for key in (
    'inference/agent/tool_agent.py','inference/agent/python_tool_sandbox.py','inference/utils/retained_data.py')})
records=[]
try:
    deadline=_COMPARISON_START+2700
    while not server_healthy(f'http://127.0.0.1:{SERVED_MODEL_PORT}/health'):
        if proc.poll() is not None:raise RuntimeError('Model server died before comparison')
        if time.time()>deadline:raise TimeoutError('Model did not load within 45 minutes')
        time.sleep(3)
    for arm in _ARM_ORDER:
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
        (WORKING_DIR/'data-comparison-summary.json').write_text(json.dumps({
            'kind':'isolated_process_public_data_workspace_comparison_not_private_score','state':'RUNNING',
            'source_archive_sha256':_SOURCE_BUNDLE['archive_sha256'],'controller_sha256':_CONTROLLER_SHA,
            'records':records},indent=2),encoding='utf-8')
        print('Completed data comparison arm',arm,record['mean_public_score'],flush=True)
    wait_idle(f'http://127.0.0.1:{SERVED_MODEL_PORT}')
    final={'kind':'isolated_process_public_data_workspace_comparison_not_private_score','state':'COMPLETE',
           'source_archive_sha256':_SOURCE_BUNDLE['archive_sha256'],'controller_sha256':_CONTROLLER_SHA,
           'elapsed_seconds':time.time()-_COMPARISON_START,'records':records,'order':list(_ARM_ORDER),
           'limitations':['25 public games; no held-out or private-score estimate',
             'equal wall budgets, not equal generated tokens',
             'three repeats do not establish full run/scheduling uncertainty',
             'syntactic prior-name references are not proof of executed reads',
             'fresh policy processes but shared warm SGLang model with idle flushes',
             'no real Kaggle scoring sidecar/Parquet validation']}
    (WORKING_DIR/'data-comparison-summary.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
except BaseException as exc:
    (WORKING_DIR/'data-comparison-failure.json').write_text(json.dumps({
        'type':type(exc).__name__,'message':str(exc)[:1000],'records':records},indent=2),encoding='utf-8')
    raise
finally:
    try:kill_child(_CHILD)
    finally:
        _COMPARISON_TIMER.cancel();proc.terminate()
        try:proc.wait(timeout=20)
        except Exception:proc.kill()
'''


def build_probe(output_dir=None):
    output = Path(output_dir or build.ROOT/'experiments/data-workspace-comparison')
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Research artifact directory must be new; never rebuild an accepted job')
    with tempfile.TemporaryDirectory() as folder:
        report = build.build_candidate(output_dir=folder, kernel_id=KERNEL_ID, action_evidence=True)
        notebook = json.loads((Path(folder)/build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
        meta = json.loads((Path(folder)/'kernel-metadata.json').read_text(encoding='utf-8'))
    compile(CHILD, '<data-workspace-child>', 'exec')
    helpers = inspect.getsource(wait_idle)+'\n'+inspect.getsource(kill_child)
    prelude = ('import os,signal,time\nfrom urllib.error import HTTPError\n'
               'from urllib.request import Request,urlopen\n'+helpers+'\n'+INITIALIZE)
    notebook['cells'].insert(1, build.code_cell(prelude,'data-comparison-initialize'))
    controller_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cells=[]
    for cell in notebook['cells']:
        if cell.get('id')=='arc3-original-16':
            continue
        if cell.get('id')=='arc3-original-20':
            cell = build.code_cell('_CHILD_SOURCE='+repr(CHILD)+'\n_ARM_ORDER='+repr(ARM_ORDER)
                +'\n_CONTROLLER_SHA='+repr(controller_sha)+'\n'+RUN,'data-comparison-run')
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),'<data-comparison>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        cells.append(cell)
    notebook['cells']=cells
    notebook['metadata']['arc3_diagnostic_only']=True
    meta.update(id=KERNEL_ID,title=KERNEL_ID.split('/')[1],code_file=NOTEBOOK_NAME)
    payload=(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n').encode('utf-8')
    output.mkdir(parents=True,exist_ok=True)
    (output/NOTEBOOK_NAME).write_bytes(payload)
    build.write_stable_json(output/'kernel-metadata.json',meta)
    record = {'kind':'experimental_only_never_submit','kernel_id':KERNEL_ID,
        'notebook_sha256':hashlib.sha256(payload).hexdigest(),
        'source_archive_sha256':report['source_archive_sha256'],
        'source_files':report['source_files'],
        'kernel_metadata_sha256':hashlib.sha256((output/'kernel-metadata.json').read_bytes()).hexdigest(),
        'controller_sha256':controller_sha,'child_sha256':hashlib.sha256(CHILD.encode()).hexdigest(),
        'hard_deadline_seconds':HARD_SECONDS,'server_timeout_seconds':41400,
        'arm_policy_seconds':ARM_SECONDS,'order':list(ARM_ORDER),'pairs':[list(p) for p in PAIR_ORDER],
        'fresh_policy_process_per_arm':True,'idle_cache_flush_before_arm':True,'public_games':25,
        'preregistered_screen':{'minimum_mean_gain_points':3.0,'conditional_game_cluster_95_lower_gt':0,
            'all_three_pair_differences_positive':True,'namespace_internal_errors':0,
            'all_six_arms_complete':True,'screen_does_not_authorize_merge_or_submission':True}}
    build.write_stable_json(output/'diagnostic-build.json',record)
    return record


if __name__=='__main__':
    print(json.dumps(build_probe(),indent=2))

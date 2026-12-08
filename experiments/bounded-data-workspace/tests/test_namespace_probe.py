import copy
import hashlib
import json

import pytest

import namespace_probe as probe
from analyze_namespace_probe import analyze


def evidence(gain=10):
    source_files={key:'fixture-sha' for key in ('inference/agent/tool_agent.py',
        'inference/agent/python_tool_sandbox.py','inference/utils/retained_data.py')}
    sealed={'order':list(probe.ARM_ORDER),'pairs':[list(p) for p in probe.PAIR_ORDER],'source_files':source_files,
            'arm_policy_seconds':5400,'source_archive_sha256':'source','controller_sha256':'controller'}
    records=[]
    for arm in probe.ARM_ORDER:
        enabled=arm.startswith('data_')
        rows=[{'game_id':str(i),'state':'cancelled','levels':2,'total_levels':5,'actions':10,
               'non_reset_actions':9,'score':30+i/10+(gain if enabled else 0),
               'recorded_generated_tokens':100,'solver_note':None} for i in range(25)]
        records.append({'arm':arm,'enabled':enabled,'state':'PASS','policy_budget_seconds':5400,
                        'loaded_source_sha256':dict(source_files),
                        'games':rows,'mean_public_score':sum(g['score'] for g in rows)/25,
                        'workspace_counts':{'agents':25,'feature_flag_mismatch':0,
                            'feature_prompt_mismatch':0,'namespace_internal_errors':0,'python_calls':100,
                            'workspace_payloads':100 if enabled else 0,'calls_retaining_names':100 if enabled else 0}})
    return {'kind':'isolated_process_public_data_workspace_comparison_not_private_score','state':'COMPLETE',
            'source_archive_sha256':'source','controller_sha256':'controller',
            'order':list(probe.ARM_ORDER),'records':records,'limitations':['fixture']},sealed


def test_known_paired_effect_and_bootstrap_are_computed_and_do_not_authorize_submission():
    summary,sealed=evidence(10)
    result=analyze(summary,sealed)
    assert result['mean_difference']==pytest.approx(10)
    assert result['conditional_game_cluster_95_interval']==pytest.approx([10,10])
    assert all(p['score_difference']==pytest.approx(10) for p in result['pairs'])
    assert result['games_improved']==25
    assert result['preregistered_public_screen_passed'] is True
    assert result['automatic_merge_or_submission_authorized'] is False


def test_zero_effect_does_not_pass_screen():
    result=analyze(*evidence(0))
    assert result['mean_difference']==0
    assert result['preregistered_public_screen_passed'] is False


@pytest.mark.parametrize('case',['partial','duplicate','unmatched','source','controller','feature',
                                'internal_error','nan_score','nan_mean','wrong_mean','missing_tokens'])
def test_invalid_or_partial_evidence_cannot_produce_uplift_report(case):
    summary,sealed=evidence()
    record=summary['records'][0]
    if case=='partial':summary['records'].pop()
    elif case=='duplicate':record['games'][-1]=copy.deepcopy(record['games'][0])
    elif case=='unmatched':record['games'][0]['game_id']='unknown'
    elif case=='source':summary['source_archive_sha256']='different'
    elif case=='controller':summary['controller_sha256']='different'
    elif case=='feature':record['workspace_counts']['feature_flag_mismatch']=1
    elif case=='internal_error':record['workspace_counts']['namespace_internal_errors']=1
    elif case=='nan_score':record['games'][0]['score']=float('nan')
    elif case=='nan_mean':record['mean_public_score']=float('nan')
    elif case=='wrong_mean':record['mean_public_score']+=1
    elif case=='missing_tokens':del record['games'][0]['recorded_generated_tokens']
    with pytest.raises(ValueError):analyze(summary,sealed)


def test_experiment_compiles_is_private_offline_and_refuses_rebuild(tmp_path):
    record=probe.build_probe(tmp_path)
    nb=json.loads((tmp_path/probe.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    meta=json.loads((tmp_path/'kernel-metadata.json').read_text(encoding='utf-8'))
    assert meta['id']==probe.KERNEL_ID and meta['title']==probe.KERNEL_ID.split('/')[1]
    assert meta['is_private'] and meta['enable_internet'] is False and meta['enable_gpu'] is True
    assert nb['metadata']['arc3_diagnostic_only'] is True
    assert record['order']==['control_1','data_1','data_2','control_2','control_3','data_3']
    assert record['hard_deadline_seconds']==39600
    assert record['notebook_sha256']==hashlib.sha256((tmp_path/probe.NOTEBOOK_NAME).read_bytes()).hexdigest()
    assert record['preregistered_screen']['screen_does_not_authorize_merge_or_submission'] is True
    with pytest.raises(RuntimeError,match='must be new'):probe.build_probe(tmp_path)


def sparse_counter_evidence():
    """Execute the real sealed child's instrumentation, without GPU/model calls."""
    import ast, re, threading
    from collections import Counter
    from types import SimpleNamespace
    from pathlib import Path
    controller_sha = hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest()
    assert controller_sha == '7e63ef85ff69c2ec18710625983266b212875be17c4dea4834cb73c940504689'
    tree = ast.parse(probe.CHILD)
    functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
        and n.name in {'measured_init', 'measured_python'}], type_ignores=[])
    compiled = compile(functions, '<real-sealed-child-instrumentation>', 'exec')
    summary, sealed = evidence(10)
    summary['controller_sha256'] = sealed['controller_sha256'] = controller_sha
    for record in summary['records']:
        enabled = record['enabled']
        payload = {'retained_data_workspace': {'names': ['value'], 'dropped_count': 0, 'dropped': []}} if enabled else {}
        scope = {'ast': ast, 'json': json, 're': re, 'threading': threading,
            'lock': threading.Lock(), 'enabled': enabled, 'counts': Counter(), 'errors': Counter(), 'drops': Counter(),
            'agent_module': SimpleNamespace(_get_env_bool=lambda *args: enabled),
            'original_init': lambda self: setattr(self, '_system_prompt', 'Data workspace:' if enabled else ''),
            'original_python': lambda *args: SimpleNamespace(content=json.dumps(payload))}
        exec(compiled, scope)
        for _ in range(25):
            agent = SimpleNamespace()
            scope['measured_init'](agent)
            scope['measured_python'](agent, None, {'code': 'pass'})
        # This is exactly how the child's PASS predicate reads the Counter.
        assert scope['counts']['namespace_internal_errors'] == 0
        record['workspace_counts'] = json.loads(json.dumps(dict(scope['counts'])))
        assert 'namespace_internal_errors' not in record['workspace_counts']
    return summary, sealed


def test_actual_sealed_counter_zero_serialization_is_accepted_and_marked():
    summary, sealed = sparse_counter_evidence()
    result = analyze(summary, sealed)
    assert result['preregistered_public_screen_passed'] is True
    for arm in result['arms'].values():
        assert arm['workspace_counts']['namespace_internal_errors'] == 0
        assert arm['counter_encoding']['namespace_internal_errors'] == 'implicit_zero_from_sealed_sparse_counter'
    # The raw remote evidence itself must not be edited to add a synthetic key.
    assert all('namespace_internal_errors' not in r['workspace_counts'] for r in summary['records'])


@pytest.mark.parametrize('bad', [1, -1, None, False, '0', 0.0])
def test_explicit_invalid_or_positive_namespace_counter_still_fails(bad):
    summary, sealed = sparse_counter_evidence()
    summary['records'][0]['workspace_counts']['namespace_internal_errors'] = bad
    with pytest.raises(ValueError): analyze(summary, sealed)


def test_missing_zero_only_supported_for_exact_known_serializer():
    summary, sealed = sparse_counter_evidence()
    summary['controller_sha256'] = sealed['controller_sha256'] = 'another-controller'
    with pytest.raises(ValueError): analyze(summary, sealed)
    summary, sealed = sparse_counter_evidence()
    del summary['records'][0]['workspace_counts']['feature_flag_mismatch']
    with pytest.raises(ValueError): analyze(summary, sealed)

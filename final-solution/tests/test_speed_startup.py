import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import build
import budgeted_release_push
import speed_startup as final


@pytest.fixture
def candidate(tmp_path):
    dist = tmp_path / 'candidate'
    build.build_candidate(output_dir=dist, kernel_id='bingdongni/arc3-final-fixture',
                          action_evidence=True)
    path = dist / 'release-manifest.json'
    manifest = final.read_json(path)
    manifest['test_execution'] = {'status': 'passed', 'result': 'unit-test fixture only'}
    build.write_stable_json(path, manifest)
    return dist


def test_preparation_preserves_all_production_cells_except_bounded_run(candidate, tmp_path):
    folder = tmp_path / 'probe'
    sealed = final.prepare(candidate, folder)
    before = final.code_cells(final.read_json(candidate / build.NOTEBOOK_NAME))
    after = final.code_cells(final.read_json(folder / final.NOTEBOOK_NAME))
    assert set(after) == (set(before) - {'arc3-original-20'}) | {'speed-startup-run', 'speed-startup-bootstrap'}
    for key in before.keys() - {'arc3-original-20'}:
        assert after[key] == before[key]
    assert 'KAGGLE_IS_COMPETITION_RERUN' in after['speed-startup-bootstrap']
    assert '_PROBE_FEATURE_COUNTS' in after['speed-startup-run']
    assert '_PROBE_LOADED_SOURCE' in after['speed-startup-run']
    assert 'timedelta(seconds=2400)' in after['speed-startup-run']
    assert 'observe_gateway_output(WORKING_DIR)' not in after['speed-startup-run']
    assert sealed['server_timeout_seconds'] == 5400
    assert sealed['parquet_sink_tested'] is False
    final.verify_packet(folder, candidate)
    for source in after.values():
        compile(source, '<candidate-cold-start>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    with pytest.raises(FileExistsError):
        final.prepare(candidate, folder)


def test_changed_candidate_and_modified_probe_cannot_reuse_packet(candidate, tmp_path):
    folder = tmp_path / 'probe'; final.prepare(candidate, folder)
    nb = candidate / build.NOTEBOOK_NAME
    payload = nb.read_bytes()
    nb.write_bytes(payload + b'\n')
    with pytest.raises(RuntimeError):
        final.verify_packet(folder, candidate)
    nb.write_bytes(payload)
    (folder / final.NOTEBOOK_NAME).write_text('{}')
    with pytest.raises(RuntimeError, match='Sealed diagnostic changed'):
        final.verify_packet(folder, candidate)


@pytest.mark.parametrize('filename', ['startup-qualification.json', 'publication-receipt.json'])
def test_existing_accepted_evidence_is_never_overwritten(candidate, tmp_path, filename):
    path = candidate / filename; path.write_text('{"preserve":true}')
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match='must be preserved'):
        final.prepare(candidate, tmp_path / 'probe')
    assert path.read_bytes() == before


def test_ambiguous_push_is_claimed_once_and_no_competition_request(tmp_path):
    folder = tmp_path / 'probe'; folder.mkdir()
    (folder / 'diagnostic-build.json').write_text('{}')
    summary = tmp_path / 'summary.json'; summary.write_text('{}')
    api = Mock(); api.kernels_push.side_effect = ConnectionError('test lost reply')
    sealed = {'source_archive_sha256': 'source', 'notebook_sha256': 'notebook'}
    with patch.object(final, 'verify_packet', return_value=(sealed, {}, {})), \
         patch.object(final, 'check_completed_equivalence', return_value={'source_archive_sha256': 'source'}), \
         patch.object(final, 'fetch_small_summary', return_value=b'{}'), \
         patch.object(final.gpu_budget, 'check_live', return_value={'available_gpu_hours': 12}):
        with pytest.raises(ConnectionError):
            final.launch(api, folder, tmp_path, summary)
        with pytest.raises(RuntimeError, match='never retry'):
            final.launch(api, folder, tmp_path, summary)
    assert final.read_json(folder / 'push-receipt.json')['state'] == 'push_request_started'
    api.kernels_push.assert_called_once_with(str(folder.resolve()), timeout=5400)
    api.competition_submit_code.assert_not_called()


@pytest.mark.parametrize('failure', ['screen', 'quota'])
def test_launch_failure_does_not_claim_or_consume_gpu(tmp_path, failure):
    folder = tmp_path / 'probe'; folder.mkdir()
    summary = tmp_path / 'summary.json'; summary.write_text('{}')
    api = Mock()
    with patch.object(final, 'verify_packet', return_value=({'source_archive_sha256': 'src'}, {}, {})), \
         patch.object(final, 'check_completed_equivalence', return_value={'source_archive_sha256': 'src'}) as screen, \
         patch.object(final, 'fetch_small_summary', return_value=b'{}' if failure != 'remote' else b'{ }'), \
         patch.object(final.gpu_budget, 'check_live') as budget:
        if failure == 'screen': screen.side_effect = RuntimeError('screen failed')
        if failure == 'quota': budget.side_effect = RuntimeError('reserve too low')
        with pytest.raises(RuntimeError):
            final.launch(api, folder, tmp_path, summary)
    assert not (folder / 'push-receipt.json').exists()
    api.kernels_push.assert_not_called()
    api.competition_submit_code.assert_not_called()


def good_summary(sealed):
    return {'kind': 'real_model_public_competition_REST_cold_start_not_formal_score',
            'state': 'PASS', 'source_archive_sha256': sealed['source_archive_sha256'],
            'requests_before_health_ready': 0, 'model_requests': 2,
            'first_model_request_seconds': 800.0, 'elapsed_seconds': 2401.0,
            'games': [{'game_id': f'fixture-{i}', 'non_reset_actions': 1,
                       'state': 'won', 'solver_note': None} for i in range(2)],
            'candidate_bindings': sealed['candidate_bindings'],
            'loaded_source_sha256': sealed['expected_loaded_source_sha256'],
            'feature_counts': {'agents': 2, 'flag_mismatch': 0, 'prompt_mismatch': 0},
            'segmentation_checks': {'checked_frames': 2, 'mismatches': 0, 'errors': 0},
            'reference_segmentation_sha256': final.REFERENCE_HASH,
            'limitations': ['local test fixture; not a real model run or Kaggle sidecar']}


@pytest.mark.parametrize('change', [
    {'source_archive_sha256': 'old-source'}, {'loaded_source_sha256': {}},
    {'candidate_bindings': {}}, {'requests_before_health_ready': 1},
    {'elapsed_seconds': float('nan')}, {'first_model_request_seconds': None},
    {'feature_counts': {'agents': 2, 'flag_mismatch': False, 'prompt_mismatch': 0}},
    {'feature_counts': {'agents': 2, 'flag_mismatch': 0, 'prompt_mismatch': 1}},
    {'segmentation_checks': {'checked_frames': 2, 'mismatches': 1, 'errors': 0}},
    {'segmentation_checks': {'checked_frames': 0, 'mismatches': 0, 'errors': 0}},
    {'reference_segmentation_sha256': 'wrong'},
])
def test_bad_source_feature_timing_or_candidate_cannot_qualify(change):
    sealed = {'source_archive_sha256': 'src', 'candidate_bindings': {'nb': 'bound'},
              'expected_loaded_source_sha256': {'module': 'actual'}, 'hard_deadline_seconds': 3600}
    summary = good_summary(sealed); summary.update(change)
    with pytest.raises(RuntimeError):
        final.validate_summary(summary, sealed)


def test_only_exact_completed_remote_probe_can_bind_new_qualification(candidate, tmp_path):
    folder = tmp_path / 'probe'; sealed = final.prepare(candidate, folder)
    receipt = {'state': 'pushed', 'version': 1, 'resolved_kernel_id': final.KERNEL_ID,
               'notebook_sha256': sealed['notebook_sha256'],
               'diagnostic_build_sha256': final.digest(folder / 'diagnostic-build.json')}
    build.write_stable_json(folder / 'push-receipt.json', receipt)
    summary_path = tmp_path / 'cold-start-summary.json'
    build.write_stable_json(summary_path, good_summary(sealed))
    api = Mock(); api.kernels_status.return_value = {'status': 'COMPLETE'}
    def pull(reference, *, path, metadata, quiet):
        assert reference == final.KERNEL_ID + '/1'
        for name in (final.NOTEBOOK_NAME, 'kernel-metadata.json'):
            (Path(path) / name).write_bytes((folder / name).read_bytes())
    api.kernels_pull.side_effect = pull
    with patch.object(final, 'fetch_small_summary', return_value=b'{}'):
        with pytest.raises(RuntimeError, match='exact accepted remote output'):
            final.qualify(api, folder, candidate, summary_path)
    assert not (candidate / 'startup-qualification.json').exists()
    with patch.object(final, 'fetch_small_summary', return_value=summary_path.read_bytes()):
        record = final.qualify(api, folder, candidate, summary_path)
    assert record['scope'] == 'startup_only_not_formal_or_private_score'
    assert record['parquet_sink_tested'] is False
    from qualification import verify_startup_qualification
    verify_startup_qualification(candidate, final.read_json(candidate / 'release-manifest.json'))
    proof = (candidate / 'startup-qualification.json').read_bytes()
    with pytest.raises(RuntimeError, match='Preserve existing qualification'):
        final.qualify(api, folder, candidate, summary_path)
    assert (candidate / 'startup-qualification.json').read_bytes() == proof
    api.competition_submit_code.assert_not_called()
    api.kernels_push.assert_not_called()


def test_production_push_respects_reserve_without_changing_timeout(tmp_path):
    dist = tmp_path / 'release'; dist.mkdir()
    build.write_stable_json(dist / 'release-manifest.json',
                            {'manifest_kind': 'release', 'requires_startup_qualification': True})
    build.write_stable_json(dist / build.NOTEBOOK_NAME, {'metadata': {}})
    api = Mock()
    with patch.object(budgeted_release_push, 'verify_startup_qualification'), \
         patch.object(budgeted_release_push.gpu_budget, 'check_live') as gate, \
         patch.object(budgeted_release_push.publish, 'publish') as publisher:
        gate.side_effect = RuntimeError('not enough GPU')
        with pytest.raises(RuntimeError): budgeted_release_push.push(api, dist)
        publisher.assert_not_called()
        gate.side_effect = None; gate.return_value = {'final_reserve_hours': 10}
        budgeted_release_push.push(api, dist)
        publisher.assert_called_once_with(api, root=build.ROOT, dist=dist, push=True, submit=False)
    api.competition_submit_code.assert_not_called()


def test_small_output_fetch_is_versioned_paginated_and_never_bulk_downloads():
    api = Mock()
    api.parse_kernel_string.return_value = ('owner', 'probe', '1')
    api._kernel_version_label.return_value = '1'
    client = Mock()
    api.build_kaggle_client.return_value.__enter__ = Mock(return_value=client)
    api.build_kaggle_client.return_value.__exit__ = Mock(return_value=False)
    listing = client.kernels.kernels_api_client.list_kernel_session_output
    listing.side_effect = [SimpleNamespace(next_page_token='next', files=[
        SimpleNamespace(file_name='weights.bin', url='https://example.invalid/large')]),
        SimpleNamespace(next_page_token='', files=[
            SimpleNamespace(file_name='cold-start-summary.json', url='https://example.invalid/small')])]
    response = Mock()
    response.__enter__ = Mock(return_value=response); response.__exit__ = Mock(return_value=False)
    response.iter_content.return_value = [b'{"state":', b'"PASS"}']
    with patch('requests.get', return_value=response) as get:
        result = final.fetch_small_summary(api, 'owner/probe/1', 'cold-start-summary.json')
    assert result == b'{"state":"PASS"}'
    get.assert_called_once_with('https://example.invalid/small', stream=True, timeout=60)
    assert listing.call_count == 2
    assert all(call.args[0].version_label == '1' for call in listing.call_args_list)
    assert api._set_paging.call_args_list[1].args[2] == 'next'


def test_duplicate_remote_summary_is_rejected_without_downloading():
    api = Mock(); api.parse_kernel_string.return_value = ('owner', 'probe', '1')
    api._kernel_version_label.return_value = '1'
    client = Mock()
    api.build_kaggle_client.return_value.__enter__ = Mock(return_value=client)
    api.build_kaggle_client.return_value.__exit__ = Mock(return_value=False)
    item = SimpleNamespace(file_name='cold-start-summary.json', url='https://example.invalid/small')
    client.kernels.kernels_api_client.list_kernel_session_output.return_value = SimpleNamespace(
        next_page_token='', files=[item, item])
    with patch('requests.get') as get:
        with pytest.raises(RuntimeError, match='exactly one'):
            final.fetch_small_summary(api, 'owner/probe/1', 'cold-start-summary.json')
    get.assert_not_called()


def test_changed_policy_or_other_source_cannot_use_exact_semantics_gate(candidate):
    manifest = final.read_json(candidate / 'release-manifest.json')
    notebook = final.read_json(candidate / build.NOTEBOOK_NAME)
    kernel = final.read_json(candidate / 'kernel-metadata.json')
    bad = copy.deepcopy(manifest)
    bad['source_files']['inference/agent/prompts.py'] = 'changed'
    with pytest.raises(RuntimeError, match='Only the exact segmentation'):
        final.verify_scored_baseline(bad, notebook, kernel)
    bad_nb = copy.deepcopy(notebook)
    next(c for c in bad_nb['cells'] if c.get('id') == 'arc3-original-20')['source'].append('\n# altered\n')
    with pytest.raises(RuntimeError, match='Production runtime'):
        final.verify_scored_baseline(manifest, bad_nb, kernel)


def test_sample_or_failed_equivalence_cannot_launch_gpu(tmp_path):
    sample = {'kind': 'exact_output_equivalence_and_local_CPU_timing_not_policy_score',
              'state': 'PASS', 'per_session_limit': 10, 'mismatches': 0,
              'total_frames': 1000, 'available_frames': 51171}
    path = tmp_path / 'sample.json'
    build.write_stable_json(path, sample)
    with pytest.raises(RuntimeError, match='Complete hash-bound'):
        final.check_completed_equivalence(path, {'source_files': {final.SOURCE_KEYS[-1]: 'source'}})


def test_runtime_instrument_uses_real_frames_and_detects_mismatch(tmp_path):
    import sys
    import threading
    import time
    import types
    import inference.agent
    import inference.utils
    import inference.agent.runtime_state as state
    from inference.utils.segmentation import segment_layer
    agent = types.ModuleType('inference.agent.tool_agent')
    sandbox = types.ModuleType('inference.agent.python_tool_sandbox')
    segmentation = types.ModuleType('inference.utils.segmentation')
    segmentation.segment_layer = segment_layer
    expected = {}
    for i, (key, module) in enumerate(zip(final.SOURCE_KEYS, (agent, sandbox, segmentation))):
        path = tmp_path / f'module-{i}.py'
        path.write_text(f'# fixture {i}\n')
        module.__file__ = str(path)
        expected[key] = final.digest(path)
    calls = []
    class Agent:
        def __init__(self): self._system_prompt = 'Scored baseline prompt'
        def _run_python_tool(self, path, arguments):
            calls.append(arguments)
            return {'original': arguments}
    agent.ToolAgent = Agent
    agent._get_env_bool = lambda *args: False
    scope = {'Path': Path, 'hashlib': hashlib, 'types': types, 'time': time,
             '_PROBE_SOURCE_KEYS': final.SOURCE_KEYS, '_SOURCE_BUNDLE': {'files': expected},
             '_ProbeAgent': Agent, '_PROBE_LOCK': threading.Lock(),
             '_PROBE_REFERENCE_SOURCE': final.REFERENCE.read_bytes().decode('utf-8')}
    frame = state.Frame(grid=((0, 0, 0), (0, 1, 0), (0, 0, 0)), step=1, level=1)
    with patch.dict(sys.modules, {m.__name__: m for m in (agent, sandbox, segmentation)}), \
         patch.object(inference.agent, 'tool_agent', agent), \
         patch.object(inference.agent, 'python_tool_sandbox', sandbox), \
         patch.object(inference.utils, 'segmentation', segmentation), \
         patch.object(state, 'load_runtime_state', return_value=(frame, [])):
        exec(final.INSTRUMENT, scope)
        instance = Agent()
        assert instance._run_python_tool('state', {'code': 'print(1)'}) == {'original': {'code': 'print(1)'}}
        # Duplicate frames are not measured a second time; original tools still run.
        instance._run_python_tool('state', {'code': 'print(2)'})
        assert scope['_PROBE_SEGMENTATION']['checked_frames'] == 1
        assert scope['_PROBE_SEGMENTATION']['mismatches'] == 0
        scope['_PROBE_FRAME_HASHES'].clear()
        segmentation.segment_layer = lambda *args: {'corrupt': True}
        with pytest.raises(RuntimeError, match='differs from scored source'):
            instance._run_python_tool('state', {'code': 'must not execute'})
    assert len(calls) == 2
    assert scope['_PROBE_SEGMENTATION']['mismatches'] == 1
    assert scope['_PROBE_SEGMENTATION']['errors'] == 1
    assert scope['_PROBE_FEATURE_COUNTS'] == {'agents': 1, 'flag_mismatch': 0, 'prompt_mismatch': 0}



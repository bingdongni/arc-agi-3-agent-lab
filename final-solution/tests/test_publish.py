import copy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import publish


def test_real_sdk_queued_status_is_not_lost_as_zero():
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusResponse
    response = ApiGetKernelSessionStatusResponse()
    assert response.to_dict() == {}
    assert publish.kernel_status_name(response) == 'QUEUED'
    with pytest.raises(RuntimeError, match='no explicit status'):
        publish.kernel_status_name(response.to_dict())


def test_title_slug_change_preserves_push_and_stops_before_submission(tmp_path):
    import json
    dist = tmp_path / 'dist'
    dist.mkdir()
    (dist / 'release-manifest.json').write_text(json.dumps({'test_execution': {'status': 'passed'}}))
    (dist / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'fixture/requested-id', 'is_private': True, 'enable_internet': False}))
    (dist / publish.build.NOTEBOOK_NAME).write_text(json.dumps({'cells': []}))
    pushed = SimpleNamespace(version_number=1, to_dict=lambda: {'ref': '/code/fixture/title-derived-id'})
    api = Mock()
    api.kernels_push.return_value = pushed
    with patch.object(publish, 'verify_manifest'), patch.object(publish, 'read_allowance', return_value=1):
        with pytest.raises(RuntimeError, match='different notebook id'):
            publish.publish(api, root=tmp_path, push=True, submit=True)
    receipt = json.loads((dist / 'publication-receipt.json').read_text())
    assert receipt['push_response']['ref'] == '/code/fixture/title-derived-id'
    assert receipt['state'] == 'pushed'
    api.competition_submit_code.assert_not_called()
    api.kernels_status.assert_not_called()


def test_ambiguous_push_retains_a_claim_and_cannot_be_retried(tmp_path):
    import json
    dist=tmp_path/'dist';dist.mkdir()
    (dist/'release-manifest.json').write_text(json.dumps({'test_execution':{'status':'passed'}}))
    (dist/'kernel-metadata.json').write_text(json.dumps({
        'id':'fixture/kernel','is_private':True,'enable_internet':False}))
    (dist/publish.build.NOTEBOOK_NAME).write_text(json.dumps({'cells':[]}))
    api=Mock();api.kernels_push.side_effect=ConnectionError('fixture lost reply')
    with patch.object(publish,'verify_manifest'):
        with pytest.raises(ConnectionError):publish.publish(api,root=tmp_path,push=True)
        assert json.loads((dist/'publication-receipt.json').read_text())['state']=='push_request_started'
        assert (dist/'publication-push-claim.json').exists()
        with pytest.raises(RuntimeError,match='unresolved outcome'):
            publish.publish(api,root=tmp_path,push=True)
    assert api.kernels_push.call_count==1
    api.competition_submit_code.assert_not_called()


@pytest.mark.parametrize('state', ['pushed', 'submitted'])
def test_existing_publication_cannot_be_overwritten_by_another_push(tmp_path, state):
    import json
    dist = tmp_path / 'dist'
    dist.mkdir()
    (dist / 'release-manifest.json').write_text(json.dumps({'test_execution': {'status': 'passed'}}))
    (dist / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'fixture/kernel', 'is_private': True, 'enable_internet': False}))
    before = json.dumps({'state': state, 'submission_response': {'ref': 57825216}})
    (dist / 'publication-receipt.json').write_text(before)
    api = Mock()
    with patch.object(publish, 'verify_manifest'):
        with pytest.raises(RuntimeError, match='receipt must be preserved'):
            publish.publish(api, root=tmp_path, push=True)
    assert (dist / 'publication-receipt.json').read_text() == before
    api.kernels_push.assert_not_called()
    api.competition_submit_code.assert_not_called()


@pytest.mark.parametrize('allowed', [0, -1, None, False, '1'])
def test_submission_allowance_fails_closed(allowed):
    with pytest.raises(RuntimeError, match='no submission request'):
        publish.check_allowance(allowed)


def test_remote_version_compares_executable_cells_not_render_metadata():
    local = {'cells': [{'cell_type': 'code', 'source': ['x=1\r\n']},
                       {'cell_type': 'markdown', 'source': ['text']}]}
    remote = copy.deepcopy(local)
    remote['cells'][0]['source'] = 'x=1\n'
    remote['metadata'] = {'render_time': 'different'}
    assert publish.verify_remote(local, remote)
    remote['cells'][0]['source'] = 'x=2\n'
    with pytest.raises(RuntimeError, match='execution cells differ'):
        publish.verify_remote(local, remote)


@pytest.mark.parametrize('key', ['enable_gpu', 'enable_internet', 'docker_image', 'machine_shape', 'model_sources'])
def test_remote_runtime_and_inputs_cannot_change_silently(key):
    original = {'enable_gpu': True, 'enable_internet': False, 'docker_image': 'pinned',
                'machine_shape': 'NvidiaRtxPro6000', 'model_sources': ['owner/model/Transformers/default/1']}
    modified = copy.deepcopy(original)
    modified[key] = [] if key == 'model_sources' else 'changed'
    with pytest.raises(RuntimeError, match=f'Remote {key}'):
        publish.verify_remote_metadata(original, modified)


def test_zero_allowance_prevents_both_push_and_submission(tmp_path):
    import json
    dist = tmp_path / 'dist'
    dist.mkdir()
    (dist / 'release-manifest.json').write_text(json.dumps({'test_execution': {'status': 'passed'}}))
    (dist / 'kernel-metadata.json').write_text(json.dumps({'id': 'fixture/kernel', 'is_private': True, 'enable_internet': False}))
    api = Mock()
    with patch.object(publish, 'verify_manifest'), patch.object(publish, 'read_allowance', return_value=0):
        with pytest.raises(RuntimeError, match='no submission request'):
            publish.publish(api, root=tmp_path, push=True, submit=True)
    api.kernels_push.assert_not_called()
    api.competition_submit_code.assert_not_called()


@pytest.mark.parametrize('typed_status', [True, False])
def test_exact_version_receipt_accepts_real_sdk_status_type(tmp_path, typed_status):
    import json
    from pathlib import Path
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelSessionStatusResponse, KernelWorkerStatus,
    )
    dist = tmp_path / 'dist'
    dist.mkdir()
    manifest = {'test_execution': {'status': 'passed'}, 'policy_features': {}}
    metadata = {'id': 'fixture/kernel', 'is_private': True, 'enable_internet': False}
    notebook = {'cells': [{'cell_type': 'code', 'source': ['x=1\n']}]}
    (dist / 'release-manifest.json').write_text(json.dumps(manifest))
    (dist / 'kernel-metadata.json').write_text(json.dumps(metadata))
    (dist / publish.build.NOTEBOOK_NAME).write_text(json.dumps(notebook))
    api = Mock()
    status = ApiGetKernelSessionStatusResponse()
    status.status = KernelWorkerStatus.COMPLETE
    api.kernels_status.return_value = status if typed_status else status.to_dict()

    def pull(reference, *, path, metadata, quiet):
        assert reference == 'fixture/kernel/4'
        folder = Path(path)
        (folder / 'remote.ipynb').write_text(json.dumps(notebook))
        (folder / 'kernel-metadata.json').write_text(
            (dist / 'kernel-metadata.json').read_text())

    api.kernels_pull.side_effect = pull
    with patch.object(publish, 'verify_manifest'):
        result = publish.publish(api, root=tmp_path, version=4, wait_seconds=0)
    assert result['state'] == 'remote_verified'
    assert result['version'] == 4
    assert json.loads((dist / 'publication-receipt.json').read_text()) == result
    api.kernels_push.assert_not_called()
    api.competition_submit_code.assert_not_called()

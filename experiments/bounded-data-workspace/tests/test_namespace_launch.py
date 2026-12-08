import json
import hashlib
from datetime import datetime,timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import launch_namespace_probe as launch


def quota(hours=20,reserved=0):
    return {'gpuQuota':{'totalTimeAllowed':{'seconds':108000},
        'timeUsed':{'seconds':int((30-hours-reserved)*3600)},'timeReserved':{'seconds':reserved*3600}}}


def setup(monkeypatch,tmp_path):
    folder=tmp_path/'experiment';folder.mkdir()
    monkeypatch.setattr(launch,'ready',lambda root:(folder,{'kernel_id':'fixture/research'}))
    api=Mock()
    api.kernels_push.return_value=SimpleNamespace(version_number=1,
        to_dict=lambda:{'ref':'/code/fixture/research','versionNumber':1})
    return api


def test_launcher_only_pushes_once_and_never_requests_competition(monkeypatch,tmp_path):
    api=setup(monkeypatch,tmp_path)
    now=datetime(2026,11,1,13,tzinfo=timezone.utc)
    result=launch.launch(tmp_path,api=api,quota_reader=quota,now=now)
    assert result['state']=='pushed' and result['version']==1
    assert result['resolved_kernel_id']=='fixture/research'
    assert api.kernels_push.call_args.kwargs['timeout']==41400
    with pytest.raises(RuntimeError,match='already claimed'):
        launch.launch(tmp_path,api=api,quota_reader=quota,now=now)
    assert api.kernels_push.call_count==1
    api.competition_submit_code.assert_not_called()


def test_ambiguous_response_preserves_claim_and_blocks_retry(monkeypatch,tmp_path):
    api=setup(monkeypatch,tmp_path)
    api.kernels_push.side_effect=ConnectionError('lost response')
    kwargs={'api':api,'quota_reader':quota,'now':datetime(2026,11,1,13,tzinfo=timezone.utc)}
    with pytest.raises(ConnectionError):launch.launch(tmp_path,**kwargs)
    p=tmp_path/'reports/data-comparison-push-20261101.json'
    assert json.loads(p.read_text())['state']=='push_request_started'
    with pytest.raises(RuntimeError,match='already claimed'):launch.launch(tmp_path,**kwargs)
    assert api.kernels_push.call_count==1


@pytest.mark.parametrize('hours,reserved',[(12.999,0),(20,1)])
def test_quota_blocks_before_push_or_claim(monkeypatch,tmp_path,hours,reserved):
    api=setup(monkeypatch,tmp_path)
    with pytest.raises(RuntimeError,match='13 raw free'):
        launch.launch(tmp_path,api=api,quota_reader=lambda:quota(hours,reserved),
                      now=datetime(2026,11,1,13,tzinfo=timezone.utc))
    assert not (tmp_path/'reports/data-comparison-push-20261101.json').exists()
    api.kernels_push.assert_not_called()


def test_cutoff_blocks_before_loading_or_mutating(monkeypatch,tmp_path):
    api=Mock()
    ready=Mock();monkeypatch.setattr(launch,'ready',ready)
    with pytest.raises(RuntimeError,match='cutoff'):
        launch.launch(tmp_path,api=api,quota_reader=quota,now=launch.CUTOFF)
    ready.assert_not_called()
    api.kernels_push.assert_not_called()


def test_tested_source_or_artifact_changes_prevent_readiness(tmp_path):
    folder=tmp_path/'experiments/data-workspace-comparison';folder.mkdir(parents=True)
    names=['launch_namespace_probe.py','namespace_probe.py','analyze_namespace_probe.py',
           'tests/test_namespace_probe.py','tests/test_namespace_launch.py','source/tests/test_retained_data.py',
           'build.py','release/runtime.py','reports/pytest.txt',
           'source/inference/fixture.py','experiments/data-workspace-comparison/'+launch.probe.NOTEBOOK_NAME,
           'experiments/data-workspace-comparison/kernel-metadata.json']
    for name in names:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture\n')
    digest=lambda name:hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()
    archive=launch.build.source_archive(tmp_path/'source')
    hashes={'notebook_sha256':digest('experiments/data-workspace-comparison/'+launch.probe.NOTEBOOK_NAME),
            'kernel_metadata_sha256':digest('experiments/data-workspace-comparison/kernel-metadata.json'),
            'controller_sha256':digest('namespace_probe.py')}
    sealed={**hashes,'source_archive_sha256':archive['archive_sha256'],'source_files':archive['files'],
            'kernel_id':launch.probe.KERNEL_ID,'order':list(launch.probe.ARM_ORDER)}
    evidence={**hashes,'source_archive_sha256':archive['archive_sha256'],'status':'tests_passed','failed':0,
              'tested_files':{name:digest(name) for name in names[:8]},
              'test_log':'reports/pytest.txt','test_log_sha256':digest('reports/pytest.txt')}
    (folder/'diagnostic-build.json').write_text(json.dumps(sealed))
    report=tmp_path/'reports/data-workspace-readiness-20261101.json';report.write_text(json.dumps(evidence))
    assert launch.ready(tmp_path)[1]['source_archive_sha256']==archive['archive_sha256']
    (tmp_path/'source/inference/fixture.py').write_text('changed')
    with pytest.raises(RuntimeError,match='inference source changed'):launch.ready(tmp_path)
    (tmp_path/'source/inference/fixture.py').write_bytes(b'fixture\n')
    (tmp_path/'namespace_probe.py').write_text('changed')
    with pytest.raises(RuntimeError,match='file changed'):launch.ready(tmp_path)

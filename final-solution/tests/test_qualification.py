import copy
import hashlib
import json
from unittest.mock import Mock,patch

import pytest

import build
import publish
from qualification import check_summary, startup_artifacts_compatible, verify_startup_qualification


def summary():
    return {'kind':'real_model_public_competition_REST_cold_start_not_formal_score',
            'state':'PASS','source_archive_sha256':'source',
            'requests_before_health_ready':0,'model_requests':2,
            'games':[{'non_reset_actions':1,'state':'won','solver_note':None} for _ in range(2)]}


@pytest.mark.parametrize('change', [
    {'state':'FAIL'}, {'source_archive_sha256':'other'}, {'requests_before_health_ready':1},
    {'requests_before_health_ready':False}, {'model_requests':0}, {'games':[]},
    {'games':[{'non_reset_actions':0,'state':'crashed'}]*2},
])
def test_bad_or_mismatched_cold_start_cannot_qualify(change):
    data=summary();data.update(change)
    with pytest.raises(RuntimeError):check_summary(data,'source')


def test_passing_summary_is_only_startup_evidence():
    check_summary(summary(),'source')


def test_pending_qualification_stops_before_allowance_or_submission(tmp_path):
    dist=tmp_path/'dist';dist.mkdir()
    (dist/'release-manifest.json').write_text(json.dumps({
        'test_execution':{'status':'passed'},'requires_startup_qualification':True,
        'startup_qualification':{'status':'pending'}}))
    (dist/'kernel-metadata.json').write_text(json.dumps({
        'id':'fixture/kernel','is_private':True,'enable_internet':False}))
    api=Mock()
    with patch.object(publish,'verify_manifest'), patch.object(publish,'read_allowance') as allowance:
        with pytest.raises(RuntimeError,match='qualification is pending'):
            publish.publish(api,root=tmp_path,submit=True,version=1)
    allowance.assert_not_called()
    api.competition_submit_code.assert_not_called()
    api.kernels_push.assert_not_called()


def test_qualification_is_bound_to_the_release_and_its_own_hash(tmp_path):
    record={'scope':'startup_only_not_formal_or_private_score', 'notebook_sha256':'nb',
            'kernel_metadata_sha256':'meta','source_archive_sha256':'src'}
    path=tmp_path/'startup-qualification.json';path.write_text(json.dumps(record))
    manifest={**record,'requires_startup_qualification':True,
              'startup_qualification':{'status':'passed','sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}
    verify_startup_qualification(tmp_path,manifest)
    modified=copy.deepcopy(manifest);modified['notebook_sha256']='changed'
    with pytest.raises(RuntimeError,match='bind this release'):
        verify_startup_qualification(tmp_path,modified)
    path.write_text('{}')
    with pytest.raises(RuntimeError,match='pending or changed'):
        verify_startup_qualification(tmp_path,manifest)


def test_repaired_output_contract_keeps_the_probe_startup_cells(tmp_path):
    from pathlib import Path
    # Preserved accepted diagnostic, including the old output-only runtime
    # functions. New release startup/serving cells must match it exactly.
    probe_path=build.ROOT/'experiments/cold-start-recovery/arc3-cold-start-recovery.ipynb'
    if not probe_path.exists():
        pytest.skip('Preserved real-model diagnostic is not present in this checkout')
    build.build_candidate(output_dir=tmp_path,action_evidence=True)
    candidate=json.loads((tmp_path/build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    probe=json.loads(probe_path.read_text(encoding='utf-8'))
    startup_artifacts_compatible(candidate,probe)
    changed=copy.deepcopy(candidate)
    next(c for c in changed['cells'] if c.get('id')=='arc3-original-12')['source']=['pass\n']
    with pytest.raises(RuntimeError,match='setup/server cell 12'):
        startup_artifacts_compatible(changed,probe)

import copy
import hashlib
import json
import sqlite3
from datetime import datetime,timezone
from unittest.mock import Mock

import pytest

import build
import publish
import reviewed_publish as reviewed

NOW=datetime(2026,11,2,1,tzinfo=timezone.utc)


def fixture(tmp_path):
    dist=tmp_path/'candidate';dist.mkdir()
    nb={'metadata':{},'cells':[{'cell_type':'code','source':['x=1\n']}]}
    manifest={'manifest_kind':'release','source_archive_sha256':'a'*64}
    kernel={'id':'fixture/approved-final'}
    for name,value in ((build.NOTEBOOK_NAME,nb),('release-manifest.json',manifest),('kernel-metadata.json',kernel)):
        (dist/name).write_text(json.dumps(value))
    approval={'state':'explicit_user_approval','approved':True,'user_reply':'Fixture explicit approval.',
        'competition':publish.COMPETITION,'kernel_id':kernel['id'],'version':1,'utc_day':'2026-11-02',
        'notebook_sha256':reviewed.digest(dist/build.NOTEBOOK_NAME),
        'kernel_metadata_sha256':reviewed.digest(dist/'kernel-metadata.json'),
        'release_manifest_sha256':reviewed.digest(dist/'release-manifest.json'),
        'source_archive_sha256':'a'*64,'execution_cells_sha256':publish.code_digest(nb),
        'approved_at_utc':'2026-11-02T00:30:00+00:00','expires_at_utc':'2026-11-02T23:59:00+00:00'}
    path=tmp_path/'approval.json';path.write_text(json.dumps(approval))
    return dist,path,approval


def test_approval_is_bound_to_exact_release_and_cannot_authorize_changed_bytes(tmp_path):
    dist,path,_=fixture(tmp_path)
    assert reviewed.verify_approval(dist,path,1,now=NOW)['kernel_id']=='fixture/approved-final'
    (dist/build.NOTEBOOK_NAME).write_text('{"metadata":{},"cells":[]}')
    with pytest.raises(RuntimeError,match='exact candidate: notebook_sha256'):
        reviewed.verify_approval(dist,path,1,now=NOW)


@pytest.mark.parametrize('key,value',[
    ('approved',False),('version',True),('version',2),('kernel_id','fixture/other'),
    ('utc_day','2026-11-01'),('source_archive_sha256','b'*64),('user_reply',''),
    ('approved_at_utc','2026-11-03T00:00:00+00:00'),('expires_at_utc','2026-11-02T00:59:00+00:00'),
    ('expires_at_utc','2026-11-03T00:01:00+00:00')])
def test_invalid_or_stale_approvals_fail_closed(tmp_path,key,value):
    dist,path,approval=fixture(tmp_path)
    approval[key]=value;path.write_text(json.dumps(approval))
    with pytest.raises(RuntimeError):reviewed.verify_approval(dist,path,1,now=NOW)


def test_missing_approval_stops_before_api_and_ledger_mutation(tmp_path):
    api=Mock()
    with pytest.raises(RuntimeError,match='Explicit user approval'):
        reviewed.submit_reviewed(api,dist=tmp_path,approval_path=None,version=1,now=NOW)
    assert api.mock_calls==[]
    assert list(tmp_path.iterdir())==[]


@pytest.mark.parametrize('when',[reviewed.FINAL_START.replace(day=1),reviewed.DEADLINE])
def test_final_window_is_enforced_even_with_approval(tmp_path,when):
    dist,path,_=fixture(tmp_path)
    with pytest.raises(RuntimeError,match='Outside'):
        reviewed.verify_approval(dist,path,1,now=when)


def test_diagnostic_cannot_be_approved_for_submission(tmp_path):
    dist,path,_=fixture(tmp_path)
    nb=json.loads((dist/build.NOTEBOOK_NAME).read_text());nb['metadata']['arc3_diagnostic_only']=True
    (dist/build.NOTEBOOK_NAME).write_text(json.dumps(nb))
    with pytest.raises(RuntimeError,match='Diagnostic'):
        reviewed.verify_approval(dist,path,1,now=NOW)


def test_unresolved_shared_claim_blocks_and_preserves_ledger(tmp_path,monkeypatch):
    dist,path,_=fixture(tmp_path)
    ledger=tmp_path/'original-claims.sqlite'
    with sqlite3.connect(ledger) as connection:
        connection.execute('CREATE TABLE claims(claim_id TEXT,state TEXT)')
        connection.execute("INSERT INTO claims VALUES ('unknown-request','claimed')")
    before=ledger.read_bytes()
    monkeypatch.setattr(reviewed,'CLAIM_DATABASE',ledger)
    api=Mock()
    with pytest.raises(RuntimeError,match='unresolved canonical claim'):
        reviewed.submit_reviewed(api,dist=dist,approval_path=path,version=1,now=NOW)
    assert ledger.read_bytes()==before and api.mock_calls==[]


def test_reviewed_path_uses_original_ledger_and_rechecks_approval_before_claim(tmp_path,monkeypatch):
    dist,path,_=fixture(tmp_path)
    ledger=tmp_path/'original-claims.sqlite'
    with sqlite3.connect(ledger) as connection:
        connection.execute('CREATE TABLE claims(claim_id TEXT,state TEXT)')
        connection.execute("INSERT INTO claims VALUES ('prior','accepted')")
    monkeypatch.setattr(reviewed,'CLAIM_DATABASE',ledger)
    publisher=Mock(return_value={'state':'submitted'})
    monkeypatch.setattr(publish,'publish',publisher)
    api=Mock()
    assert reviewed.submit_reviewed(api,dist=dist,approval_path=path,version=1,now=NOW)['state']=='submitted'
    assert publisher.call_args.kwargs['claim_database']==ledger
    path.unlink()
    with pytest.raises(RuntimeError,match='Explicit user approval'):
        publisher.call_args.kwargs['before_submit']()
    assert api.mock_calls==[]


def test_same_version_of_different_notebooks_uses_distinct_remote_audits(tmp_path,monkeypatch):
    monkeypatch.setattr(publish,'verify_manifest',lambda *a,**kw:None)
    api=Mock();api.kernels_status.return_value={'status':'COMPLETE'}
    pulled=[]
    def pull(reference,*,path,metadata,quiet):
        directory=__import__('pathlib').Path(path);pulled.append(directory)
        (directory/(reference.split('/')[1]+'.ipynb')).write_text(json.dumps({'cells':[]}))
        (directory/'kernel-metadata.json').write_text(json.dumps({'is_private':True,'enable_internet':False}))
    api.kernels_pull.side_effect=pull
    for name in ('first','second'):
        dist=tmp_path/name;dist.mkdir()
        (dist/build.NOTEBOOK_NAME).write_text(json.dumps({'cells':[]}))
        (dist/'release-manifest.json').write_text(json.dumps({'test_execution':{'status':'passed'}}))
        (dist/'kernel-metadata.json').write_text(json.dumps({'id':'fixture/'+name,'is_private':True,'enable_internet':False}))
        assert publish.publish(api,root=tmp_path,dist=dist,version=1)['state']=='remote_verified'
    assert len(set(pulled))==2
    assert all(len(list(p.glob('*.ipynb')))==1 for p in pulled)
    api.competition_submit_code.assert_not_called()

"""Final competition request requires fresh user approval of one exact release.

No approval file is created by this tool. It must be recorded from the user's
explicit reply after the concrete artifact/version and evidence were presented.
"""
import argparse
import hashlib
import json
import os
import sqlite3
from datetime import datetime,timezone
from pathlib import Path

import build
import publish

FINAL_START=datetime(2026,11,2,tzinfo=timezone.utc)
DEADLINE=datetime(2026,11,2,23,59,tzinfo=timezone.utc)
CLAIM_DATABASE=Path(r'D:\Kaggle\arc3-final-20261030\reports\submission-claims.sqlite')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_approval(dist,approval_path,version,*,now=None):
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None or not FINAL_START<=now<DEADLINE:
        raise RuntimeError('Outside the final allowed UTC submission window; no request sent')
    if approval_path is None or not Path(approval_path).is_file():
        raise RuntimeError('Explicit user approval of the reviewed exact candidate is required; no request sent')
    if type(version) is not int or version<1:
        raise RuntimeError('Approval requires an explicit positive version')
    dist=Path(dist)
    approval=json.loads(Path(approval_path).read_text(encoding='utf-8'))
    manifest=json.loads((dist/'release-manifest.json').read_text(encoding='utf-8'))
    kernel=json.loads((dist/'kernel-metadata.json').read_text(encoding='utf-8'))
    notebook=json.loads((dist/build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    if manifest.get('manifest_kind')!='release' or notebook.get('metadata',{}).get('arc3_diagnostic_only'):
        raise RuntimeError('Diagnostic or non-release artifacts cannot be submitted')
    expected={'competition':publish.COMPETITION,'kernel_id':kernel['id'],'version':version,
        'utc_day':'2026-11-02','notebook_sha256':digest(dist/build.NOTEBOOK_NAME),
        'kernel_metadata_sha256':digest(dist/'kernel-metadata.json'),
        'release_manifest_sha256':digest(dist/'release-manifest.json'),
        'source_archive_sha256':manifest['source_archive_sha256'],
        'execution_cells_sha256':publish.code_digest(notebook)}
    if approval.get('state')!='explicit_user_approval' or approval.get('approved') is not True:
        raise RuntimeError('No recorded explicit user approval')
    for key,value in expected.items():
        if type(approval.get(key)) is not type(value) or approval[key]!=value:
            raise RuntimeError('Approval does not bind this exact candidate: '+key)
    if not isinstance(approval.get('user_reply'),str) or not approval['user_reply'].strip():
        raise RuntimeError('The explicit user reply must be preserved')
    try:
        approved_at=datetime.fromisoformat(approval['approved_at_utc'])
        expires=datetime.fromisoformat(approval['expires_at_utc'])
    except (KeyError,TypeError,ValueError) as exc:
        raise RuntimeError('Invalid approval times') from exc
    if (approved_at.tzinfo is None or expires.tzinfo is None
            or not approved_at<=now<expires<=DEADLINE):
        raise RuntimeError('Approval is expired, future-dated or exceeds the competition deadline')
    return {**expected,'approval_sha256':digest(approval_path)}


def submit_reviewed(api,*,dist,approval_path,version,root=build.ROOT,now=None):
    verified=verify_approval(dist,approval_path,version,now=now)
    # All worktrees share the original accepted/unresolved claims. An absent
    # ledger is a reconciliation failure, not permission to create an empty one.
    if not CLAIM_DATABASE.is_file():
        raise RuntimeError('Canonical submission ledger missing; reconcile before any request')
    with sqlite3.connect(CLAIM_DATABASE.resolve().as_uri()+'?mode=ro',uri=True) as connection:
        unresolved=connection.execute("SELECT claim_id FROM claims WHERE state<>'accepted'").fetchall()
    if unresolved:
        raise RuntimeError('An unresolved canonical claim exists; reconcile without retrying')
    return publish.publish(api,root=root,dist=dist,submit=True,version=version,
                           claim_database=CLAIM_DATABASE,
                           before_submit=lambda:verify_approval(dist,approval_path,version,now=now))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dist',type=Path,required=True)
    parser.add_argument('--approval',type=Path,required=True)
    parser.add_argument('--version',type=int,required=True)
    args=parser.parse_args()
    # Fail before authentication, remote mutation or local claims when unapproved.
    verify_approval(args.dist,args.approval,args.version)
    credentials=json.loads((build.ROOT.parent/'api.json').read_text(encoding='utf-8-sig'))
    os.environ['KAGGLE_API_TOKEN']=credentials['key']
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    print(json.dumps(submit_reviewed(api,dist=args.dist,approval_path=args.approval,version=args.version),indent=2))


if __name__=='__main__':main()

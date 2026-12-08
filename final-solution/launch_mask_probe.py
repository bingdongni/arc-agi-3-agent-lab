"""One prequalified experimental GPU push, with no competition API request."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime,timezone
from pathlib import Path

import build
from qualification import verify_startup_qualification
from validate_release import verify_manifest


def require_ready(root):
    root=Path(root)
    candidate=root/'candidates/recovery-20261031'
    manifest=json.loads((candidate/'release-manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('requires_startup_qualification'):
        raise RuntimeError('Recovery qualification is required before the next GPU experiment')
    verify_startup_qualification(candidate,manifest)
    verify_manifest(candidate/'release-manifest.json',candidate/build.NOTEBOOK_NAME,
        candidate/'kernel-metadata.json',source_root=root/'source',builder_path=root/'build.py',
        runtime_path=root/'release/runtime.py',test_root=root)
    folder=root/'experiments/mask-evidence-comparison'
    record=json.loads((folder/'diagnostic-build.json').read_text(encoding='utf-8'))
    ready=json.loads((root/'reports/mask-probe-readiness-20261031.json').read_text(encoding='utf-8'))
    if ready.get('status')!='tests_passed':raise RuntimeError('Experimental checks are not recorded')
    files={'notebook_sha256':folder/'arc3-mask-evidence-comparison.ipynb',
           'kernel_metadata_sha256':folder/'kernel-metadata.json',
           'prototype_sha256':root/'component_evidence_research.py',
           'controller_sha256':root/'mask_probe.py'}
    for key,path in files.items():
        value=hashlib.sha256(path.read_bytes()).hexdigest()
        if value!=record.get(key) or value!=ready.get(key):
            raise RuntimeError('Experimental artifact changed: '+key)
    if record['source_archive_sha256']!=manifest['source_archive_sha256']:
        raise RuntimeError('Experimental source differs from the qualified startup source')
    return folder,record


def launch(root=build.ROOT):
    root=Path(root)
    folder,record=require_ready(root)
    if datetime.now(timezone.utc)>=datetime(2026,11,1,tzinfo=timezone.utc):
        raise RuntimeError('Automatic long-experiment cutoff reached; keep the remaining submission windows for reviewed work')
    receipt_path=root/'reports/mask-comparison-push-20261031.json'
    if receipt_path.exists():
        raise RuntimeError('Experiment has an existing push receipt; reconcile its exact version, never retry')
    sys.path.insert(0,str(root.parent))
    import _kapi
    quota=_kapi.api_get('/kernels/quota')['gpuQuota']
    seconds=lambda t:float(t.get('seconds',0))+float(t.get('nanos',0))/1e9
    available=seconds(quota['totalTimeAllowed'])-seconds(quota['timeUsed'])-seconds(quota['timeReserved'])
    if available<9*3600:raise RuntimeError('Less than nine free GPU hours; experiment was not started')
    credentials=json.loads((root.parent/'api.json').read_text(encoding='utf-8-sig'))
    os.environ['KAGGLE_API_TOKEN']=credentials['key']
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    receipt={**record,'state':'push_request_started','requested_at_utc':datetime.now(timezone.utc).isoformat(),
             'available_gpu_hours_before_push':available/3600,'competition_submission_requested':False,
             'server_session_timeout_seconds':28800}
    with receipt_path.open('x',encoding='utf-8') as stream:
        json.dump(receipt,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    response=api.kernels_push(str(folder.resolve()),timeout=28800)
    data=response.to_dict()
    receipt.update(state='pushed',version=response.version_number,response=data)
    build.write_stable_json(receipt_path,receipt)
    actual=str(data.get('ref','')).removeprefix('/code/').strip('/')
    if actual!=record['kernel_id']:
        raise RuntimeError('Canonical experimental id differs; response retained, no retry')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',action='store_true',required=True)
    parser.parse_args()
    result=launch()
    print(json.dumps({k:v for k,v in result.items() if k!='response'},indent=2))

"""Launch one sealed research job with a hard budget; no competition requests."""
import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import build
import namespace_probe as probe

CUTOFF = datetime(2026,11,1,15,0,tzinfo=timezone.utc)


def ready(root):
    root=Path(root)
    folder=root/'experiments/data-workspace-comparison'
    sealed=json.loads((folder/'diagnostic-build.json').read_text(encoding='utf-8'))
    evidence=json.loads((root/'reports/data-workspace-readiness-20261101.json').read_text(encoding='utf-8'))
    if evidence.get('status')!='tests_passed' or evidence.get('failed')!=0:
        raise RuntimeError('Research tests are not recorded as passing')
    paths={'notebook_sha256':folder/probe.NOTEBOOK_NAME,
           'kernel_metadata_sha256':folder/'kernel-metadata.json',
           'controller_sha256':root/'namespace_probe.py'}
    for key,path in paths.items():
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=sealed.get(key) or actual!=evidence.get(key):
            raise RuntimeError('Sealed experimental file changed: '+key)
    source=build.source_archive(root/'source')
    if source['archive_sha256']!=sealed.get('source_archive_sha256') or source['files']!=sealed.get('source_files'):
        raise RuntimeError('Experimental inference source changed after sealing')
    if source['archive_sha256']!=evidence.get('source_archive_sha256'):
        raise RuntimeError('Tested source does not match the experiment')
    for relative,digest in evidence.get('tested_files',{}).items():
        path=root/relative
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Tested controller/evidence changed: '+relative)
    required={'launch_namespace_probe.py','namespace_probe.py','analyze_namespace_probe.py',
              'tests/test_namespace_probe.py','tests/test_namespace_launch.py','source/tests/test_retained_data.py',
              'build.py','release/runtime.py'}
    if not required.issubset(evidence.get('tested_files',{})):
        raise RuntimeError('Missing required test/controller bindings')
    test_log=root/evidence['test_log']
    if hashlib.sha256(test_log.read_bytes()).hexdigest()!=evidence.get('test_log_sha256'):
        raise RuntimeError('Recorded test output changed')
    if sealed.get('kernel_id')!=probe.KERNEL_ID or sealed.get('order')!=list(probe.ARM_ORDER):
        raise RuntimeError('Unexpected experimental reference or arm order')
    return folder,sealed


def launch(root=build.ROOT, *, api=None, quota_reader=None, now=None):
    root=Path(root)
    receipt_path=root/'reports/data-comparison-push-20261101.json'
    if receipt_path.exists():
        raise RuntimeError('Research push already claimed; reconcile the exact remote version, never retry')
    if (now or datetime.now(timezone.utc))>=CUTOFF:
        raise RuntimeError('Research launch cutoff reached; do not consume the final validation window')
    folder,sealed=ready(root)
    if quota_reader is None:
        sys.path.insert(0,str(root.parent))
        from _kapi import api_get
        quota_reader=lambda:api_get('/kernels/quota')
    quota=quota_reader()['gpuQuota']
    def seconds(value):
        return float(value.get('seconds',0))+float(value.get('nanos',0))/1e9
    reserved=seconds(quota['timeReserved'])
    available=seconds(quota['totalTimeAllowed'])-seconds(quota['timeUsed'])-reserved
    if not math.isfinite(available) or not math.isfinite(reserved) or reserved!=0 or available<13*3600:
        raise RuntimeError('Need zero reservation and at least 13 raw free GPU hours')
    if api is None:
        credentials=json.loads((root.parent/'api.json').read_text(encoding='utf-8-sig'))
        os.environ['KAGGLE_API_TOKEN']=credentials['key']
        from kaggle.api.kaggle_api_extended import KaggleApi
        api=KaggleApi();api.authenticate()
    # This claim must survive ambiguous network responses, including process death.
    receipt={**sealed,'state':'push_request_started',
             'requested_at_utc':datetime.now(timezone.utc).isoformat(),
             'available_gpu_hours_before_push':available/3600,
             'competition_submission_requested':False}
    receipt_path.parent.mkdir(parents=True,exist_ok=True)
    with receipt_path.open('x',encoding='utf-8') as stream:
        json.dump(receipt,stream,indent=2);stream.flush();os.fsync(stream.fileno())
    response=api.kernels_push(str(folder.resolve()),timeout=41400)
    data=response.to_dict()
    actual=str(data.get('ref','')).removeprefix('/code/').strip('/')
    receipt.update(state='pushed',version=response.version_number,response=data,resolved_kernel_id=actual)
    build.write_stable_json(receipt_path,receipt)
    if actual!=sealed['kernel_id']:
        raise RuntimeError('Returned canonical id differs; accepted response retained, no retry')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',action='store_true',required=True)
    parser.parse_args()
    result=launch()
    print(json.dumps({k:v for k,v in result.items() if k not in ('response','source_files')},indent=2))

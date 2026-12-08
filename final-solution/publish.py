"""Publish a verified private version; submit only with an explicit --submit.

Daily allowance and the downloaded exact version are checked before the one
code-submission request. An ambiguous submission failure is never retried.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import build
from submission_guard import claim_submission, record_submission_result
from qualification import verify_startup_qualification
from validate_release import verify_manifest


COMPETITION = 'arc-prize-2026-arc-agi-3'


def check_allowance(allowed):
    if isinstance(allowed, bool) or not isinstance(allowed, int) or allowed < 1:
        raise RuntimeError('No competition submission is available today UTC; no submission request was sent')


def read_allowance(api):
    from kagglesdk.competitions.types.competition_api_service import ApiGetSubmissionLimitsRequest
    request = ApiGetSubmissionLimitsRequest()
    request.competition_name = COMPETITION
    with api.build_kaggle_client() as client:
        return client.competitions.competition_api_client.get_submission_limits(request).num_allowed_now


def code_digest(notebook):
    sources = []
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            value = cell['source']
            sources.append((''.join(value) if isinstance(value, list) else value).replace('\r\n', '\n'))
    return hashlib.sha256(json.dumps(sources, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def verify_remote(local_notebook, remote_notebook):
    if code_digest(local_notebook) != code_digest(remote_notebook):
        raise RuntimeError('Downloaded remote execution cells differ from the validated local notebook')
    return code_digest(remote_notebook)


def verify_remote_metadata(local, remote):
    for key in ('is_private', 'enable_gpu', 'enable_tpu', 'enable_internet', 'docker_image', 'machine_shape'):
        if local.get(key) != remote.get(key):
            raise RuntimeError(f'Remote {key} differs from the validated release')
    for key in ('competition_sources', 'dataset_sources', 'model_sources'):
        expected = sorted(str(value).casefold() for value in local.get(key, []))
        actual = sorted(str(value).casefold() for value in remote.get(key, []))
        if expected != actual:
            raise RuntimeError(f'Remote {key} differ from the validated release')


def kernel_status_name(response):
    """SDK QUEUED is zero and disappears from to_dict(); read the enum first."""
    status = response.get('status') if isinstance(response, dict) else getattr(response, 'status', None)
    name = getattr(status, 'name', status)
    if not isinstance(name, str) or not name.strip():
        raise RuntimeError('Kernel response has no explicit status; refusing to infer completion')
    return name.strip().upper()


def publish(api, *, root=build.ROOT, dist=None, push=False, submit=False, version=None, wait_seconds=900, claim_database=None, before_submit=None):
    root = Path(root)
    dist = Path(dist or root / 'dist')
    manifest_path = dist / 'release-manifest.json'
    notebook_path = dist / build.NOTEBOOK_NAME
    kernel_path = dist / 'kernel-metadata.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('test_execution', {}).get('status') != 'passed':
        raise RuntimeError('Release has no recorded passing test execution')
    verify_manifest(manifest_path, notebook_path, kernel_path, source_root=root / 'source',
                    builder_path=root / 'build.py', runtime_path=root / 'release/runtime.py', test_root=root)
    kernel = json.loads(kernel_path.read_text(encoding='utf-8'))
    if not kernel.get('is_private') or kernel.get('enable_internet') is not False:
        raise RuntimeError('Expected a private, offline release notebook')
    receipt_path = dist / 'publication-receipt.json'
    previous = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {}
    if (submit or push or version is not None) and previous.get('state') == 'submission_request_started':
        raise RuntimeError('Previous submission request has an unresolved outcome; reconcile the submission list before retrying')
    if (submit or push or version is not None) and previous.get('state') == 'push_request_started':
        raise RuntimeError('Previous push has an unresolved outcome; reconcile its canonical notebook/version before retrying')
    if push and previous.get('state') in {'submitted', 'pushed'}:
        raise RuntimeError('Existing publication receipt must be preserved; verify its exact --version '
                           'or build a new release directory instead of pushing again')
    if submit:
        verify_startup_qualification(dist, manifest)
        check_allowance(read_allowance(api))
    receipt = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'kernel_id': kernel['id'],
               'local_notebook_sha256': hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
               'policy_features': manifest.get('policy_features'), 'state': 'local_verified'}
    if push:
        # One push per release directory, including concurrent callers and a
        # network result whose acceptance is unknown. Keep the claim on error.
        push_claim = dist / 'publication-push-claim.json'
        try:
            with push_claim.open('x', encoding='utf-8') as stream:
                json.dump(receipt, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise RuntimeError('Release directory already has a push claim; reconcile before any new push') from exc
        receipt.update(state='push_request_started', push_requested_at_utc=datetime.now(timezone.utc).isoformat())
        build.write_stable_json(receipt_path, receipt)
        response = api.kernels_push(str(dist.resolve()))
        version = response.version_number
        receipt.update(state='pushed', version=version)
        pushed = response.to_dict()
        receipt['push_response'] = pushed
        # A new notebook's slug can be derived from its title, overriding the
        # requested id. Preserve the accepted push before any remote wait.
        build.write_stable_json(receipt_path, receipt)
        actual_ref = str(pushed.get('ref', '')).removeprefix('/code/').strip('/')
        if actual_ref and actual_ref.casefold() != kernel['id'].casefold():
            raise RuntimeError(f'Kaggle created a different notebook id: {actual_ref}; '
                               'push receipt preserved; no competition request sent')
    if version is None:
        return receipt
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError('An explicit positive integer version is required')
    reference = f"{kernel['id']}/{version}"
    deadline = time.monotonic() + wait_seconds
    while True:
        state = kernel_status_name(api.kernels_status(reference))
        if state == 'COMPLETE':
            break
        if state in {'ERROR', 'FAILED', 'CANCELLED', 'ABORTED'}:
            raise RuntimeError(f'Kaggle commit did not complete successfully: {state}')
        if time.monotonic() >= deadline:
            raise RuntimeError('Commit wait deadline exceeded; no submission request was sent')
        time.sleep(min(15, max(0, deadline-time.monotonic())))
    remote_dir = root / 'reports' / 'release-remote' / hashlib.sha256(kernel['id'].encode()).hexdigest()[:16] / f'v{version}'
    remote_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_pull(reference, path=str(remote_dir), metadata=True, quiet=True)
    files = list(remote_dir.glob('*.ipynb'))
    if len(files) != 1:
        raise RuntimeError('Expected exactly one downloaded version notebook')
    local = json.loads(notebook_path.read_text(encoding='utf-8'))
    remote = json.loads(files[0].read_text(encoding='utf-8'))
    receipt.update(state='remote_verified', version=version,
                   execution_cells_sha256=verify_remote(local, remote),
                   remote_notebook_sha256=hashlib.sha256(files[0].read_bytes()).hexdigest())
    remote_meta = json.loads((remote_dir / 'kernel-metadata.json').read_text(encoding='utf-8'))
    verify_remote_metadata(kernel, remote_meta)
    if (not submit and previous.get('state') == 'submitted'
            and all(previous.get(key) == receipt.get(key) for key in
                    ('kernel_id', 'version', 'local_notebook_sha256'))):
        receipt = {**previous, **receipt, 'state': 'submitted'}
    if not submit:
        if push:
            build.write_stable_json(receipt_path, receipt)
        else:
            # A read-only check must not overwrite a request receipt created
            # while remote verification was in flight. Exclusive creation
            # preserves the initial verification receipt when none exists.
            try:
                with receipt_path.open('x', encoding='utf-8') as stream:
                    json.dump(receipt, stream, ensure_ascii=False, sort_keys=True, indent=2)
                    stream.write('\n')
                    stream.flush()
                    os.fsync(stream.fileno())
            except FileExistsError:
                pass
    if submit:
        check_allowance(read_allowance(api))
        if before_submit is not None:
            before_submit()
        claim_database = Path(claim_database) if claim_database is not None else root / 'reports' / 'submission-claims.sqlite'
        claim = claim_submission(claim_database, kernel_id=kernel['id'], version=version,
                                 notebook_sha256=receipt['local_notebook_sha256'])
        receipt.update(state='submission_request_started', requested_at_utc=datetime.now(timezone.utc).isoformat())
        receipt['submission_claim'] = claim
        build.write_stable_json(receipt_path, receipt)
        if datetime.now(timezone.utc).date().isoformat() != claim['utc_day']:
            raise RuntimeError('UTC day changed after the claim; reconcile before submitting')
        # Exactly one request. On a network error, inspect the submission list
        # before any later retry; the server may already have accepted it.
        result = api.competition_submit_code('submission.parquet',
            message=f"ARC3 verified offline release {receipt['local_notebook_sha256'][:12]} version {version}: bounded observed evidence and checked scoring execution",
            competition=COMPETITION, kernel=kernel['id'], kernel_version=version, quiet=True)
        response = result.to_dict()
        record_submission_result(claim_database, claim['claim_id'], response)
        receipt.update(state='submitted', submission_response=response)
        build.write_stable_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--push', action='store_true')
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--version', type=int)
    parser.add_argument('--dist', type=Path, default=build.ROOT / 'dist')
    parser.add_argument('--credentials', type=Path, default=build.ROOT.parent / 'api.json')
    args = parser.parse_args()
    if args.submit and not args.push and args.version is None:
        parser.error('--submit requires --version, or --push to create one')
    credentials = json.loads(args.credentials.read_text(encoding='utf-8-sig'))
    key = credentials['key'].strip()
    if key.startswith('KGAT_'):
        os.environ['KAGGLE_API_TOKEN'] = key
    else:
        os.environ.pop('KAGGLE_API_TOKEN', None)
        os.environ['KAGGLE_USERNAME'] = credentials['username']
        os.environ['KAGGLE_KEY'] = key
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    print(json.dumps(publish(api, dist=args.dist, push=args.push, submit=args.submit, version=args.version), indent=2))


if __name__ == '__main__':
    main()

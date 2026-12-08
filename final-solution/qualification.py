"""Bind a real-model startup diagnostic to a new release; never infer a score."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import build


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_summary(summary, source_hash):
    if (summary.get('kind') != 'real_model_public_competition_REST_cold_start_not_formal_score'
            or summary.get('state') != 'PASS'
            or summary.get('source_archive_sha256') != source_hash):
        raise RuntimeError('Cold-start diagnostic is not a matching PASS')
    if (type(summary.get('requests_before_health_ready')) is not int
            or summary['requests_before_health_ready'] != 0
            or type(summary.get('model_requests')) is not int
            or summary['model_requests'] <= 0):
        raise RuntimeError('Cold-start readiness/request evidence is invalid')
    games = summary.get('games', [])
    if len(games) != 2 or any(type(g.get('non_reset_actions')) is not int
            or g['non_reset_actions'] <= 0 or g.get('state') not in {'won','cancelled','gave_up'}
            or 'error:' in str(g.get('solver_note') or '') for g in games):
        raise RuntimeError('Cold-start action/game evidence is invalid')


def startup_artifacts_compatible(candidate, probe):
    def cells(nb):
        return {c.get('id'): ''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
    a,b = cells(candidate),cells(probe)
    # Runtime output ownership was repaired independently; it is deliberately
    # outside this startup-only proof. Setup, serving, policy and transport
    # functions must still match the actual real-model execution.
    for i in (4,6,8,10,12,14,16,18):
        key = f'arc3-original-{i}'
        if a.get(key) != b.get(key):
            raise RuntimeError(f'Startup diagnostic has different setup/server cell {i}')
    def functions(source):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(source).body
                if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    fa,fb = functions(a['arc3-runtime']),functions(b['arc3-runtime'])
    for name in ('detect_mode','probe_gateway','wait_for_gateway','execute_cells',
                 'notebook_soft_deadline','server_healthy','run_with_server_watchdog','install_source_archive'):
        if fa.get(name) != fb.get(name):
            raise RuntimeError(f'Startup diagnostic has a different runtime function: {name}')


def verify_startup_qualification(dist, manifest):
    if not manifest.get('requires_startup_qualification'):
        return
    dist = Path(dist)
    path = dist/'startup-qualification.json'
    record = manifest.get('startup_qualification', {})
    if record.get('status') != 'passed' or not path.is_file() or digest(path) != record.get('sha256'):
        raise RuntimeError('Cold-start qualification is pending or changed; no competition request sent')
    qualification = json.loads(path.read_text(encoding='utf-8'))
    for key in ('notebook_sha256','kernel_metadata_sha256','source_archive_sha256'):
        if qualification.get(key) != manifest.get(key):
            raise RuntimeError(f'Cold-start qualification does not bind this release: {key}')
    if qualification.get('scope') != 'startup_only_not_formal_or_private_score':
        raise RuntimeError('Unexpected startup qualification scope')


def qualify(dist, *, root=build.ROOT):
    root,dist = Path(root),Path(dist)
    manifest_path = dist/'release-manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('test_execution',{}).get('status') != 'passed':
        raise RuntimeError('Current tests must pass before startup qualification')
    from validate_release import verify_manifest
    verify_manifest(manifest_path, dist/build.NOTEBOOK_NAME, dist/'kernel-metadata.json',
                    source_root=root/'source', builder_path=root/'build.py',
                    runtime_path=root/'release/runtime.py', test_root=root)
    summary_path = root/'reports/cold-start-output/cold-start-summary.json'
    if not summary_path.is_file():
        raise RuntimeError('Cold-start result is not available; candidate remains unqualified')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    check_summary(summary, manifest['source_archive_sha256'])
    preserved = root/'experiments/cold-start-recovery/arc3-cold-start-recovery.ipynb'
    receipt = json.loads((root/'reports/cold-start-push-20261031.json').read_text(encoding='utf-8'))
    if digest(preserved) != receipt['notebook_sha256'] or receipt.get('resolved_kernel_id') != 'bingdongni/do-not-submit-arc3-cold-start-recovery':
        raise RuntimeError('Preserved real-model diagnostic does not match its accepted push')
    candidate = json.loads((dist/build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    probe = json.loads(preserved.read_text(encoding='utf-8'))
    if probe['metadata']['arc3_release']['source_archive_sha256'] != manifest['source_archive_sha256']:
        raise RuntimeError('Diagnostic source is different from the candidate')
    startup_artifacts_compatible(candidate,probe)
    candidate_meta = json.loads((dist/'kernel-metadata.json').read_text(encoding='utf-8'))
    remote_meta = json.loads((root/'reports/cold-start-remote/kernel-metadata.json').read_text(encoding='utf-8'))
    from publish import code_digest, verify_remote_metadata
    verify_remote_metadata(candidate_meta,remote_meta)
    audit_path = root/'reports/cold-start-version-audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    if (audit.get('version') != 1 or not audit.get('input_runtime_metadata_match')
            or audit.get('execution_cells_sha256') != code_digest(probe)
            or audit.get('local_notebook_sha256') != digest(preserved)):
        raise RuntimeError('Exact diagnostic-version verification is missing')
    report = {
        'scope':'startup_only_not_formal_or_private_score',
        'qualified_at_utc':datetime.now(timezone.utc).isoformat(),
        **{k:manifest[k] for k in ('notebook_sha256','kernel_metadata_sha256','source_archive_sha256')},
        'diagnostic_reference':receipt['resolved_kernel_id']+'/1',
        'diagnostic_notebook_sha256':digest(preserved),
        'summary_sha256':digest(summary_path), 'version_audit_sha256':digest(audit_path),
        'output_contract':'gateway owns final Parquet; no scoring-notebook unlink or finalized-file assertion',
        'limitations':summary['limitations'],
    }
    report_path = build.write_stable_json(dist/'startup-qualification.json', report)
    manifest.update(startup_qualification={'status':'passed','sha256':digest(report_path)})
    build.write_stable_json(manifest_path,manifest)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dist', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(qualify(args.dist),indent=2))

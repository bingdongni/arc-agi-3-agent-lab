"""Independent health-evidence startup; the earlier ERROR/FAIL stays immutable.

Prepare and test locally first. A launch requires complete historical exact-output
equivalence, an idle account and a fresh GPU reserve check. This separate hypothesis
does not adopt the rejected data-workspace feature or change its old screening gate. This file cannot submit a
competition request. The real Kaggle Parquet sidecar is still not emulated.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import build
import gpu_budget
import publish
import startup_probe
import health_probe_v2
from qualification import check_summary
from validate_release import verify_manifest

KERNEL_ID = 'bingdongni/do-not-submit-arc3-speed-health-20261102'
NOTEBOOK_NAME = 'arc3-speed-health-startup.ipynb'
COLD_LAUNCH_CUTOFF = datetime(2026, 11, 2, 7, 30, tzinfo=timezone.utc)
SOURCE_KEYS = ('inference/agent/tool_agent.py', 'inference/agent/python_tool_sandbox.py',
               'inference/utils/segmentation.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


BASELINE_DIR = Path(r'D:\Kaggle\arc3-final-20261030\candidates\recovery-20261031')
REFERENCE = build.ROOT / 'tests/fixtures/segmentation_reference.py'
REFERENCE_HASH = '0d19669e5a36351e41a6b94b7c68f5b258829de78441a03a8749687c262b452c'
BASELINE_SOURCE = '3adbaa4dd9fd762c7e4055fa2d270f450eb2b62804a3ae5bdcd85fc3bdce1e4f'
ARCHIVE_AUDIT = BASELINE_DIR.parents[1] / 'reports/component-evidence-audit-20261031.json'


def verify_scored_baseline(manifest, notebook, kernel):
    baseline = read_json(BASELINE_DIR / 'release-manifest.json')
    if baseline.get('source_archive_sha256') != BASELINE_SOURCE or digest(REFERENCE) != REFERENCE_HASH:
        raise RuntimeError('Frozen scored baseline is not the audited source')
    old_files, new_files = baseline['source_files'], manifest['source_files']
    if (set(old_files) != set(new_files) or
            {k for k in old_files if old_files[k] != new_files[k]} != {SOURCE_KEYS[-1]}):
        raise RuntimeError('Only the exact segmentation algorithm may differ from scored source')
    old_code = code_cells(read_json(BASELINE_DIR / build.NOTEBOOK_NAME))
    new_code = code_cells(notebook)
    if (set(old_code) != set(new_code) or
            {k for k in old_code if old_code[k] != new_code[k]} != {'arc3-source-bundle'}):
        raise RuntimeError('Production runtime, serving, prompts and run path must be preserved')
    publish.verify_remote_metadata(read_json(BASELINE_DIR / 'kernel-metadata.json'), kernel)


def bindings(dist, manifest):
    return {'notebook_sha256': digest(dist / build.NOTEBOOK_NAME),
            'kernel_metadata_sha256': digest(dist / 'kernel-metadata.json'),
            'source_archive_sha256': manifest['source_archive_sha256']}


def read_release(dist, *, root=build.ROOT):
    dist, root = Path(dist), Path(root)
    manifest = read_json(dist / 'release-manifest.json')
    if manifest.get('manifest_kind') != 'release' or manifest.get('test_execution', {}).get('status') != 'passed':
        raise RuntimeError('A release with current passing tests is required')
    if manifest.get('startup_qualification', {}).get('status') != 'pending':
        raise RuntimeError('Preserve existing qualification; this tool only qualifies a new pending release')
    if (dist / 'startup-qualification.json').exists() or (dist / 'publication-receipt.json').exists():
        raise RuntimeError('Existing qualification or publication receipt must be preserved')
    verify_manifest(dist / 'release-manifest.json', dist / build.NOTEBOOK_NAME,
                    dist / 'kernel-metadata.json', source_root=root / 'source',
                    builder_path=root / 'build.py', runtime_path=root / 'release/runtime.py', test_root=root)
    notebook = read_json(dist / build.NOTEBOOK_NAME)
    kernel = read_json(dist / 'kernel-metadata.json')
    features = {'action_evidence': True, 'model_checks': False}
    if (notebook.get('metadata', {}).get('arc3_diagnostic_only')
            or manifest.get('policy_features') != features
            or notebook['metadata']['arc3_release']['policy_features'] != features
            or kernel.get('is_private') is not True or kernel.get('enable_internet') is not False):
        raise RuntimeError('Expected the private offline candidate with unchanged scored policy features')
    verify_scored_baseline(manifest, notebook, kernel)
    return manifest, notebook, kernel


def code_cells(notebook):
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    result = {c['id']: ''.join(c['source']) for c in cells}
    if len(result) != len(cells):
        raise RuntimeError('Duplicate executable cell identifiers')
    return result


def unguard_run(source):
    tree = ast.parse(source)
    try:
        conditional = tree.body[0]
        call = conditional.body[0].value.value
        values = call.args[0]
        if (len(tree.body) != 1 or not isinstance(conditional, ast.If)
                or ast.unparse(conditional.test) != 'RUN_MODE is not RunMode.COMMIT'
                or conditional.orelse or len(conditional.body) != 1
                or not isinstance(call.func, ast.Name) or call.func.id != 'execute_cells'
                or not isinstance(values, ast.List) or len(values.elts) != 1):
            raise ValueError('Not the production guarded execution cell')
        value = ast.literal_eval(values.elts[0])
        if not isinstance(value, str):
            raise ValueError('Expected literal source')
        return value
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError('Cannot identify the exact production execution cell') from exc


INSTRUMENT = r'''import inference.agent.tool_agent as _probe_agent_module
import inference.agent.python_tool_sandbox as _probe_sandbox_module
import inference.utils.segmentation as _probe_segmentation_module
from inference.agent.runtime_state import load_runtime_state as _probe_load_state
from inference.utils.grid_utils import ARC_COLOR_CHARS as _probe_colors
_PROBE_LOADED_SOURCE = {key: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    for key, module in zip(_PROBE_SOURCE_KEYS,
        (_probe_agent_module, _probe_sandbox_module, _probe_segmentation_module))}
if _PROBE_LOADED_SOURCE != {key: _SOURCE_BUNDLE['files'][key] for key in _PROBE_SOURCE_KEYS}:
    raise RuntimeError('Actual imported source differs from candidate archive')
_probe_reference = types.ModuleType('_probe_scored_segmentation')
exec(_PROBE_REFERENCE_SOURCE, _probe_reference.__dict__)
_PROBE_AGENT_INIT = _ProbeAgent.__init__
_PROBE_AGENT_TOOL = _ProbeAgent._run_python_tool
_PROBE_FEATURE_COUNTS = {'agents': 0, 'flag_mismatch': 0, 'prompt_mismatch': 0}
_PROBE_SEGMENTATION = {'checked_frames': 0, 'mismatches': 0, 'old_cpu_seconds': 0.0,
                       'new_cpu_seconds': 0.0, 'errors': 0}
_PROBE_FRAME_HASHES = set()

def _probe_measured_init(self, *args, **kwargs):
    _PROBE_AGENT_INIT(self, *args, **kwargs)
    with _PROBE_LOCK:
        _PROBE_FEATURE_COUNTS['agents'] += 1
        _PROBE_FEATURE_COUNTS['flag_mismatch'] += int(_probe_agent_module._get_env_bool('ARC3_PERSISTENT_DATA', False))
        _PROBE_FEATURE_COUNTS['prompt_mismatch'] += int('Data workspace:' in self._system_prompt)
_ProbeAgent.__init__ = _probe_measured_init

def _probe_measured_tool(self, state_path, arguments):
    frame, history = _probe_load_state(state_path)
    if frame is not None:
        key = hashlib.sha256(repr(frame.grid).encode()).hexdigest()
        with _PROBE_LOCK:
            selected = key not in _PROBE_FRAME_HASHES and len(_PROBE_FRAME_HASHES) < 300
            if selected:
                _PROBE_FRAME_HASHES.add(key)
        if selected:
            try:
                started = time.thread_time()
                old = _probe_reference.segment_layer(frame.grid, _probe_colors)
                old_time = time.thread_time() - started
                started = time.thread_time()
                new = _probe_segmentation_module.segment_layer(frame.grid, _probe_colors)
                new_time = time.thread_time() - started
                equal = old == new
                with _PROBE_LOCK:
                    _PROBE_SEGMENTATION['checked_frames'] += 1
                    _PROBE_SEGMENTATION['mismatches'] += int(not equal)
                    _PROBE_SEGMENTATION['old_cpu_seconds'] += old_time
                    _PROBE_SEGMENTATION['new_cpu_seconds'] += new_time
                if not equal:
                    raise RuntimeError('Live observation segmentation differs from scored source')
            except Exception:
                with _PROBE_LOCK:
                    _PROBE_SEGMENTATION['errors'] += 1
                raise
    return _PROBE_AGENT_TOOL(self, state_path, arguments)
_ProbeAgent._run_python_tool = _probe_measured_tool
'''

RESULT_EXTENSION = '''    _passed = (_passed and _PROBE_FEATURE_COUNTS['agents'] == 2
               and _PROBE_FEATURE_COUNTS['flag_mismatch'] == 0
               and _PROBE_FEATURE_COUNTS['prompt_mismatch'] == 0
               and _PROBE_SEGMENTATION['checked_frames'] >= 2
               and _PROBE_SEGMENTATION['mismatches'] == 0
               and _PROBE_SEGMENTATION['errors'] == 0)
    _result.update(state='PASS' if _passed else 'FAIL',
        candidate_bindings=_PROBE_CANDIDATE_BINDINGS,
        loaded_source_sha256=_PROBE_LOADED_SOURCE,
        feature_counts=_PROBE_FEATURE_COUNTS, segmentation_checks=_PROBE_SEGMENTATION,
        reference_segmentation_sha256=hashlib.sha256(_PROBE_REFERENCE_SOURCE.encode()).hexdigest())
'''


def make_probe(candidate, candidate_kernel, manifest, binding, gateway_source):
    notebook = copy.deepcopy(candidate)
    bootstrap = ('_GATEWAY_SOURCE = ' + repr(gateway_source) + '\n'
        + '_PROBE_CANDIDATE_BINDINGS = ' + repr(binding) + '\n'
        + '_PROBE_SOURCE_KEYS = ' + repr(SOURCE_KEYS) + '\n'
        + '_PROBE_REFERENCE_SOURCE = ' + repr(REFERENCE.read_bytes().decode('utf-8')) + '\n'
        + inspect.getsource(startup_probe.attach_gateway_recorder) + '\n' + startup_probe.BOOTSTRAP)
    notebook['cells'].insert(1, build.code_cell(bootstrap, 'speed-startup-bootstrap'))
    raw = unguard_run(code_cells(candidate)['arc3-original-20'])
    raw = build.replace_once(raw, 'soft_end = notebook_soft_deadline(NOTEBOOK_START_EPOCH, target)',
        'soft_end = datetime.fromtimestamp(_PROBE_START) + timedelta(seconds=2400)', 'cold diagnostic time cap')
    raw = build.replace_once(raw, '    observe_gateway_output(WORKING_DIR)\n',
        "    print('DIAGNOSTIC: real Kaggle Parquet sink is absent; file ownership NOT tested', flush=True)\n",
        'diagnostic output boundary')
    raw = build.replace_once(raw, "    print('Live actions verified; final output belongs to the Kaggle gateway', flush=True)",
        "    print('Public simulator action progress verified', flush=True)", 'diagnostic progress label')
    finalize = build.replace_once(startup_probe.FINALIZE,
        "    (_PROBE_OUT / 'cold-start-summary.json').write_text", RESULT_EXTENSION + health_probe_v2.RESULT_EXTENSION
        + "    (_PROBE_OUT / 'cold-start-summary.json').write_text", 'bound startup evidence')
    wrapped = (health_probe_v2.INSTRUMENT + '\n' + INSTRUMENT + '\ntry:\n'
               + '\n'.join('    ' + line for line in raw.splitlines()) + finalize)
    for index, cell in enumerate(notebook['cells']):
        if cell.get('id') == 'arc3-original-20':
            notebook['cells'][index] = build.code_cell(wrapped, 'speed-startup-run')
    notebook['metadata']['arc3_diagnostic_only'] = True
    notebook['metadata']['final_startup_candidate_bindings'] = binding
    kernel = {**candidate_kernel, 'id': KERNEL_ID, 'title': KERNEL_ID.rsplit('/', 1)[-1],
              'code_file': NOTEBOOK_NAME}
    for value in code_cells(notebook).values():
        compile(value, '<final-startup>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    return notebook, kernel


def prepare(dist, output, *, root=build.ROOT):
    dist, output, root = Path(dist), Path(output), Path(root)
    manifest, candidate, kernel = read_release(dist, root=root)
    binding = bindings(dist, manifest)
    gateway = (root / 'frozen/competition_arcade.py').read_text(encoding='utf-8')
    notebook, metadata = make_probe(candidate, kernel, manifest, binding, gateway)
    # A different release or a second execution must not reuse an old packet.
    output.mkdir(parents=True, exist_ok=False)
    build.write_stable_json(output / NOTEBOOK_NAME, notebook)
    build.write_stable_json(output / 'kernel-metadata.json', metadata)
    sealed = {'kind': 'candidate_bound_speed_health_startup_not_formal_score_v2', 'kernel_id': KERNEL_ID,
        'candidate_bindings': binding, 'candidate_dir': str(dist.resolve()),
        'notebook_sha256': digest(output / NOTEBOOK_NAME),
        'kernel_metadata_sha256': digest(output / 'kernel-metadata.json'),
        'execution_cells_sha256': publish.code_digest(notebook),
        'source_archive_sha256': manifest['source_archive_sha256'],
        'expected_loaded_source_sha256': {k: manifest['source_files'][k] for k in SOURCE_KEYS},
        'controller_sha256': digest(__file__), 'health_probe_sha256': digest(health_probe_v2.__file__),
        'parent_controller_sha256': digest(build.ROOT / 'speed_startup.py'),
        'new_test_sha256': digest(build.ROOT / 'new_checks/test_speed_health_startup.py'),
        'startup_helper_sha256': digest(startup_probe.__file__),
        'resource_guard_sha256': digest(gpu_budget.__file__),
        'gateway_helper_sha256': digest(root / 'frozen/competition_arcade.py'),
        'reference_segmentation_sha256': digest(REFERENCE),
        'hard_deadline_seconds': 3600, 'policy_deadline_seconds': 2400,
        'server_timeout_seconds': gpu_budget.COLD_SESSION_SECONDS, 'parquet_sink_tested': False}
    build.write_stable_json(output / 'diagnostic-build.json', sealed)
    return sealed


def verify_packet(folder, dist, *, root=build.ROOT):
    folder, dist, root = Path(folder), Path(dist), Path(root)
    sealed = read_json(folder / 'diagnostic-build.json')
    manifest, candidate, kernel = read_release(dist, root=root)
    if sealed.get('kind') != 'candidate_bound_speed_health_startup_not_formal_score_v2' or sealed.get('kernel_id') != KERNEL_ID:
        raise RuntimeError('Wrong diagnostic packet')
    if bindings(dist, manifest) != sealed.get('candidate_bindings'):
        raise RuntimeError('Candidate changed after diagnostic preparation')
    for key, path in {'notebook_sha256': folder / NOTEBOOK_NAME,
                      'kernel_metadata_sha256': folder / 'kernel-metadata.json',
                      'controller_sha256': Path(__file__), 'health_probe_sha256': Path(health_probe_v2.__file__),
                       'parent_controller_sha256': root / 'speed_startup.py',
                       'new_test_sha256': root / 'new_checks/test_speed_health_startup.py',
                       'startup_helper_sha256': Path(startup_probe.__file__),
                      'resource_guard_sha256': Path(gpu_budget.__file__),
                      'gateway_helper_sha256': root / 'frozen/competition_arcade.py',
                      'reference_segmentation_sha256': REFERENCE}.items():
        if sealed.get(key) != digest(path):
            raise RuntimeError('Sealed diagnostic changed: ' + key)
    gateway = (root / 'frozen/competition_arcade.py').read_text(encoding='utf-8')
    expected, expected_metadata = make_probe(candidate, kernel, manifest, bindings(dist, manifest), gateway)
    notebook = read_json(folder / NOTEBOOK_NAME)
    if (code_cells(expected) != code_cells(notebook)
            or expected_metadata != read_json(folder / 'kernel-metadata.json')
            or publish.code_digest(notebook) != sealed.get('execution_cells_sha256')):
        raise RuntimeError('Diagnostic does not preserve exact candidate execution/setup/source')
    loaded = {key: manifest['source_files'][key] for key in SOURCE_KEYS}
    if loaded != sealed.get('expected_loaded_source_sha256') or manifest['source_archive_sha256'] != sealed.get('source_archive_sha256'):
        raise RuntimeError('Diagnostic source bindings disagree')
    return sealed, manifest, notebook


def check_completed_equivalence(report_path, manifest):
    report = read_json(report_path)
    sessions = report.get('sessions', [])
    if (report.get('kind') != 'exact_output_equivalence_and_local_CPU_timing_not_policy_score'
            or report.get('state') != 'PASS' or report.get('per_session_limit') is not None
            or report.get('mismatches') != 0 or type(report.get('mismatches')) is not int
            or report.get('total_frames') != 51171 or report.get('available_frames') != 51171
            or len(sessions) != 100 or len({s.get('file') for s in sessions}) != 100
            or report.get('reference_sha256') != REFERENCE_HASH
            or report.get('candidate_sha256') != manifest['source_files'][SOURCE_KEYS[-1]]
            or report.get('auditor_sha256') != digest(build.ROOT / 'audit_segmentation.py')
            or not report.get('aggregate_cpu_speedup', 0) >= 2
            or any(s.get('checked_frames') != s.get('available_frames') or s.get('mismatches') != 0
                   for s in sessions)):
        raise RuntimeError('Complete hash-bound historical equivalence and CPU gain are required')
    expected = {s['file']: s['sha256'] for s in read_json(ARCHIVE_AUDIT)['sessions']}
    if (report.get('archive_audit_sha256') != digest(ARCHIVE_AUDIT)
            or {s['file']: s['sha256'] for s in sessions} != expected
            or sum(s['checked_frames'] for s in sessions) != 51171):
        raise RuntimeError('Exact historical archive provenance/counts do not match')
    for session in sessions:
        frames = session.get('frames', [])
        if (type(session.get('checked_frames')) is not int
                or len(frames) != session['checked_frames']
                or len({f.get('frame_sha256') for f in frames}) != len(frames)
                or type(session.get('mismatches')) is not int):
            raise RuntimeError('Missing, repeated or invalid frame evidence')
    old, new = report.get('old_cpu_seconds'), report.get('new_cpu_seconds')
    if (type(old) not in (float, int) or type(new) not in (float, int)
            or not math.isfinite(old) or not math.isfinite(new) or new <= 0
            or old / new < 2
            or not math.isclose(report['aggregate_cpu_speedup'], old / new, rel_tol=1e-10)):
        raise RuntimeError('CPU timing evidence is invalid or shows insufficient benefit')
    return report


def fetch_small_summary(api, reference, filename):
    """Read one small text output from the exact version, never bulk-download."""
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests
    owner, slug, version = api.parse_kernel_string(reference)
    if not version:
        raise RuntimeError('An exact output version is required')
    found, token, seen = [], None, set()
    with api.build_kaggle_client() as client:
        for _ in range(100):
            request = ApiListKernelSessionOutputRequest()
            request.user_name = owner
            request.kernel_slug = slug
            request.version_label = api._kernel_version_label(version)
            api._set_paging(request, 100, token)
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            found.extend(item for item in response.files or [] if item.file_name == filename)
            token = response.next_page_token
            if not token:
                break
            if token in seen:
                raise RuntimeError('Repeated output page token')
            seen.add(token)
        else:
            raise RuntimeError('Output listing exceeded the bounded page limit')
    if len(found) != 1:
        raise RuntimeError('Expected exactly one small summary in the exact remote version')
    payload = bytearray()
    with requests.get(found[0].url, stream=True, timeout=60) as response:
        response.raise_for_status()
        for chunk in response.iter_content(65536):
            if len(payload) + len(chunk) > 2 * 1024 * 1024:
                raise RuntimeError('Summary exceeds the 2 MiB text-output limit')
            payload.extend(chunk)
    json.loads(payload)  # Reject an error page or malformed/truncated download.
    return bytes(payload)


def launch(api, folder, dist, summary_path, *, root=build.ROOT, quota_reader=None):
    folder = Path(folder)
    receipt_path = folder / 'push-receipt.json'
    if receipt_path.exists():
        raise RuntimeError('Existing push claim must be reconciled; never retry')
    if datetime.now(timezone.utc) >= COLD_LAUNCH_CUTOFF:
        raise RuntimeError('Too late for final startup validation and user review; no GPU launched')
    sealed, manifest, _ = verify_packet(folder, dist, root=root)
    check_completed_equivalence(summary_path, manifest)
    budget = gpu_budget.check_live(api, purpose='startup', quota_reader=quota_reader)
    receipt = {'state': 'push_request_started', 'requested_at_utc': datetime.now(timezone.utc).isoformat(),
               'kernel_id': KERNEL_ID, 'diagnostic_build_sha256': digest(folder / 'diagnostic-build.json'),
               'notebook_sha256': sealed['notebook_sha256'], 'resource_gate': budget,
               'equivalence_report_sha256': digest(summary_path), 'competition_submission_requested': False}
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2); stream.flush(); os.fsync(stream.fileno())
    response = api.kernels_push(str(folder.resolve()), timeout=gpu_budget.COLD_SESSION_SECONDS)
    data = response.to_dict()
    actual = str(data.get('ref', '')).removeprefix('/code/').strip('/')
    receipt.update(state='pushed', version=response.version_number, resolved_kernel_id=actual, response=data)
    build.write_stable_json(receipt_path, receipt)
    if actual != KERNEL_ID or type(response.version_number) is not int or response.version_number < 1:
        raise RuntimeError('Unexpected accepted canonical id/version; receipt retained, do not retry')
    return receipt


def validate_summary(summary, sealed):
    check_summary(summary, sealed['source_archive_sha256'])
    health_probe_v2.validate_health_gate(summary)
    if (summary.get('candidate_bindings') != sealed['candidate_bindings']
            or summary.get('loaded_source_sha256') != sealed['expected_loaded_source_sha256']
            or summary.get('feature_counts') != {'agents': 2, 'flag_mismatch': 0, 'prompt_mismatch': 0}
            or any(type(v) is not int for v in summary.get('feature_counts', {}).values())):
        raise RuntimeError('Actual source/feature/candidate startup evidence is not matched')
    checks = summary.get('segmentation_checks', {})
    if (type(checks.get('checked_frames')) is not int or checks['checked_frames'] < 2
            or type(checks.get('mismatches')) is not int or checks['mismatches'] != 0
            or type(checks.get('errors')) is not int or checks['errors'] != 0
            or summary.get('reference_segmentation_sha256') != REFERENCE_HASH):
        raise RuntimeError('Live segmentation equivalence evidence is missing or failed')
    ids = [g.get('game_id') for g in summary['games']]
    if not all(isinstance(value, str) and value for value in ids) or len(set(ids)) != 2:
        raise RuntimeError('Expected two distinct startup game sessions')
    elapsed, first = summary.get('elapsed_seconds'), summary.get('first_model_request_seconds')
    if (type(elapsed) not in (int, float) or type(first) not in (int, float)
            or not 0 < first < elapsed <= sealed['hard_deadline_seconds']):
        raise RuntimeError('Missing/invalid bounded startup timing')


def qualify(api, folder, dist, summary_path, *, root=build.ROOT):
    folder, dist, summary_path = Path(folder), Path(dist), Path(summary_path)
    sealed, manifest, probe = verify_packet(folder, dist, root=root)
    receipt = read_json(folder / 'push-receipt.json')
    version = receipt.get('version')
    if (receipt.get('state') != 'pushed' or receipt.get('resolved_kernel_id') != KERNEL_ID
            or type(version) is not int or version < 1
            or receipt.get('notebook_sha256') != sealed['notebook_sha256']
            or receipt.get('diagnostic_build_sha256') != digest(folder / 'diagnostic-build.json')):
        raise RuntimeError('Missing accepted exact diagnostic push receipt')
    reference = f'{KERNEL_ID}/{version}'
    if publish.kernel_status_name(api.kernels_status(reference)) != 'COMPLETE':
        raise RuntimeError('Real diagnostic has not completed')
    remote = folder / f'remote-v{version}'
    remote.mkdir(exist_ok=True)
    api.kernels_pull(reference, path=str(remote), metadata=True, quiet=True)
    notebooks = list(remote.glob('*.ipynb'))
    if len(notebooks) != 1:
        raise RuntimeError('Expected one exact downloaded Notebook')
    code_hash = publish.verify_remote(probe, read_json(notebooks[0]))
    publish.verify_remote_metadata(read_json(folder / 'kernel-metadata.json'), read_json(remote / 'kernel-metadata.json'))
    summary = read_json(summary_path)
    remote_summary = fetch_small_summary(api, reference, 'cold-start-summary.json')
    if hashlib.sha256(remote_summary).hexdigest() != digest(summary_path):
        raise RuntimeError('Cold-start summary is not the exact accepted remote output')
    validate_summary(summary, sealed)
    report = {'scope': 'startup_only_not_formal_or_private_score',
              'qualified_at_utc': datetime.now(timezone.utc).isoformat(),
              **sealed['candidate_bindings'], 'diagnostic_reference': reference,
              'diagnostic_notebook_sha256': sealed['notebook_sha256'],
              'diagnostic_execution_cells_sha256': code_hash,
              'remote_notebook_sha256': digest(notebooks[0]),
              'summary_sha256': digest(summary_path), 'push_receipt_sha256': digest(folder / 'push-receipt.json'),
              'loaded_source_sha256': summary['loaded_source_sha256'], 'feature_counts': summary['feature_counts'],
              'segmentation_checks': summary['segmentation_checks'],
              'health_gate': health_probe_v2.validate_health_gate(summary),
              'health_probe_sha256': sealed['health_probe_sha256'],
              'controller_sha256': sealed['controller_sha256'],
              'new_test_sha256': sealed['new_test_sha256'],
              'reference_segmentation_sha256': summary['reference_segmentation_sha256'],
              'limitations': summary['limitations'], 'parquet_sink_tested': False}
    # Recheck before committing proof; no old qualification can be overwritten.
    current_manifest, _, _ = read_release(dist, root=root)
    if current_manifest != manifest:
        raise RuntimeError('Release manifest changed during verification; no qualification written')
    path = dist / 'startup-qualification.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2); stream.flush(); os.fsync(stream.fileno())
    manifest['startup_qualification'] = {'status': 'passed', 'sha256': digest(path)}
    build.write_stable_json(dist / 'release-manifest.json', manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'launch', 'qualify'])
    parser.add_argument('--dist', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    if args.mode != 'prepare' and args.summary is None:
        parser.error('--summary is required (full CPU equivalence report for launch; real cold-start summary for qualify)')
    if args.mode == 'prepare':
        result = prepare(args.dist, args.probe)
    else:
        api = gpu_budget.authenticated_api()
        fn = launch if args.mode == 'launch' else qualify
        result = fn(api, args.probe, args.dist, args.summary)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

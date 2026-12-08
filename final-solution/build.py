"""Build the offline Kaggle candidate from frozen inputs and current source."""
from __future__ import annotations

import argparse
import ast
import base64
import bz2
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_KERNEL_ID = 'bingdongni/arc3-final-20261030'
NOTEBOOK_NAME = 'arc3-final-20261030.ipynb'
VALIDATION_EVIDENCE = [
    'tests/test_build.py',
    'tests/test_runtime.py',
    'tests/test_replay.py',
    'tests/test_validate_release.py',
    'tests/test_build_deadline.py',
    'tests/test_generated_notebook.py',
    'tests/test_episode_notebook.py',
    'tests/test_scoring_path.py',
    'tests/test_diagnostic.py',
    'tests/test_publish.py',
    'tests/test_reviewed_publish.py',
    'tests/test_submission_guard.py',
    'tests/test_gpu_budget.py',
    'tests/test_segmentation_equivalence.py',
    'tests/test_speed_startup.py',
    'tests/fixtures/segmentation_reference.py',
    'tests/test_model_startup.py',
    'tests/test_startup_probe.py',
    'tests/test_qualification.py',
    'source/tests/test_model_verification.py',
    'source/tests/test_action_evidence.py',
    'source/tests/test_evidence_integration.py',
    'source/tests/test_evidence_memory.py',
    'python -X utf8 -m pytest -c pytest.ini tests source/tests -q',
]
VALIDATION_TEST_FILES = [item for item in VALIDATION_EVIDENCE if item.startswith(('tests/', 'source/tests/'))] + ['pytest.ini']
VALIDATION_COMMAND = 'python -X utf8 -m pytest -c pytest.ini tests source/tests -q'
TEST_EXECUTION_NOT_RUN = {
    'status': 'not_run',
    'command': VALIDATION_COMMAND,
    'result': None,
}


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def validation_test_evidence(root):
    root = Path(root)
    evidence = {}
    for relative in VALIDATION_TEST_FILES:
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f'Validation evidence file is missing: {relative}')
        evidence[relative] = sha256(path.read_bytes())
    return evidence


def write_stable_json(path, value):
    """Write a stable UTF-8 JSON artifact with an atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')
    fd, temporary = tempfile.mkstemp(prefix=f'.{target.name}.', dir=str(target.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def source_archive(source_root):
    """Explicit source roots/extensions exclude caches, databases and credentials."""
    root = Path(source_root)
    allowed = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.is_symlink():
            continue
        parts = path.relative_to(root).parts
        if any(part.startswith('.') or part == '__pycache__' for part in parts):
            continue
        source_file = (parts[0] in {'inference', 'viewer'} and path.suffix in {'.py', '.json'})
        config_file = parts[0] == 'configs' and path.suffix == '.json'
        root_file = len(parts) == 1 and path.name in {'LICENSE', 'NOTICE', 'README.md', 'CONFIGURATION.md', 'pyproject.toml', 'Makefile', 'uv.lock'}
        if source_file or config_file or root_file:
            allowed.append(path)
    if not allowed:
        raise RuntimeError('Source archive cannot be empty')
    raw = io.BytesIO()
    hashes = {}
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.USTAR_FORMAT) as archive:
        for path in allowed:
            name = path.relative_to(root).as_posix()
            payload = path.read_bytes()
            hashes[name] = sha256(payload)
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o644
            info.mtime = 0
            archive.addfile(info, io.BytesIO(payload))
    compressed = bz2.compress(raw.getvalue(), compresslevel=9)
    return {'archive_b85': base64.b85encode(compressed).decode('ascii'), 'archive_sha256': sha256(compressed), 'files': hashes}


def replace_once(source, old, new, description):
    if source.count(old) != 1:
        raise RuntimeError(f'Frozen {description} marker changed')
    return source.replace(old, new, 1)


def transform_setup(source, *, action_evidence=False):
    start = source.index('# Apply harness patch\n')
    end = source.index('# True only inside', start)
    install = '''# Install the verified, complete build-time source without patching it.
import shutil
BUNDLE_DIR = Path('/kaggle/arc3-final-source-share')
if BUNDLE_DIR.exists():
    raise RuntimeError(f'Expected a fresh candidate source directory: {BUNDLE_DIR}')
def _ignore_original_inference(directory, names):
    return ['ARC3-Inference'] if Path(directory) == Path(ORIG_BUNDLE_DIR) / 'src' else []
shutil.copytree(ORIG_BUNDLE_DIR, BUNDLE_DIR, ignore=_ignore_original_inference)
install_source_archive(_SOURCE_BUNDLE, BUNDLE_DIR / 'src' / 'ARC3-Inference')
print('Verified current candidate source installed', flush=True)

'''
    source = source[:start] + install + source[end:]
    source = replace_once(source, 'SERVER_STARTUP_TIMEOUT = 12 * 60', 'SERVER_STARTUP_TIMEOUT = 2 * 60 * 60  # concurrent watchdog, never a pre-action gate', 'startup timeout')
    source = replace_once(source, 'TRUE_SUBMISSION = os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true"}', 'TRUE_SUBMISSION = RUN_MODE is RunMode.SCORING', 'submission mode')
    source = replace_once(source, 'WORKING_DIR = Path("/kaggle/working")', 'WORKING_DIR = Path(os.environ.get("ARC3_WORKING_DIR", "/kaggle/working"))', 'working directory')
    source = replace_once(source, 'NOTEBOOK_START_EPOCH = time.time()',
                          'NOTEBOOK_START_EPOCH = ARC3_NOTEBOOK_START_EPOCH', 'first-cell budget origin')
    source = replace_once(source, "    'EXPOSE_UNDO': 'on',\n}", "    'EXPOSE_UNDO': 'on',\n    'ARC3_EVIDENCE_MEMORY': '1',\n    'ARC3_EVIDENCE_MAX_DB_BYTES': str(64 * 1024 * 1024),\n    'ARC3_EVIDENCE_MIN_FREE_BYTES': str(1024 * 1024 * 1024),\n    'ARC3_EPISODE_NOTEBOOK': '1',\n}", 'feature flags')
    source = replace_once(source, "    'ARC3_EPISODE_NOTEBOOK': '1',\n}",
                          "    'ARC3_EPISODE_NOTEBOOK': '1',\n    'ARC3_MODEL_CHECKS': '0',\n    'ARC3_ACTION_EVIDENCE': '" + ('1' if action_evidence else '0') + "',\n}",
                          'explicit policy feature flags')
    source = replace_once(source, "    'LOCAL_ANALYZER_MODEL_ID': SERVED_MODEL_NAME,",
                          "    'LOCAL_ANALYZER_MODEL_ID': SERVED_MODEL_NAME,\n"
                          "    'ARC3_ANALYZER_HEALTH_URL': f'http://{SERVED_MODEL_HOST}:{SERVED_MODEL_PORT}/health',\n"
                          "    'ARC3_MODEL_STARTUP_TIMEOUT_SECONDS': '7200',\n"
                          "    'ARC3_STARTUP_RESET_SECONDS': '420',",
                          'model startup barrier')
    source += '''
_gpu_probe = subprocess.run(
    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
    capture_output=True, text=True, check=True, timeout=30,
)
print(f'GPU={_gpu_probe.stdout.strip()}', flush=True)
_gpu_name, _gpu_memory = [part.strip() for part in _gpu_probe.stdout.strip().split(',', 1)]
_gpu_memory_mib = int(''.join(ch for ch in _gpu_memory if ch.isdigit()))
if 'rtx' not in _gpu_name.lower() or '6000' not in _gpu_name or _gpu_memory_mib < 90000:
    raise RuntimeError(f'Wrong GPU: {_gpu_name} {_gpu_memory_mib} MiB')
'''
    return source


def transform_server(source):
    # Preserve all launch arguments, environment and model settings verbatim.
    marker = 'url, t0 = f"http://127.0.0.1:{SERVED_MODEL_PORT}/health", time.time()\n'
    if source.count(marker) != 1:
        raise RuntimeError('Frozen server health-wait marker changed')
    source = source[:source.index(marker)]
    return source + '''# Benchmark must start while the model loads, so its first normal game can RESET.
if proc.poll() is not None:
    show_log_tail()
    raise RuntimeError(f'Inference server process exited with status {proc.returncode}')
print('Releasing Benchmark during model loading; normal Benchmark warmup preserves gateway liveness', flush=True)
'''


def transform_run(source):
    start = source.index('# The gateway can take a while')
    end = source.index('# Print the run preamble', start)
    source = source[:start] + source[end:]
    start = source.index('if TRUE_SUBMISSION:\n', source.index('os.environ.setdefault("RECORDINGS_DIR"'))
    end = source.index('# Outside a real submission', start)
    source = source[:start] + '''if TRUE_SUBMISSION:
    # This is the gateway's public dummy key, never an account credential.
    os.environ.setdefault('ARC_API_KEY', 'test-key-123')
    os.environ.setdefault('ARC_BASE_URL', _GATEWAY_URL)
    await wait_for_gateway(os.environ['ARC_BASE_URL'])
    _run_configuration = prepare_scoring(bm, _competition_games(), WORKING_DIR)
    print(f'Live competition configuration: {_run_configuration}', flush=True)
else:
    competition_env_files = str(Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels').parent / 'environment_files')
    bm.games = _offline_games(competition_env_files)

''' + source[end:]
    # Replace the frozen offline-only deadline block with one global deadline
    # below, anchored at notebook start for both scoring and diagnostics.
    deadline_start = source.index('soft_end = None')
    deadline_end = source.index('# Play the benchmark; teardown', deadline_start)
    source = source[:deadline_start] + source[deadline_end:]
    start = source.index('# Play the benchmark; teardown')
    return source[:start] + '''# Reserve teardown time from the notebook-start anchored global budget.
soft_end = notebook_soft_deadline(NOTEBOOK_START_EPOCH, target)

# This await owns both benchmark and watchdog failures.
await run_with_server_watchdog(
    bm.run(soft_end_time=soft_end, runtime_environment=target, minimal_diagnostics=TRUE_SUBMISSION),
    proc,
    lambda: server_healthy(f'http://127.0.0.1:{SERVED_MODEL_PORT}/health'),
    startup_timeout_s=SERVER_STARTUP_TIMEOUT,
)
if TRUE_SUBMISSION:
    validate_benchmark_progress(bm)
    observe_gateway_output(WORKING_DIR)
    print('Live actions verified; final output belongs to the Kaggle gateway', flush=True)
'''


def transformed_sources(notebook, *, action_evidence=False):
    transforms = {4: lambda source: transform_setup(source, action_evidence=action_evidence), 12: transform_server, 20: transform_run}
    sources = []
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code' or index == 2:
            continue
        source = ''.join(cell['source'])
        if index in transforms:
            source = transforms[index](source)
        compile(source, f'<source-cell-{index}>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        sources.append((index, source))
    return sources


def code_cell(source, identity):
    compile(source, f'<{identity}>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    return {'cell_type': 'code', 'execution_count': None, 'id': identity, 'metadata': {}, 'outputs': [], 'source': source.splitlines(keepends=True)}


def guarded_cell(source, identity):
    # Adjacent Python literals keep every executable source line inspectable.
    literal = '\n'.join('            ' + repr(line) for line in source.splitlines(keepends=True))
    return code_cell('if RUN_MODE is not RunMode.COMMIT:\n    await execute_cells([\n        (\n' + literal + '\n        )\n    ], globals())\n', identity)


MODE_SOURCE = '''import os
WORKING_DIR = Path(os.environ.get('ARC3_WORKING_DIR', '/kaggle/working'))
WORKING_DIR.mkdir(parents=True, exist_ok=True)
_ARC3_STARTUP_CLOCK = runtime_clock_snapshot()
(WORKING_DIR / 'startup-clock.json').write_text(json.dumps(_ARC3_STARTUP_CLOCK, indent=2), encoding='utf-8')
print(f'ARC3 startup clock: {_ARC3_STARTUP_CLOCK}', flush=True)
_GATEWAY_URL = os.environ.get('ARC_BASE_URL', 'http://gateway:8001/')
_gateway_state = await asyncio.to_thread(probe_gateway, _GATEWAY_URL)
if 'ARC_BASE_URL' in os.environ and _gateway_state is GatewayState.ABSENT:
    # An explicitly configured gateway is present configuration even if DNS fails.
    _gateway_state = GatewayState.UNREADY
_explicit_score = detect_mode(os.environ, GatewayState.ABSENT) is RunMode.SCORING
if _explicit_score or _gateway_state is not GatewayState.ABSENT:
    if _gateway_state is not GatewayState.READY:
        _gateway_state = await wait_for_gateway(_GATEWAY_URL, timeout_s=float(os.environ.get('ARC3_GATEWAY_TIMEOUT_SECONDS', '600')))
RUN_MODE = detect_mode(os.environ, _gateway_state)
TRUE_SUBMISSION = RUN_MODE is RunMode.SCORING
print(f'ARC3 run mode: {RUN_MODE.value} (gateway={_gateway_state.value})', flush=True)
if RUN_MODE is RunMode.COMMIT:
    write_commit_placeholder(WORKING_DIR)
    print('Commit placeholder created; real scoring output is owned by the gateway', flush=True)
'''


def build_candidate(root=ROOT, output_dir=None, kernel_id=DEFAULT_KERNEL_ID, *, action_evidence=False):
    if not isinstance(action_evidence, bool):
        raise TypeError('action_evidence must be a boolean')
    root = Path(root)
    output = Path(output_dir) if output_dir is not None else root / 'dist'
    base_bytes = (root / 'frozen' / 'base.ipynb').read_bytes()
    kernel_bytes = (root / 'frozen' / 'base-kernel.json').read_bytes()
    runtime_bytes = (root / 'release' / 'runtime.py').read_bytes()
    notebook = json.loads(base_bytes)
    bundle = source_archive(root / 'source')
    test_evidence = validation_test_evidence(root)
    sources = transformed_sources(notebook, action_evidence=action_evidence)
    policy_features = {'action_evidence': action_evidence, 'model_checks': False}
    cells = [
        {'cell_type': 'markdown', 'id': 'arc3-release-about', 'metadata': {}, 'source': ['# ARC3 final candidate\n', 'Verified current source, native async execution, and live one-pass scoring.\n', 'The model, serving arguments, and attached inputs remain pinned to the frozen baseline.\n', 'Based on dfranzen’s ARC-AGI-3 Milestone 2 solution and Tufa Labs’ Duck harness. The embedded source includes LICENSE and NOTICE when present.\n']},
        code_cell(runtime_bytes.decode('utf-8'), 'arc3-runtime'),
        code_cell('_SOURCE_BUNDLE = ' + repr(bundle) + '\n', 'arc3-source-bundle'),
        code_cell(MODE_SOURCE, 'arc3-mode-selection'),
    ]
    for index, source in sources:
        cells.append(guarded_cell(source, f'arc3-original-{index}'))
    notebook['cells'] = cells
    metadata = notebook.setdefault('metadata', {})
    metadata.setdefault('kaggle', {}).update({'accelerator': 'NvidiaRtxPro6000', 'isGpuEnabled': True, 'isInternetEnabled': False})
    metadata['arc3_release'] = {
        'upstream': 'dfranzen/arc-agi-3-milestone-2-solution; Tufa Labs Duck harness',
        'source_archive_sha256': bundle['archive_sha256'],
        'source_files': bundle['files'],
        'runtime_sha256': sha256(runtime_bytes),
        'builder_sha256': sha256(Path(__file__).read_bytes()),
        'execution_cell_sha256': {str(index): sha256(source.encode('utf-8')) for index, source in sources},
        'test_evidence': test_evidence,
        'test_command': VALIDATION_COMMAND,
        'test_execution': dict(TEST_EXECUTION_NOT_RUN),
        'policy_features': policy_features,
    }
    kernel = json.loads(kernel_bytes)
    kernel.pop('id_no', None)
    # Kaggle derives a newly created notebook's id from its title. An unrelated
    # fixed title can silently redirect a requested recovery/probe id.
    kernel.update({'id': kernel_id, 'title': kernel_id.rsplit('/', 1)[-1],
                   'code_file': NOTEBOOK_NAME, 'is_private': True})
    notebook_payload = (json.dumps(notebook, ensure_ascii=False, sort_keys=True, indent=1) + '\n').encode('utf-8')
    kernel_payload = (json.dumps(kernel, ensure_ascii=False, sort_keys=True, indent=1) + '\n').encode('utf-8')
    report = {
        'kernel_id': kernel_id,
        'policy_features': policy_features,
        'notebook': NOTEBOOK_NAME,
        'notebook_sha256': sha256(notebook_payload),
        'kernel_metadata_sha256': sha256(kernel_payload),
        'frozen_notebook_sha256': sha256(base_bytes),
        'frozen_kernel_sha256': sha256(kernel_bytes),
        'builder_sha256': metadata['arc3_release']['builder_sha256'],
        'runtime_sha256': sha256(runtime_bytes),
        'source_archive_sha256': bundle['archive_sha256'],
        'source_files': bundle['files'],
        'execution_cell_sha256': metadata['arc3_release']['execution_cell_sha256'],
        'cells': len(cells),
        'notebook_bytes': len(notebook_payload),
        'inputs': {key: kernel.get(key) for key in ('dataset_sources', 'model_sources', 'competition_sources', 'docker_image', 'machine_shape')},
        'liveness': 'No blocking model health gate; Benchmark warmup RESET with ARC3_WARMUP_ACTION_GAMES=1; awaited readiness/process watchdog',
        'tests': list(VALIDATION_EVIDENCE),
        'test_evidence': test_evidence,
        'test_command': VALIDATION_COMMAND,
        'test_execution': dict(TEST_EXECUTION_NOT_RUN),
        'submission_binding': {'status': 'not_scored', 'sha256': None, 'bytes': None},
    }
    output.mkdir(parents=True, exist_ok=True)
    # Build-time output may contain a stale or commit-mode artifact. It is not
    # a validated scoring result, so release binding remains null until an
    # explicit post-scoring validation report is supplied.
    report['submission_sha256'] = None
    report['submission_bytes'] = None
    (output / NOTEBOOK_NAME).write_bytes(notebook_payload)
    (output / 'kernel-metadata.json').write_bytes(kernel_payload)
    write_stable_json(output / 'build-report.json', report)
    write_stable_json(output / 'release-manifest.json', {
        'manifest_kind': 'release',
        'policy_features': policy_features,
        'schema_version': 1,
        'requires_startup_qualification': True,
        'startup_qualification': {'status': 'pending'},
        'notebook_sha256': report['notebook_sha256'],
        'kernel_metadata_sha256': report['kernel_metadata_sha256'],
        'source_archive_sha256': report['source_archive_sha256'],
        'source_files': report['source_files'],
        'builder_sha256': report['builder_sha256'],
        'runtime_sha256': report['runtime_sha256'],
        'tests': report['tests'],
        'test_evidence': report['test_evidence'],
        'test_command': report['test_command'],
        'test_execution': report['test_execution'],
        'model_references': report['inputs'].get('model_sources', []),
        'dataset_references': report['inputs'].get('dataset_sources', []),
        'competition_references': report['inputs'].get('competition_sources', []),
        'submission_sha256': report.get('submission_sha256'),
        'submission_bytes': report.get('submission_bytes'),
        'submission_binding': report['submission_binding'],
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'dist')
    parser.add_argument('--kernel-id', default=DEFAULT_KERNEL_ID)
    parser.add_argument('--action-evidence', action='store_true', help='Enable automatic observed action-effect feedback')
    parser.add_argument('--test-execution-command')
    parser.add_argument('--test-execution-result')
    parser.add_argument('--test-execution-verified-at')
    args = parser.parse_args()
    supplied = [args.test_execution_command, args.test_execution_result, args.test_execution_verified_at]
    if any(supplied) and not all(supplied):
        parser.error('test execution command, result, and verified-at must be supplied together')
    test_execution = None
    if all(supplied):
        test_execution = {
            'status': 'passed',
            'command': args.test_execution_command,
            'result': args.test_execution_result,
            'verified_at': args.test_execution_verified_at,
        }
    report = build_candidate(ROOT, args.output_dir, args.kernel_id, action_evidence=args.action_evidence)
    if test_execution is not None:
        report['test_execution'] = test_execution
        write_stable_json(args.output_dir / 'build-report.json', report)
        manifest_path = args.output_dir / 'release-manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['test_execution'] = test_execution
        write_stable_json(manifest_path, manifest)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()

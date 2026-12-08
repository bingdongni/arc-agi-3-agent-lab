"""Generate Kaggle notebook for ARC-AGI-3 CodeGen Agent.

Creates a self-contained notebook that:
1. Installs ARC-AGI SDK
2. Embeds the agent code
3. Loads the model
4. Runs all games
5. Outputs submission.parquet
"""

import json
import hashlib
import os
import sys

# Paths
AGENT_CODE_PATH = os.path.join(os.path.dirname(__file__), "code_gen_agent.py")
OUTPUT_NOTEBOOK = os.path.join(os.path.dirname(__file__), "arc3-codegen-v3.ipynb")
AGENT_SOURCE_BEGIN = "# === BEGIN EMBEDDED AGENT SOURCE ===\n"
AGENT_SOURCE_END = "# === END EMBEDDED AGENT SOURCE ===\n"


def _read_agent_code() -> str:
    """Read the agent source code."""
    with open(AGENT_CODE_PATH, "rb") as f:
        return f.read().decode("utf-8")


def _cell(cell_type: str, source: str, cell_id: str = None) -> dict:
    """Create a notebook cell."""
    lines = source.split("\n")
    source_lines = [line + "\n" for line in lines[:-1]]
    if lines[-1]:
        source_lines.append(lines[-1])
    
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source_lines,
    }
    cell["id"] = cell_id or (
        "cell-" + hashlib.sha256(f"{cell_type}\0{source}".encode("utf-8")).hexdigest()[:12]
    )
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def generate_notebook() -> None:
    """Generate the complete Kaggle notebook."""
    agent_code = _read_agent_code()

    cells = []

    # --- Cell 1: Start the notebook-wide runtime clock ---
    cells.append(_cell("code", '''# Start the notebook-wide runtime clock
import time as _time
import os as _os
_NOTEBOOK_STARTED_MONOTONIC = _time.monotonic()
_os.environ["ARC_NOTEBOOK_STARTED_MONOTONIC"] = str(_NOTEBOOK_STARTED_MONOTONIC)
_os.environ["ARC_NOTEBOOK_EMBEDDED"] = "true"
print(f"Notebook runtime clock started at {_NOTEBOOK_STARTED_MONOTONIC:.3f}")
'''))

    # --- Cell 1.5: vLLM Setup (Tufa-style, 35B model) ---
    # Follows Tufa Labs' proven approach:
    # - Single strategy: default FlashInfer (no special env vars)
    # - flashinfer-cubin provides the pinned Blackwell-family precompiled bundle
    # - The exact bundle plus realized vLLM backends are verified before play
    # - 35B model (cmechevalier/face-of-agi-qwen36-35b-fp8-weights)
    cells.append(_cell("code", r'''# === vLLM Setup (Tufa-style, Qwen3.6-35B-FP8) ===
    # Proven approach: pinned FlashInfer CUBIN bundle on sm_120 Blackwell.
# Tufa v9 verified this works on RTX Pro 6000 (sm_120).
    # The official 0.6.6 bundle uses Blackwell-family ISA names rather than a
    # literal sm_120 filename; verify the exact wheel hash and runtime path.
import os, subprocess, sys, time, json, shutil, urllib.request, signal, hashlib
from pathlib import Path

KAGGLE = os.name == 'posix' and os.path.isdir('/kaggle')
VLLM_HOST = '127.0.0.1'
VLLM_PORT = 1234
VLLM_BASE_URL = f'http://{VLLM_HOST}:{VLLM_PORT}/v1'
VLLM_MAX_MODEL_LEN = 65536
SERVED_MODEL_NAME = 'vrfai/Qwen3.6-27B-FP8'  # API name (actual model is 35B)

WHEELHOUSE_OWNER = 'driessmit1'
WHEELHOUSE_SLUG = 'arc3-vllm-h100-wheelhouse-v3'
MODEL_OWNER = 'cmechevalier'
MODEL_SLUG = 'face-of-agi-qwen36-35b-fp8-weights'

if not KAGGLE:
    print('Local dev mode - skipping vLLM setup', flush=True)
    os.environ['ARC_LLM_MODE'] = 'transformers'
else:
    WORKING_DIR = Path('/kaggle/working')
    SITE_PACKAGES = WORKING_DIR / 'vllm-site-packages'
    VLLM_SERVER_LOG = WORKING_DIR / 'vllm-openai-server.log'
    VLLM_SERVER_PID = WORKING_DIR / 'vllm-openai-server.pid'
    INSTALL_STAMP = SITE_PACKAGES / f'.{WHEELHOUSE_SLUG}'
    FLASHINFER_CUBIN_WHEEL_SHA256 = '36508dfc792eb5ecfb15d2c140a7702812e1fa1ab0fb03929b2ed55e3e8191f3'
    STAMP_TEXT = (
        'vllm==0.19.0 torch==2.10.0 flashinfer==0.6.6 '
        f'flashinfer-cubin-sha256={FLASHINFER_CUBIN_WHEEL_SHA256}\n'
    )

    # --- Resolve dataset paths ---
    def resolve_kaggle_dataset_path(owner, slug):
        # Check standard Kaggle mount paths
        for candidate in [Path(f'/kaggle/input/{slug}'), Path(f'/kaggle/input/datasets/{owner}/{slug}')]:
            if candidate.exists():
                return candidate
        # Fallback: search /kaggle/input entries
        try:
            for entry in sorted(os.listdir('/kaggle/input')):
                full = Path('/kaggle/input') / entry
                if full.is_dir():
                    if entry == slug or entry.endswith(slug):
                        return full
                    try:
                        for sub in sorted(os.listdir(full)):
                            if sub == slug or sub.endswith(slug):
                                return full / sub
                    except OSError:
                        pass
        except OSError:
            pass
        return Path(f'/kaggle/input/{slug}')

    WHEELHOUSE = resolve_kaggle_dataset_path(WHEELHOUSE_OWNER, WHEELHOUSE_SLUG)
    MODEL_PATH = resolve_kaggle_dataset_path(MODEL_OWNER, MODEL_SLUG)

    print(f'vLLM wheelhouse path: {WHEELHOUSE}', flush=True)
    print(f'Qwen 35B model path: {MODEL_PATH}', flush=True)

    # --- Dataset existence diagnostics ---
    for label, path in [('Wheelhouse', WHEELHOUSE), ('Model', MODEL_PATH)]:
        if path.exists():
            try:
                files = sorted(os.listdir(path))
                print(f'{label} contents ({len(files)} files): {files[:10]}...', flush=True)
            except OSError as e:
                print(f'{label} cannot list: {e}', flush=True)
        else:
            print(f'{label} NOT FOUND at {path}', flush=True)

    print('All /kaggle/input entries:', flush=True)
    for entry in sorted(os.listdir('/kaggle/input')):
        full = Path('/kaggle/input') / entry
        if full.is_dir():
            try:
                n = len(os.listdir(full))
                print(f'  {entry}/ ({n} items)', flush=True)
            except OSError:
                print(f'  {entry}/ (cannot list)', flush=True)

    # --- GPU verification (Tufa-style assert) ---
    assert shutil.which('nvidia-smi'), 'CUDA GPU check failed: nvidia-smi not available'
    result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                            capture_output=True, text=True)
    assert result.returncode == 0, f'nvidia-smi failed: {result.stderr.strip()}'
    gpu_names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert gpu_names, 'nvidia-smi did not report any CUDA GPUs'
    expected_patterns = ('rtx pro 6000',)
    mismatched = [name for name in gpu_names if not any(p in name.lower() for p in expected_patterns)]
    assert not mismatched, f'Unexpected GPU type: {gpu_names} (expected RTX Pro 6000)'
    print(f'CUDA GPU check passed: {gpu_names}', flush=True)

    # Show compute capability
    result2 = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                             capture_output=True, text=True)
    assert result2.returncode == 0, f'Compute capability query failed: {result2.stderr.strip()}'
    compute_capabilities = [
        line.strip() for line in result2.stdout.splitlines() if line.strip()
    ]
    assert compute_capabilities == ['12.0'], (
        f'Unexpected compute capability: {compute_capabilities} (expected sm_120 / 12.0)'
    )
    print(f'Compute capability: {compute_capabilities[0]}', flush=True)

    # --- HARD CHECK: datasets must exist ---
    missing = [str(p) for p in (WHEELHOUSE, MODEL_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError('CRITICAL: Missing dataset path(s): ' + ', '.join(missing))

    # --- vLLM environment (matching Tufa exactly) ---
    def vllm_env():
        env = os.environ.copy()
        existing = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = str(SITE_PACKAGES) if not existing else f'{SITE_PACKAGES}{os.pathsep}{existing}'
        env.update({
            'USE_TF': '0',
            'TRANSFORMERS_NO_TF': '1',
            'TRANSFORMERS_NO_TORCHVISION': '1',
            'VLLM_NO_USAGE_STATS': '1',
        })
        # Insurance: set FLASHINFER_CUBIN_DIR if flashinfer_cubin package exists
        fi_cubin_pkg = SITE_PACKAGES / 'flashinfer_cubin'
        if fi_cubin_pkg.exists():
            cubins_dir = fi_cubin_pkg / 'cubins'
            if cubins_dir.exists():
                env['FLASHINFER_CUBIN_DIR'] = str(cubins_dir)
        return env

    # --- Install vLLM from wheelhouse ---
    def cached_install_is_usable():
        if not INSTALL_STAMP.exists() or INSTALL_STAMP.read_text(encoding='utf-8') != STAMP_TEXT:
            return False
        result = subprocess.run(
            [sys.executable, '-c', "import vllm, torch; print(f'Cached vLLM {vllm.__version__}, torch {torch.__version__}')"],
            env=vllm_env(), text=True)
        return result.returncode == 0

    requirements = WHEELHOUSE / 'requirements.lock'
    if not requirements.exists():
        raise FileNotFoundError(f'CRITICAL: Missing wheelhouse lock file: {requirements}')

    flashinfer_wheels = sorted(
        path for path in WHEELHOUSE.rglob('flashinfer_cubin-0.6.6-py3-none-any.whl')
        if path.is_file()
    )
    if len(flashinfer_wheels) != 1:
        raise RuntimeError(
            'CRITICAL: expected exactly one flashinfer_cubin 0.6.6 wheel, '
            f'found {flashinfer_wheels}'
        )
    flashinfer_wheel = flashinfer_wheels[0]
    if flashinfer_wheel.stat().st_size != 267661457:
        raise RuntimeError(
            'CRITICAL: flashinfer_cubin wheel size mismatch: '
            f'{flashinfer_wheel.stat().st_size}'
        )
    wheel_digest = hashlib.sha256()
    with flashinfer_wheel.open('rb') as wheel_handle:
        for wheel_chunk in iter(lambda: wheel_handle.read(1024 * 1024), b''):
            wheel_digest.update(wheel_chunk)
    actual_wheel_sha256 = wheel_digest.hexdigest()
    if actual_wheel_sha256 != FLASHINFER_CUBIN_WHEEL_SHA256:
        raise RuntimeError(
            'CRITICAL: flashinfer_cubin wheel SHA256 mismatch: '
            f'expected={FLASHINFER_CUBIN_WHEEL_SHA256}, actual={actual_wheel_sha256}'
        )
    print(
        f'flashinfer_cubin wheel SHA256 verified: {actual_wheel_sha256}',
        flush=True,
    )

    if cached_install_is_usable():
        print(f'Using cached vLLM install at {SITE_PACKAGES}', flush=True)
    else:
        shutil.rmtree(SITE_PACKAGES, ignore_errors=True)
        SITE_PACKAGES.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, '-m', 'pip', 'install',
            '--no-index', '--find-links', str(WHEELHOUSE),
            '--requirement', str(requirements),
            '--target', str(SITE_PACKAGES),
            '--upgrade', '--ignore-installed',
            '--only-binary', ':all:', '--no-compile',
            '--disable-pip-version-check', '--no-warn-conflicts',
        ]
        print('Installing vLLM wheelhouse into', SITE_PACKAGES, flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout[-1000:] if len(result.stdout) > 1000 else result.stdout, flush=True)
        if result.returncode != 0:
            print('STDERR:', result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr, flush=True)
            raise RuntimeError('CRITICAL: vLLM wheelhouse installation failed')
        INSTALL_STAMP.write_text(STAMP_TEXT, encoding='utf-8')
        print('vLLM wheelhouse installed successfully', flush=True)

    # --- Verify flashinfer-cubin installation ---
    # CRITICAL: flashinfer-cubin is a SEPARATE package (flashinfer_cubin/),
    # NOT a subpackage (flashinfer/cubin/). FlashInfer at runtime uses
    # importlib.util.find_spec("flashinfer_cubin") to detect it.
    # It provides the exact precompiled bundle already proven on sm_120.
    # Without it, FlashInfer falls back to JIT compilation which FAILS on Blackwell.

    # Verify the exact package and its official CUBIN manifest. Fail closed:
    # unrelated .cubin files elsewhere in site-packages are not acceptable.
    print(f'=== FlashInfer CUBIN Pre-flight Check ===', flush=True)
    verify_cmd = [sys.executable, '-c',
        'import vllm, torch; '
        'assert vllm.__version__ == "0.19.0", vllm.__version__; '
        'assert torch.__version__ == "2.10.0+cu128", torch.__version__; '
        'assert torch.version.cuda == "12.8", torch.version.cuda; '
        'import flashinfer; '
        'assert flashinfer.__version__ == "0.6.6", flashinfer.__version__; '
        'print(f"vLLM version: {vllm.__version__}"); '
        'print(f"torch version: {torch.__version__}"); '
        'print(f"torch CUDA: {torch.version.cuda}"); '
        'print(f"flashinfer version: {flashinfer.__version__}"); '
        'import flashinfer_cubin; '
        'assert flashinfer_cubin.__version__ == "0.6.6", flashinfer_cubin.__version__; '
        'from pathlib import Path; '
        'cubin_dir = Path(flashinfer_cubin.get_cubin_dir()).resolve(); '
        'assert cubin_dir.is_dir(), cubin_dir; '
        'cubins = flashinfer_cubin.list_cubins(); '
        'assert len(cubins) == 9734, f"unexpected CUBIN count: {len(cubins)}"; '
        'assert cubins == sorted(cubins), "CUBIN list is not deterministic"; '
        'assert len(set(cubins)) == len(cubins), "duplicate CUBIN paths"; '
        'assert all((cubin_dir / item).is_file() for item in cubins), "manifest contains missing files"; '
        'assert all((cubin_dir / item).resolve().is_relative_to(cubin_dir) for item in cubins), "manifest escapes cubin_dir"; '
        'cubin_bytes = sum((cubin_dir / item).stat().st_size for item in cubins); '
        'assert cubin_bytes == 1104639896, f"unexpected CUBIN bytes: {cubin_bytes}"; '
        'print(f"flashinfer_cubin version: {flashinfer_cubin.__version__}"); '
        'print(f"flashinfer_cubin cubin_dir: {cubin_dir}"); '
        'print(f"Verified CUBIN files: {len(cubins)}, bytes: {cubin_bytes}")']
    verify_result = subprocess.run(verify_cmd, env=vllm_env(), capture_output=True, text=True)

    if verify_result.returncode != 0:
        raise RuntimeError(
            'CRITICAL: flashinfer_cubin 0.6.6 manifest preflight failed:\n'
            + verify_result.stderr.strip()[:2000]
        )
    print(f'  flashinfer_cubin manifest: PASSED', flush=True)
    for line in verify_result.stdout.strip().split('\n'):
        print(f'    {line}', flush=True)

    get_dir_cmd = [sys.executable, '-c',
        'import flashinfer_cubin; print(flashinfer_cubin.get_cubin_dir())']
    get_dir_result = subprocess.run(get_dir_cmd, env=vllm_env(), capture_output=True, text=True)
    if get_dir_result.returncode != 0:
        raise RuntimeError('CRITICAL: failed to resolve flashinfer_cubin CUBIN directory')
    cubin_dir = get_dir_result.stdout.strip()
    if not cubin_dir or not os.path.isdir(cubin_dir):
        raise RuntimeError(f'CRITICAL: invalid flashinfer CUBIN directory: {cubin_dir!r}')
    os.environ['FLASHINFER_CUBIN_DIR'] = cubin_dir
    print(f'  FLASHINFER_CUBIN_DIR set to: {cubin_dir}', flush=True)

    print(f'=== FlashInfer CUBIN Pre-flight Check: PASSED ===', flush=True)

    # --- Helper functions ---
    def tail_server_log(lines=200):
        if VLLM_SERVER_LOG.exists():
            return '\n'.join(VLLM_SERVER_LOG.read_text(encoding='utf-8', errors='replace').splitlines()[-lines:])
        return ''

    def error_lines_from_log():
        if not VLLM_SERVER_LOG.exists():
            return ''
        keywords = ('error', 'failed', 'critical', 'fatal', 'exception', 'traceback', 'runtimeerror', 'segfault')
        try:
            lines = VLLM_SERVER_LOG.read_text(encoding='utf-8', errors='replace').splitlines()
            return '\n'.join(l for l in lines if any(k in l.lower() for k in keywords))[:3000]
        except Exception:
            return ''

    def kill_vllm_server():
        if VLLM_SERVER_PID.exists():
            try:
                pid = int(VLLM_SERVER_PID.read_text().strip())
                os.kill(pid, signal.SIGTERM)
                time.sleep(2)
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            except OSError:
                pass
            VLLM_SERVER_PID.unlink(missing_ok=True)

    # --- Start vLLM server (single strategy, Tufa-style) ---
    # NO special env vars, NO FlashInfer hiding, NO multi-strategy fallback.
    # Tufa's v9 proves this works on RTX Pro 6000 with flashinfer-cubin installed.
    print('\n--- Starting vLLM server (Tufa-style, default FlashInfer) ---', flush=True)
    print('NOTE: Server startup takes ~6 minutes (model loading + warmup). Please wait...', flush=True)
    kill_vllm_server()
    time.sleep(2)

    VLLM_SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    VLLM_SERVER_PID.unlink(missing_ok=True)
    log_handle = VLLM_SERVER_LOG.open('w', encoding='utf-8')

    cmd = [
        sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
        '--model', str(MODEL_PATH),
        '--served-model-name', SERVED_MODEL_NAME,
        '--host', VLLM_HOST,
        '--port', str(VLLM_PORT),
        '--tensor-parallel-size', '1',
        '--enable-auto-tool-choice',
        '--tool-call-parser', 'qwen3_coder',
        '--generation-config', 'vllm',
        '--enable-prefix-caching',
        '--default-chat-template-kwargs', '{"preserve_thinking": true}',
        '--reasoning-parser', 'qwen3',
        '--max-model-len', str(VLLM_MAX_MODEL_LEN),
    ]
    print('Command:', ' '.join(cmd), flush=True)
    process = subprocess.Popen(cmd, env=vllm_env(), stdout=log_handle, stderr=subprocess.STDOUT, text=True)
    VLLM_SERVER_PID.write_text(str(process.pid), encoding='utf-8')
    print(f'vLLM server PID: {process.pid}', flush=True)

    # --- Wait for vLLM server to be ready ---
    TIMEOUT_SECONDS = 900  # 15 minutes (Tufa uses same timeout)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    url = f'{VLLM_BASE_URL}/models'
    server_started = False
    last_progress_log = time.monotonic()
    check_count = 0

    while time.monotonic() < deadline:
        # Check if process is still alive
        if VLLM_SERVER_PID.exists():
            try:
                os.kill(int(VLLM_SERVER_PID.read_text().strip()), 0)
            except OSError as exc:
                log_handle.close()
                errs = error_lines_from_log()
                tail = tail_server_log()
                raise RuntimeError(
                    f'vLLM server process died: {exc}\n'
                    f'Error lines:\n{errs}\n\n'
                    f'Last 80 lines:\n{tail}'
                )
        # Check if server is ready
        check_count += 1
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                models = json.loads(resp.read().decode())
                model_rows = models.get('data')
                if not isinstance(model_rows, list) or not any(
                    row.get('id') == SERVED_MODEL_NAME
                    and row.get('max_model_len') == VLLM_MAX_MODEL_LEN
                    and Path(row.get('root', '')).resolve() == MODEL_PATH.resolve()
                    for row in model_rows
                    if isinstance(row, dict)
                ):
                    raise RuntimeError(
                        'vLLM /models contract mismatch: '
                        f'expected model={SERVED_MODEL_NAME}, root={MODEL_PATH}, '
                        f'max_model_len={VLLM_MAX_MODEL_LEN}; got {models}'
                    )
                elapsed = time.monotonic() - (deadline - TIMEOUT_SECONDS)
                print(f'vLLM server ready after {elapsed:.0f}s! Models: {models}', flush=True)
                server_started = True
                break
        except RuntimeError:
            raise
        except Exception:
            # Print progress every 30 seconds
            now = time.monotonic()
            if now - last_progress_log >= 30:
                elapsed = now - (deadline - TIMEOUT_SECONDS)
                remaining = deadline - now
                # Show last meaningful log line
                last_lines = tail_server_log(5)
                progress_msg = f'  [{elapsed:.0f}s elapsed, {remaining:.0f}s remaining] Waiting for vLLM...'
                if last_lines:
                    # Show the most relevant recent line
                    for line in reversed(last_lines.split('\n')):
                        line = line.strip()
                        if line and any(k in line.lower() for k in ('loading', 'model', 'init', 'start', 'cuda', 'gpu', 'memory')):
                            progress_msg += f' (latest: {line[:80]})'
                            break
                print(progress_msg, flush=True)
                last_progress_log = now
            time.sleep(5)

    if not server_started:
        log_handle.close()
        kill_vllm_server()
        errs = error_lines_from_log()
        tail = tail_server_log()
        raise TimeoutError(
            f'Timed out waiting for vLLM server after {TIMEOUT_SECONDS}s.\n'
            f'Error lines:\n{errs}\n\n'
            f'Last 80 lines:\n{tail}'
        )

    # The previous verified Kaggle path selected these exact RTX Pro 6000 backends.
    # Validate the realized runtime, not an architecture substring in filenames.
    time.sleep(1)
    server_log_text = VLLM_SERVER_LOG.read_text(encoding='utf-8', errors='replace')
    required_backend_markers = (
        'Using TRITON Fp8 MoE backend',
        'Using FLASH_ATTN attention backend',
        'Using Triton/FLA GDN prefill kernel',
    )
    missing_backend_markers = [
        marker for marker in required_backend_markers if marker not in server_log_text
    ]
    if missing_backend_markers:
        raise RuntimeError(
            'CRITICAL: vLLM did not realize the proven RTX Pro 6000 backend path: '
            + ', '.join(missing_backend_markers)
        )
    forbidden_kernel_errors = (
        'no kernel image is available for execution on the device',
        'invalid device function',
        'this kernel only supports sm100f',
        'cuda_error_invalid_source',
        'ptxas fatal',
        'jit compilation failed',
        'failed to compile cuda',
        'nvrtc error',
        'fetching cubin',
        'missingjitcacheerror',
    )
    realized_kernel_errors = [
        marker for marker in forbidden_kernel_errors if marker in server_log_text.lower()
    ]
    if realized_kernel_errors:
        raise RuntimeError(
            'CRITICAL: vLLM startup log contains GPU kernel failures: '
            + ', '.join(realized_kernel_errors)
        )
    print(
        'vLLM RTX Pro 6000 backend path verified: TRITON FP8 MoE + FLASH_ATTN + Triton/FLA GDN',
        flush=True,
    )

    # --- Structured tool-call smoke test ---
    smoke_tools = [{
        'type': 'function',
        'function': {
            'name': 'python',
            'description': 'Execute Python code.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'code': {'type': 'string'},
                },
                'required': ['code'],
                'additionalProperties': False,
            },
        },
    }]
    payload = json.dumps({
        'model': SERVED_MODEL_NAME,
        'messages': [{
            'role': 'user',
            'content': 'Call the python tool exactly once with code `print(2 + 2)` and no other code.',
        }],
        'tools': smoke_tools,
        'tool_choice': 'required',
        'temperature': 0.0,
        'max_tokens': 512,
        'chat_template_kwargs': {'enable_thinking': False},
    }).encode()
    req = urllib.request.Request(
        f'{VLLM_BASE_URL}/chat/completions',
        data=payload, headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read().decode())
    choices = result.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f'vLLM tool smoke returned invalid choices: {result}')
    choice = choices[0]
    smoke_tool_calls = choice.get('message', {}).get('tool_calls')
    if choice.get('finish_reason') != 'tool_calls' or not smoke_tool_calls:
        raise RuntimeError(f'vLLM tool smoke did not return a structured tool call: {result}')
    smoke_function = smoke_tool_calls[0].get('function', {})
    if smoke_function.get('name') != 'python':
        raise RuntimeError(f'vLLM tool smoke returned the wrong tool: {smoke_tool_calls[0]}')
    smoke_arguments = smoke_function.get('arguments')
    if isinstance(smoke_arguments, str):
        smoke_arguments = json.loads(smoke_arguments)
    if not isinstance(smoke_arguments, dict) or not str(smoke_arguments.get('code', '')).strip():
        raise RuntimeError(f'vLLM tool smoke returned invalid arguments: {smoke_arguments!r}')
    smoke_code = str(smoke_arguments['code']).strip()
    if len(smoke_code) > 2000:
        raise RuntimeError('vLLM tool smoke returned unexpectedly long Python code')
    import ast, contextlib, io
    try:
        smoke_tree = ast.parse(smoke_code, mode='exec')
    except SyntaxError as exc:
        raise RuntimeError(f'vLLM tool smoke returned invalid Python: {exc}') from exc
    allowed_smoke_nodes = (
        ast.Module, ast.Expr, ast.Call, ast.Name, ast.Load, ast.Store,
        ast.Assign, ast.Constant, ast.BinOp, ast.UnaryOp,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
        ast.UAdd, ast.USub,
    )
    smoke_nodes = list(ast.walk(smoke_tree))
    if len(smoke_nodes) > 64 or any(not isinstance(node, allowed_smoke_nodes) for node in smoke_nodes):
        raise RuntimeError('vLLM tool smoke code exceeded the safe arithmetic AST contract')
    assigned_names = {
        target.id
        for node in smoke_nodes if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    for node in smoke_nodes:
        if isinstance(node, ast.Assign) and any(not isinstance(target, ast.Name) for target in node.targets):
            raise RuntimeError('vLLM tool smoke may assign only simple local names')
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id != 'print' or node.keywords:
                raise RuntimeError('vLLM tool smoke may call only print(...)')
        if isinstance(node, ast.Name) and node.id != 'print' and node.id not in assigned_names:
            raise RuntimeError(f'vLLM tool smoke used an unknown name: {node.id}')
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise RuntimeError('vLLM tool smoke constants must be numeric')
            if abs(float(node.value)) > 1000:
                raise RuntimeError('vLLM tool smoke numeric constant is out of range')
    smoke_stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(smoke_stdout):
            exec(
                compile(smoke_tree, '<vllm-tool-smoke>', 'exec'),
                {'__builtins__': {'print': print}},
                {},
            )
    except Exception as exc:
        raise RuntimeError(f'vLLM tool smoke Python execution failed: {exc}') from exc
    smoke_output = smoke_stdout.getvalue().strip()
    if smoke_output != '4':
        raise RuntimeError(
            f'vLLM tool smoke Python returned {smoke_output!r}, expected exactly "4"'
        )
    print(f'\n{"="*88}', flush=True)
    print(
        'VLLM STRUCTURED TOOL SMOKE TEST PASSED: '
        f'name=python, output={smoke_output!r}, code={smoke_code[:120]!r}',
        flush=True,
    )
    print(f'{"="*88}\n', flush=True)

    # --- Set environment for agent ---
    os.environ['ARC_LLM_MODE'] = 'vllm'
    os.environ['ARC_VLLM_BASE_URL'] = VLLM_BASE_URL
    os.environ['ARC_VLLM_MODEL_NAME'] = SERVED_MODEL_NAME
    existing_pp = os.environ.get('PYTHONPATH', '')
    os.environ['PYTHONPATH'] = str(SITE_PACKAGES) if not existing_pp else f'{SITE_PACKAGES}{os.pathsep}{existing_pp}'
    print(f'vLLM mode ACTIVE: model={SERVED_MODEL_NAME}, url={VLLM_BASE_URL}', flush=True)
    print(f'Actual model path: {MODEL_PATH}', flush=True)
'''))

    # --- Cell 2: Install ARC-AGI SDK ---
    cells.append(_cell("code", '''# Install ARC-AGI SDK
import subprocess, sys, os, glob

KAGGLE = os.name == 'posix' and os.path.isdir('/kaggle')

if KAGGLE:
    # Competition wheelhouse path (provided by Kaggle)
    wheels_dir = f'/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels'

    if not os.path.isdir(wheels_dir):
        # Fallback: search for wheels directory
        for pattern in ['/kaggle/input/**/arc_agi_3_wheels']:
            matches = glob.glob(pattern, recursive=True)
            if matches:
                wheels_dir = matches[0]
                break

    if os.path.isdir(wheels_dir):
        print(f'Installing SDK wheels from {wheels_dir}')
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-index',
             '--upgrade',
             '--no-warn-conflicts', '--disable-pip-version-check',
             '--find-links', wheels_dir, 'arc-agi==0.9.8'],
            capture_output=True, text=True
        )
        print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
        if result.returncode != 0:
            print('STDERR:', result.stderr[-500:] if len(result.stderr) > 500 else result.stderr)
            raise RuntimeError('Failed to install required ARC SDK 0.9.8')
    else:
        print('WARNING: arc_agi_3_wheels directory not found')
        print('SDK may already be pre-installed on Kaggle')
else:
    print('Local dev -- skipping wheel install')

# Verify installation
try:
    import importlib.metadata as _metadata
    from arc_agi import Arcade, OperationMode
    from arcengine import FrameData, GameAction, GameState
    _arc_sdk_version = _metadata.version('arc-agi')
    if KAGGLE and _arc_sdk_version != '0.9.8':
        raise RuntimeError(f'Expected arc-agi 0.9.8, got {_arc_sdk_version}')
    _rerun_raw = os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower()
    if _rerun_raw in {'true', '1', 'yes', 'on'}:
        if not hasattr(OperationMode, 'COMPETITION'):
            raise RuntimeError('Competition rerun requires OperationMode.COMPETITION')
    elif _rerun_raw not in {'', 'false', '0', 'no', 'off'}:
        raise RuntimeError(
            f'Unrecognized KAGGLE_IS_COMPETITION_RERUN value: {_rerun_raw!r}'
        )
    print(f"ARC-AGI SDK {_arc_sdk_version} imported successfully")
except ImportError as e:
    raise RuntimeError(f"Could not import ARC-AGI SDK: {e}") from e
'''))

    # --- Cell 3: GPU and model detection ---
    cells.append(_cell("code", '''# GPU and model detection
import os, torch, json

KAGGLE = os.name == 'posix' and os.path.isdir('/kaggle')

# Debug log file (survives log truncation)
DEBUG_LOG = '/kaggle/working/debug_env.log' if KAGGLE else 'debug_env.log'

def _log(msg):
    print(msg)
    if KAGGLE:
        with open(DEBUG_LOG, 'a') as f:
            f.write(msg + '\\n')

_log(f"=== Environment Detection ===")
_log(f"KAGGLE={KAGGLE}")

# Check GPU
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_count = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0)
    gpu_mem = getattr(props, 'total_memory', getattr(props, 'total_mem', 0)) / 1e9
    _log(f"GPU: {gpu_name} x{gpu_count} ({gpu_mem:.1f} GB)")
    os.environ["ARC_GPU_NAME"] = gpu_name
    os.environ["ARC_GPU_COUNT"] = str(gpu_count)
else:
    _log("WARNING: No GPU detected!")
    os.environ["ARC_GPU_NAME"] = "CPU"
    os.environ["ARC_GPU_COUNT"] = "0"

# Check model availability - deep scan for Kaggle model_sources
model_found = False
model_path = None

def _has_model_files(path):
    try:
        files = os.listdir(path)
    except OSError:
        return False
    return 'config.json' in files and any(f.endswith(('.safetensors', '.bin')) for f in files)

def _scan_for_model(root, max_depth=7, depth=0):
    if depth > max_depth:
        return None
    if _has_model_files(root):
        config_path = os.path.join(root, 'config.json')
        try:
            with open(config_path, encoding='utf-8') as f:
                cfg = json.load(f)
            mt = cfg.get('model_type', '')
            _log(f"  Found model_type={mt} at {root}")
            if mt in ('qwen2', 'qwen3_moe', 'qwen3', 'qwen2_moe', 'qwen3_coder', 'qwen3_5', 'qwen3_5_moe'):
                return root
            _log(f"  Skipping unsupported model_type={mt!r} at {root}")
        except (OSError, ValueError, TypeError) as exc:
            _log(f"  Skipping invalid model config at {root}: {type(exc).__name__}")
    try:
        entries = sorted(os.listdir(root))
        if depth <= 2:
            _log(f"  Scanning {root} ({len(entries)} entries, depth={depth})")
        for entry in entries:
            sub = os.path.join(root, entry)
            if os.path.isdir(sub):
                result = _scan_for_model(sub, max_depth, depth + 1)
                if result:
                    return result
    except OSError:
        pass
    return None

if KAGGLE:
    _log("Listing /kaggle/input contents:")
    try:
        for entry in sorted(os.listdir('/kaggle/input')):
            full = os.path.join('/kaggle/input', entry)
            if os.path.isdir(full):
                try:
                    sub = os.listdir(full)
                    _log(f"  {entry}/ ({len(sub)} items)")
                    # Show first 3 sub-entries for deep paths
                    if entry == 'models' or len(sub) <= 5:
                        for s in sub[:10]:
                            _log(f"    {s}")
                except OSError:
                    _log(f"  {entry}/ (cannot list)")
    except OSError:
        pass

    _log("Scanning for model files...")
    model_path = _scan_for_model('/kaggle/input', max_depth=7)
    if model_path:
        model_found = True
        os.environ["ARC_MODEL_PATH"] = model_path

if model_found:
    _log(f"MODEL FOUND: {model_path}")
elif KAGGLE:
    raise RuntimeError("No supported Qwen model found under /kaggle/input")
else:
    _log("Local development mode: Kaggle model discovery skipped")

_log(f"\\n=== Environment Summary ===")
_log(f"GPU: {os.environ.get('ARC_GPU_NAME', 'unknown')}")
_log(f"Model: Found at {model_path}" if model_found else "Model: local development")
_log(f"Python: {sys.version}")
_log(f"PyTorch: {torch.__version__}")
_log(f"CUDA: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
_log(f"Debug log: {DEBUG_LOG}")
'''))

    # --- Cell 4: Embed agent code byte-for-byte ---
    if not agent_code.endswith('\n'):
        raise RuntimeError('code_gen_agent.py must end with a newline for exact embedding')
    agent_sha256 = hashlib.sha256(agent_code.encode('utf-8')).hexdigest()
    embedded_cell_source = (
        '# === CodeGen Agent (embedded) ===\n'
        '# Source: code_gen_agent.py\n'
        '# Based on Tufa Labs ToolAgent approach for ARC-AGI-3\n'
        '# v17: bounded checkpoint execution + executable world model + semantic memory\n'
        f'# Agent source SHA256: {agent_sha256}\n\n'
        + AGENT_SOURCE_BEGIN
        + agent_code
        + AGENT_SOURCE_END
        + '\n'
        + 'print("CodeGenAgent v17 code loaded successfully")\n'
        + 'print(f"Agent version: code-gen-v17")\n'
        + 'print(f"MAX_TOOL_STEPS={MAX_TOOL_STEPS}")\n'
        + 'print(f"GAME_TIMEOUT={GAME_TIMEOUT}s")\n'
        + 'print(f"SANDBOX_TIMEOUT={SANDBOX_TIMEOUT}s")\n'
    )
    cells.append(_cell("code", embedded_cell_source))

    # --- Cell 5: Run games ---
    cells.append(_cell("code", '''# === Run all games ===
import os
import time

# Configuration
KAGGLE = os.name == 'posix' and os.path.isdir('/kaggle')
OUTPUT_PATH = '/kaggle/working/submission.parquet' if KAGGLE else 'submission.parquet'
os.environ["ARC_OUTPUT_PATH"] = OUTPUT_PATH
IS_COMPETITION_RERUN = _competition_rerun_requested()

if IS_COMPETITION_RERUN:
    os.environ["OPERATION_MODE"] = "competition"
    os.environ.setdefault("ARC_BASE_URL", "http://gateway:8001")
    os.environ.setdefault("ARC_API_KEY", "test-key-123")

# Set environment variables for the agent
os.environ.setdefault("ARC_GAME_TIMEOUT", "2700")  # Tufa's proven 45-minute cap
os.environ.setdefault("ARC_MAX_TOOL_STEPS", "12")  # Tufa uses 12
os.environ.setdefault("ARC_SANDBOX_TIMEOUT", "30")
os.environ.setdefault("ARC_MAX_OUTPUT_TOKENS", "4096")
os.environ.setdefault("ARC_LENGTH_CONTINUATION", "true")
os.environ.setdefault("ARC_LENGTH_CONTINUATION_MAX_TOKENS", "1536")
os.environ.setdefault("ARC_LENGTH_CONTINUATION_TIMEOUT", "35")
os.environ.setdefault("ARC_LLM_REQUEST_TIMEOUT", "120")
os.environ.setdefault("ARC_CONTEXT_WINDOW", "32768")
os.environ.setdefault("ARC_CONCURRENCY", "16")
os.environ.setdefault("ARC_TOTAL_RUNTIME_SECONDS", "30600")  # 8h30m notebook-wide hard deadline
os.environ.setdefault("ARC_FINALIZATION_GRACE_SECONDS", "900")  # stop all finalization by 8h45m
os.environ.setdefault("ARC_NATIVE_TOOL_HISTORY", "true")
os.environ.setdefault("ARC_ALLOW_INSPECTION", "true")
os.environ.setdefault("ARC_PRESERVE_REASONING_HISTORY", "true")
os.environ.setdefault("ARC_EXACT_RUNTIME_HISTORY", "true")
os.environ.setdefault("ARC_COLLECT_LATENCY", "true")
os.environ.setdefault("ARC_TUFA_WORLD_MODEL", "true")
os.environ.setdefault("ARC_TYPED_WORLD_MODEL", "true")
os.environ.setdefault("ARC_CODE_COMMENT_MEMORY", "true")
os.environ.setdefault("ARC_MEMORY_TELEMETRY", "true")
os.environ.setdefault("ARC_BEHAVIOR_TELEMETRY", "true")
os.environ.setdefault("ARC_ACTIONFUL_REPLAY_REPLAN", "false")
os.environ.setdefault("ARC_LLM_SEED", "")
os.environ.setdefault("ARC_TUFA_STEP_SUMMARY", "true")
os.environ.setdefault("ARC_TUFA_HISTORY_TRIM", "true")
os.environ.setdefault("ARC_TUFA_EXACT_SEGMENTATION", "true")
os.environ.setdefault("ARC_PERSISTENT_CODE_EVIDENCE", "true")
os.environ.setdefault("ARC_PERSISTENT_EVIDENCE_MAX", "256")
os.environ.setdefault("ARC_TERMINAL_CALLBACK_GUARD", "true")
os.environ.setdefault("ARC_ABORT_ON_LLM_ERROR", "true")
os.environ.setdefault("ARC_ACTION_RESULT_METADATA", "true")
os.environ.setdefault("ARC_EXECUTABLE_WORLD_MODEL", "true")
os.environ.setdefault("ARC_SEMANTIC_OUTCOME_MEMORY", "true")
os.environ.setdefault("ARC_EWM_HARD_BLOCK", "false")
os.environ.setdefault("ARC_BOUNDARY_STATE_SYNC", "true")
os.environ.setdefault("ARC_CHECKPOINT_EXECUTION", "true")
os.environ.setdefault("ARC_ACTION_CALL_LIMIT", "16")
os.environ.setdefault("ARC_TOOL_ACTION_LIMIT", "32")
os.environ.setdefault("ARC_REQUEST_VISIBLE_HISTORY", "true")
os.environ.setdefault("ARC_CONTINUATION_CHECKPOINT", "true")
os.environ.setdefault("ARC_STRICT_TOOL_RECOVERY", "true")
os.environ.setdefault("ARC_EWM_TRANSITION_LIMIT", "256")
os.environ.setdefault("ARC_EWM_SEQUENCE_LIMIT", "128")
os.environ.setdefault("ARC_TEMPERATURE", "0.6")
os.environ.setdefault("ARC_LLM_MODE", "auto")  # auto / vllm / transformers
os.environ.setdefault("ARC_VLLM_BASE_URL", "http://127.0.0.1:1234/v1")
os.environ.setdefault("ARC_VLLM_MODEL_NAME", "vrfai/Qwen3.6-27B-FP8")
os.environ.setdefault("MULTIMODAL_CONTEXT", "current_grid")  # Enable grid images for multimodal LLM
os.environ.setdefault("MULTIMODAL_UPSCALE", "4")

# Set correct environments_dir for offline mode
if KAGGLE and not os.environ.get("ARC_ENVIRONMENTS_DIR"):
    comp_wheelhouse = '/kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels'
    if os.path.isdir(comp_wheelhouse):
        env_dir = os.path.join(os.path.dirname(comp_wheelhouse), 'environment_files')
        os.environ["ARC_ENVIRONMENTS_DIR"] = env_dir
        print(f"Environments dir set to: {env_dir}")

print(f"Starting CodeGen Agent v17 (Qwen3.6-35B-FP8 + vLLM + sandbox + EWM)")
print(f"Output: {OUTPUT_PATH}")
print(f"Game timeout: {os.environ['ARC_GAME_TIMEOUT']}s")
print(f"Concurrency: {os.environ['ARC_CONCURRENCY']}")
print(f"Total runtime budget: {os.environ['ARC_TOTAL_RUNTIME_SECONDS']}s")
for _key in (
    "ARC_MAX_OUTPUT_TOKENS",
    "ARC_LENGTH_CONTINUATION_MAX_TOKENS",
    "ARC_LENGTH_CONTINUATION_TIMEOUT",
    "ARC_FINALIZATION_GRACE_SECONDS",
    "ARC_EXECUTABLE_WORLD_MODEL",
    "ARC_SEMANTIC_OUTCOME_MEMORY",
    "ARC_BEHAVIOR_TELEMETRY",
    "ARC_ACTIONFUL_REPLAY_REPLAN",
    "ARC_LLM_SEED",
    "ARC_EWM_HARD_BLOCK",
    "ARC_TYPED_WORLD_MODEL",
    "ARC_BOUNDARY_STATE_SYNC",
    "ARC_CHECKPOINT_EXECUTION",
    "ARC_ACTION_CALL_LIMIT",
    "ARC_TOOL_ACTION_LIMIT",
    "ARC_REQUEST_VISIBLE_HISTORY",
    "ARC_CONTINUATION_CHECKPOINT",
    "ARC_STRICT_TOOL_RECOVERY",
    "ARC_EWM_TRANSITION_LIMIT",
    "ARC_EWM_SEQUENCE_LIMIT",
):
    print(f"{_key}={os.environ[_key]}")
print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

# Run the main agent (main() is defined in Cell 4)
summary = main()

if summary.get('error'):
    raise RuntimeError(f"Agent run failed: {summary['error']}")
expected_games = int(summary.get('n_games', 0) or 0)
completed_games = int(summary.get('completed', 0) or 0)
error_games = int((summary.get('status_counts') or {}).get('error', 0) or 0)
if expected_games <= 0:
    raise RuntimeError('Agent run discovered no environments')
if completed_games != expected_games or error_games:
    raise RuntimeError(
        'Agent run did not finish every environment cleanly: '
        f'completed={completed_games}/{expected_games}, errors={error_games}'
    )

print(f"\\n{'='*60}")
print(f"FINAL RESULTS")
print(f"{'='*60}")
print(f"Total games: {summary.get('n_games', 0)}")
print(f"Games completed: {summary.get('completed', 0)}")
print(f"Full wins: {summary.get('wins', 0)}")
print(f"Total levels: {summary.get('total_levels', 0)}")
print(f"Total actions: {summary.get('total_actions', 0)}")
print(f"Parallel wall time: {summary.get('wall_time', 0):.1f}s")
print(f"Summed game time: {summary.get('total_time', 0):.1f}s")
print(f"Status counts: {summary.get('status_counts', {})}")
print(f"LLM calls: {summary.get('total_llm_calls', 0)}")
print(f"LLM latency: {summary.get('llm_latency', {})}")
print(f"Sandbox calls: {summary.get('total_sandbox_calls', 0)}")
print(f"Confirmed environment actions: {summary.get('confirmed_environment_actions', 0)}")
print(f"Output: {OUTPUT_PATH}")

# Verify submission file. Competition mode already waited for a changed gateway
# file inside _run_with_sdk; validate it again here before notebook completion.
if os.path.exists(OUTPUT_PATH):
    if IS_COMPETITION_RERUN:
        df = _validate_submission_file(OUTPUT_PATH)
    else:
        import pandas as pd
        df = pd.read_parquet(OUTPUT_PATH)
    print(f"\\nSubmission file verified:")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Size: {os.path.getsize(OUTPUT_PATH)} bytes")
else:
    if IS_COMPETITION_RERUN:
        raise RuntimeError('Competition submission file was not generated')
    print(f"\\nWARNING: Offline submission file not found at {OUTPUT_PATH}")
'''))

    # --- Cell 5.5: vLLM Teardown ---
    cells.append(_cell("code", '''# === vLLM Teardown ===
import os, signal, time
from pathlib import Path

KAGGLE = os.name == 'posix' and os.path.isdir('/kaggle')
if KAGGLE:
    pid_path = Path('/kaggle/working/vllm-openai-server.pid')
    site_packages = Path('/kaggle/working/vllm-site-packages')
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text(encoding='utf-8').strip())
            print('Stopping vLLM server...')
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except OSError:
                    break
                time.sleep(1)
        except Exception as exc:
            print(f'Could not stop vLLM server: {exc!r}')
        pid_path.unlink(missing_ok=True)
    import shutil
    shutil.rmtree(site_packages, ignore_errors=True)
    print('vLLM teardown complete')
'''))

    # Build notebook
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0"
            },
            "accelerator": "NvidiaRtxPro6000"
        },
        "cells": cells,
    }

    # Write notebook
    with open(OUTPUT_NOTEBOOK, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=True)

    # Check size
    size_kb = os.path.getsize(OUTPUT_NOTEBOOK) / 1024
    print(f"Notebook generated: {OUTPUT_NOTEBOOK}")
    print(f"Size: {size_kb:.1f} KB")
    if size_kb >= 1024:
        raise RuntimeError(f"Notebook exceeds 1MB limit ({size_kb:.1f} KB)")
    print(f"Notebook size OK (< 1MB)")


if __name__ == "__main__":
    generate_notebook()

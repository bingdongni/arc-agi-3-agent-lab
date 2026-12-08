"""Semantic packaging checks for the ARC3 v17 notebook."""
import json
import hashlib
import os
import tempfile
from pathlib import Path


AGENT_SOURCE_BEGIN = "# === BEGIN EMBEDDED AGENT SOURCE ===\n"
AGENT_SOURCE_END = "# === END EMBEDDED AGENT SOURCE ===\n"
EXPECTED_CELL_HEADERS = [
    "# Start the notebook-wide runtime clock",
    "# === vLLM Setup (Tufa-style, Qwen3.6-35B-FP8) ===",
    "# Install ARC-AGI SDK",
    "# GPU and model detection",
    "# === CodeGen Agent (embedded) ===",
    "# === Run all games ===",
    "# === vLLM Teardown ===",
]
EXPECTED_DATASET_SOURCES = {
    "driessmit1/arc3-vllm-h100-wheelhouse-v3",
    "cmechevalier/face-of-agi-qwen36-35b-fp8-weights",
}


def _expected_embedded_agent_source():
    return Path("code_gen_agent.py").read_bytes().decode("utf-8")


def _embedded_agent_matches_current_source(nb):
    expected = _expected_embedded_agent_source()
    if expected is None:
        return False
    candidates = [
        "".join(cell.get("source", []))
        for cell in nb.get("cells", [])
        if cell.get("cell_type") == "code"
        and "".join(cell.get("source", [])).startswith(EXPECTED_CELL_HEADERS[4])
    ]
    if len(candidates) != 1:
        print(f"  Expected one embedded-agent cell, found {len(candidates)}")
        return False
    cell_source = candidates[0]
    if AGENT_SOURCE_BEGIN not in cell_source or AGENT_SOURCE_END not in cell_source:
        print("  Embedded-agent source sentinels are missing")
        return False
    embedded = cell_source.split(AGENT_SOURCE_BEGIN, 1)[1].split(AGENT_SOURCE_END, 1)[0]
    if embedded.encode("utf-8") != expected.encode("utf-8"):
        print(
            "  Embedded agent differs from code_gen_agent.py: "
            f"embedded_chars={len(embedded)}, expected_chars={len(expected)}"
        )
        return False
    return True


def _embedded_source_hash_matches(nb):
    expected = Path("code_gen_agent.py").read_bytes()
    expected_hash = hashlib.sha256(expected).hexdigest()
    candidates = [
        "".join(cell.get("source", []))
        for cell in nb.get("cells", [])
        if cell.get("cell_type") == "code"
        and "".join(cell.get("source", [])).startswith(EXPECTED_CELL_HEADERS[4])
    ]
    return bool(
        len(candidates) == 1
        and f"# Agent source SHA256: {expected_hash}" in candidates[0]
    )


def _code_cells_compile(nb):
    ok = True
    for index, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        try:
            compile("".join(cell.get("source", [])), f"notebook-cell-{index}", "exec")
        except SyntaxError as exc:
            print(f"  Cell {index} does not compile: {exc}")
            ok = False
    return ok


def _notebook_is_clean(nb):
    return all(
        cell.get("cell_type") != "code"
        or (cell.get("execution_count") is None and cell.get("outputs") == [])
        for cell in nb.get("cells", [])
    )


def _cell_order_is_expected(nb):
    headers = []
    for cell in nb.get("cells", []):
        source = "".join(cell.get("source", []))
        headers.append(source.splitlines()[0] if source.splitlines() else "")
    return headers == EXPECTED_CELL_HEADERS


def _placeholder_validator_rejects_actual_starter_row():
    try:
        import pandas as pd
        import code_gen_agent
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.parquet"
            pd.DataFrame(
                [["1_0", "1", True, 1]],
                columns=["row_id", "game_id", "end_of_game", "score"],
            ).to_parquet(path, index=False)
            try:
                code_gen_agent._validate_submission_file(path)
            except RuntimeError as exc:
                return "placeholder" in str(exc).lower()
    except Exception as exc:
        print(f"  Placeholder semantic check error: {exc!r}")
    return False

# Check kernel-metadata.json
with open('kernel-metadata.json', encoding='utf-8') as f:
    meta = json.load(f)

print('=== kernel-metadata.json ===')
for key in [
    'id', 'title', 'code_file', 'language', 'kernel_type', 'is_private',
    'enable_gpu', 'enable_tpu', 'enable_internet', 'dataset_sources',
    'competition_sources', 'kernel_sources', 'model_sources', 'machine_shape',
]:
    print(f'  {key}: {meta.get(key)}')

# Check notebook file
nb_path = meta['code_file']
if os.path.isfile(nb_path):
    size_kb = os.path.getsize(nb_path) / 1024
    print(f'\n=== Notebook ===')
    print(f'  Path: {nb_path}')
    print(f'  Size: {size_kb:.1f} KB')
    print(f'  Under 1MB: {size_kb < 1024}')

    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    n_cells = len(nb.get('cells', []))
    print(f'  Cells: {n_cells}')
    cell_ids = [cell.get('id') for cell in nb.get('cells', [])]

    # Check dataset references
    full_src = ''.join([''.join(c.get('source', [])) for c in nb['cells']])

    checks = [
        ('v17 kernel identity',
         meta.get('id') == 'bingdongni/arc3-codegen-v17'
         and meta.get('title') == 'arc3-codegen-v17'),
        ('Python notebook kernel',
         meta.get('language') == 'python'
         and meta.get('kernel_type') == 'notebook'),
        ('Private kernel', meta.get('is_private') is True),
        ('GPU enabled', meta.get('enable_gpu') is True),
        ('TPU disabled', meta.get('enable_tpu') is False),
        ('Wheelhouse dataset',
         'driessmit1/arc3-vllm-h100-wheelhouse-v3' in meta.get('dataset_sources', [])
         and "WHEELHOUSE_OWNER = 'driessmit1'" in full_src
         and "WHEELHOUSE_SLUG = 'arc3-vllm-h100-wheelhouse-v3'" in full_src),
        ('Model dataset',
         'cmechevalier/face-of-agi-qwen36-35b-fp8-weights' in meta.get('dataset_sources', [])
         and "MODEL_OWNER = 'cmechevalier'" in full_src
         and "MODEL_SLUG = 'face-of-agi-qwen36-35b-fp8-weights'" in full_src),
        ('Served model name', 'vrfai/Qwen3.6-27B-FP8' in full_src),
        ('Required tool calls', 'payload["tool_choice"] = "required"' in full_src),
        ('Bounded primary model output', 'ARC_MAX_OUTPUT_TOKENS", "4096"' in full_src),
        ('One-shot length continuation',
         'ARC_LENGTH_CONTINUATION", "true"' in full_src
         and 'ARC_LENGTH_CONTINUATION_MAX_TOKENS", "1536"' in full_src
         and 'ARC_LENGTH_CONTINUATION_TIMEOUT", "35"' in full_src
         and 'enable_thinking=False' in full_src
         and 'generation.finish_reason == "length"' in full_src),
        ('Behavior telemetry default',
         'ARC_BEHAVIOR_TELEMETRY", "true"' in full_src
         and '"ARC_BEHAVIOR_TELEMETRY"' in full_src),
        ('Actionful replay re-plan disabled by default',
         'ARC_ACTIONFUL_REPLAY_REPLAN", "false"' in full_src
         and '"ARC_ACTIONFUL_REPLAY_REPLAN"' in full_src),
        ('Optional LLM seed unset by default',
         'ARC_LLM_SEED", ""' in full_src
         and '"ARC_LLM_SEED"' in full_src),
        ('Executable world model defaults',
         'ARC_EXECUTABLE_WORLD_MODEL", "true"' in full_src
         and 'ARC_SEMANTIC_OUTCOME_MEMORY", "true"' in full_src
         and 'ARC_EWM_HARD_BLOCK", "false"' in full_src
         and 'ARC_BOUNDARY_STATE_SYNC", "true"' in full_src
         and 'ARC_TYPED_WORLD_MODEL", "true"' in full_src
         and 'ARC_CHECKPOINT_EXECUTION", "true"' in full_src
         and 'ARC_ACTION_CALL_LIMIT", "16"' in full_src
         and 'ARC_TOOL_ACTION_LIMIT", "32"' in full_src
         and 'ARC_REQUEST_VISIBLE_HISTORY", "true"' in full_src
         and 'ARC_CONTINUATION_CHECKPOINT", "true"' in full_src
         and 'ARC_STRICT_TOOL_RECOVERY", "true"' in full_src
         and 'ARC_EWM_TRANSITION_LIMIT", "256"' in full_src
         and 'ARC_EWM_SEQUENCE_LIMIT", "128"' in full_src),
        ('Correct request-side reasoning key',
         'primary_assistant_message["reasoning"]' in full_src
         and full_src.count('assistant_message["reasoning"] = response_reasoning') >= 3
         and 'assistant_message = {"role": "assistant", "content": None}' in full_src
         and 'assistant_message["reasoning_content"]' not in full_src),
        ('Typed generation boundary',
         'class LLMGenerationResult' in full_src
         and 'finish_reason' in full_src
         and 'completion_tokens' in full_src),
        ('Explicit thinking preservation',
         '"preserve_thinking": True' in full_src
         and 'enable_thinking=True' in full_src),
        ('Structured required-tool smoke test',
         "'tool_choice': 'required'" in full_src
         and "'name': 'python'" in full_src
         and 'VLLM STRUCTURED TOOL SMOKE TEST PASSED' in full_src
         and 'smoke_tool_calls' in full_src
         and "smoke_tree = ast.parse(smoke_code, mode='exec')" in full_src
         and "{'__builtins__': {'print': print}}" in full_src
         and "if smoke_output != '4':" in full_src),
        ('Bounded request timeout', 'ARC_LLM_REQUEST_TIMEOUT", "120"' in full_src),
        ('Tufa active context', 'ARC_CONTEXT_WINDOW", "32768"' in full_src),
        ('Parallel games', 'ARC_CONCURRENCY", "16"' in full_src),
        ('Global runtime budget', 'ARC_TOTAL_RUNTIME_SECONDS", "30600"' in full_src),
        ('Bounded finalization grace',
         'ARC_FINALIZATION_GRACE_SECONDS", "900"' in full_src
         and '_submission_finalization_deadline(' in full_src
         and 'hard_deadline=finalization_deadline' in full_src),
        ('Notebook-wide deadline', 'ARC_NOTEBOOK_STARTED_MONOTONIC' in full_src),
        ('Wave-budgeted game timeout', '_effective_game_timeout(' in full_src
         and 'ARC_GAME_TIMEOUT", "2700"' in full_src),
        ('Native tool history', 'ARC_NATIVE_TOOL_HISTORY", "true"' in full_src
         and '"role": "tool"' in full_src),
        ('Inspection policy switch', 'ARC_ALLOW_INSPECTION", "true"' in full_src),
        ('Reasoning history switch', 'ARC_PRESERVE_REASONING_HISTORY", "true"' in full_src
         and '_trim_request_messages(' in full_src),
        ('Exact action history', 'ARC_EXACT_RUNTIME_HISTORY", "true"' in full_src
         and '_sync_runtime_history(' in full_src),
        ('Tufa persistent world model', 'ARC_TUFA_WORLD_MODEL", "true"' in full_src
         and 'ARC_TYPED_WORLD_MODEL", "true"' in full_src
         and '_extract_scientist_note_from_code' in full_src
         and '_summarize_step_sequence' in full_src),
        ('Structured comment memory', 'ARC_CODE_COMMENT_MEMORY", "true"' in full_src),
        ('Content-free memory telemetry',
         'ARC_MEMORY_TELEMETRY", "true"' in full_src
         and 'memory_hash=' in full_src),
        ('Exact Tufa segmentation',
         'ARC_TUFA_EXACT_SEGMENTATION", "true"' in full_src
         and '_tufa_segment_layer' in full_src
         and '_legacy_segment_layer' in full_src),
        ('Persistent failed-code evidence',
         'ARC_PERSISTENT_CODE_EVIDENCE", "true"' in full_src
         and 'ARC_PERSISTENT_EVIDENCE_MAX", "256"' in full_src
         and '_failed_code_evidence' in full_src),
        ('Tufa history trimming', 'ARC_TUFA_HISTORY_TRIM", "true"' in full_src
         and '_persistent_history_messages' in full_src),
        ('Terminal callback guard', 'ARC_TERMINAL_CALLBACK_GUARD", "true"' in full_src
         and '_terminal_action_stop_detail' in full_src),
        ('Abort on LLM transport error', 'ARC_ABORT_ON_LLM_ERROR", "true"' in full_src
         and 'LLMGenerationError' in full_src),
        ('Action result metadata', 'ARC_ACTION_RESULT_METADATA", "true"' in full_src
         and 'time_remaining_seconds' in full_src),
        ('Strict MOUSE contract',
         'MOUSE requires both integer row and col' in full_src
         and 'x/y are not supported' in full_src
         and 'MOUSE row/col out of bounds' in full_src),
        ('Four-times grid image', 'MULTIMODAL_UPSCALE", "4"' in full_src),
        ('Competition SDK mode', 'OPERATION_MODE"] = "competition"' in full_src
         and "arc-agi==0.9.8" in full_src
         and 'OperationMode.COMPETITION' in full_src),
        ('RTX Pro 6000 GPU', meta.get('machine_shape') == 'NvidiaRtxPro6000'),
        ('Notebook RTX Pro 6000 metadata',
         nb.get('metadata', {}).get('accelerator') == 'NvidiaRtxPro6000'),
        ('Notebook cell IDs',
         all(isinstance(cell_id, str) and cell_id for cell_id in cell_ids)
         and len(set(cell_ids)) == len(cell_ids)),
        ('Strict RTX Pro 6000 runtime guard',
         "expected_patterns = ('rtx pro 6000',)" in full_src
         and "compute_capabilities == ['12.0']" in full_src),
        ('Pinned vLLM runtime versions',
         'assert vllm.__version__ == "0.19.0"' in full_src
         and 'assert torch.__version__ == "2.10.0+cu128"' in full_src
         and 'assert torch.version.cuda == "12.8"' in full_src
         and 'assert flashinfer.__version__ == "0.6.6"' in full_src),
        ('Exact vLLM server contract',
         "'--enable-auto-tool-choice'" in full_src
         and "'--tool-call-parser', 'qwen3_coder'" in full_src
         and "'--generation-config', 'vllm'" in full_src
         and "'--reasoning-parser', 'qwen3'" in full_src
         and "'--enable-prefix-caching'" in full_src
         and "'--max-model-len', str(VLLM_MAX_MODEL_LEN)" in full_src
         and "model_rows = models.get('data')" in full_src
         and "row.get('max_model_len') == VLLM_MAX_MODEL_LEN" in full_src),
        ('Strict FlashInfer CUBIN preflight',
         'assert flashinfer_cubin.__version__ ==' in full_src
         and '0.6.6' in full_src
         and '36508dfc792eb5ecfb15d2c140a7702812e1fa1ab0fb03929b2ed55e3e8191f3' in full_src
         and '267661457' in full_src
         and 'cubins = flashinfer_cubin.list_cubins()' in full_src
         and 'assert len(cubins) == 9734' in full_src
         and '1104639896' in full_src
         and 'Using TRITON Fp8 MoE backend' in full_src
         and 'Using FLASH_ATTN attention backend' in full_src
         and 'Using Triton/FLA GDN prefill kernel' in full_src
         and 'no kernel image is available for execution on the device' in full_src
         and 'missingjitcacheerror' in full_src
         and "any('sm120'" not in full_src
         and 'cubin_found = False' not in full_src),
        ('Internet disabled', not meta.get('enable_internet', True)),
        ('No model_sources', len(meta.get('model_sources', [])) == 0),
        ('Exact dataset sources', set(meta.get('dataset_sources', [])) == EXPECTED_DATASET_SOURCES),
        ('Exact competition source', meta.get('competition_sources') == ['arc-prize-2026-arc-agi-3']),
        ('No kernel sources', meta.get('kernel_sources') == []),
        ('No random action fallback', '_fallback_action_in_sandbox' not in full_src),
        ('No standalone gameplay fallback',
         '_run_standalone_test' not in full_src
         and 'standalone/test mode' not in full_src),
        ('Missing model and SDK fail closed',
         'No supported Qwen model found under /kaggle/input' in full_src
         and 'elif KAGGLE:\n    raise RuntimeError("No supported Qwen model' in full_src
         and 'ARC-AGI SDK is required; refusing to run a synthetic fallback' in full_src
         and 'LLM model not available; vLLM setup or model discovery failed' in full_src),
        ('Strict Kaggle runtime detection',
         "os.path.exists('/kaggle')" not in full_src
         and full_src.count("os.name == 'posix' and os.path.isdir('/kaggle')") == 5),
        ('Strict competition rerun parser',
         '_competition_rerun_requested()' in full_src
         and 'Unrecognized KAGGLE_IS_COMPETITION_RERUN' in full_src),
        ('Competition output signature wait',
         '_wait_for_submission_file(' in full_src
         and '_submission_file_signature(' in full_src
         and 'stable valid parquet' in full_src
         and 'timeout_s=60.0' in full_src),
        ('Competition parquet schema validation',
         '_validate_submission_file(' in full_src
         and 'row_id' in full_src
         and 'end_of_game must be boolean' in full_src
         and 'score must contain only finite values' in full_src),
        ('Explicit competition output path',
         'os.environ["ARC_OUTPUT_PATH"] = OUTPUT_PATH' in full_src),
        ('Actual starter placeholder rejection',
         _placeholder_validator_rejects_actual_starter_row()),
        ('Complete run required',
         "raise RuntimeError('Agent run discovered no environments')" in full_src
         and 'Agent run did not finish every environment cleanly' in full_src),
        ('Expected notebook cell order', _cell_order_is_expected(nb)),
        ('Notebook code cells compile', _code_cells_compile(nb)),
        ('Notebook has no execution residue', _notebook_is_clean(nb)),
        ('Embedded agent exactly matches source', _embedded_agent_matches_current_source(nb)),
        ('Embedded source SHA matches', _embedded_source_hash_matches(nb)),
        ('Guarded byte-exact main entrypoint',
         'not _env_flag("ARC_NOTEBOOK_EMBEDDED", False)' in full_src
         and '_os.environ["ARC_NOTEBOOK_EMBEDDED"] = "true"' in full_src
         and 'agent_code.replace(' not in Path('generate_notebook.py').read_text(encoding='utf-8')),
        ('Hard notebook size limit',
         'raise RuntimeError(f"Notebook exceeds 1MB limit' in Path('generate_notebook.py').read_text(encoding='utf-8')),
    ]

    print('\n=== Checks ===')
    for name, ok in checks:
        status = 'OK' if ok else 'WARN'
        print(f'  [{status}] {name}')
    failed = [name for name, ok in checks if not ok]
    if size_kb >= 1024:
        failed.append('Notebook under 1MB')
    if failed:
        raise SystemExit('Packaging checks failed: ' + ', '.join(failed))
else:
    raise SystemExit(f'ERROR: Notebook file not found: {nb_path}')

print('\n=== Packaging Check Complete ===')

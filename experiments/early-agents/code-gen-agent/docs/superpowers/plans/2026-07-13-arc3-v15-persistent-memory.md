# ARC3 v15 Persistent Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore Tufa's complete step-summary and persistent world-model loop while preserving v14's proven required-tool protocol and reducing timeout, sandbox, and runtime-budget failures.

**Architecture:** Keep `code_gen_agent.py` as the runtime owner because the existing notebook embeds that module verbatim. Port Tufa's semantic-memory, deterministic-summary, history-trimming, terminal, and request-failure semantics into that module behind independent environment flags. Preserve the Python tool schema and carry structured scientist notes in the leading Python comment block so the qwen3_coder protocol remains unchanged.

**Tech Stack:** Python 3.12/3.13, vLLM OpenAI-compatible HTTP API, Qwen3.6-35B-FP8, ARC-AGI SDK 0.9.8, subprocess sandbox, unittest-style assertions in `test_v3.py`, Jupyter notebook JSON generation.

---

The project directory is not a Git repository, so task checkpoints use focused test runs instead of commits.

### Task 1: Add Tufa Scientist-Note Parsing Tests

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing parser tests**

Add imports for `_extract_scientist_note_from_code`, `_extract_scientist_note`, and `_empty_world_model`, then add tests equivalent to:

```python
def test_scientist_note_is_extracted_only_from_leading_comments():
    code = """# World model: movable blue object\n# Plan: test LEFT once\nprint('Plan: not memory')\naction(['LEFT'])"""
    note = _extract_scientist_note_from_code(code)
    assert note["world_model"] == "movable blue object"
    assert note["current_plan"] == "test LEFT once"


def test_partial_world_model_update_preserves_unmentioned_fields():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._summarized_knowledge["goal_model"] = "reach target"
    agent._update_summarized_knowledge({"current_plan": "probe RIGHT"})
    assert agent._summarized_knowledge["goal_model"] == "reach target"
    assert agent._summarized_knowledge["current_plan"] == "probe RIGHT"
```

- [x] **Step 2: Run focused tests and verify RED**

Run:

```powershell
python -m pytest test_v3.py -k "scientist_note or partial_world_model" -q
```

Expected: collection or import failure because the new helpers do not exist.

- [x] **Step 3: Port the minimal Tufa parser and bounded updater**

Add the Tufa field schema and parser helpers to `code_gen_agent.py`:

```python
WORLD_MODEL_FIELDS = (
    "world_model", "goal_model", "action_model", "recent_findings",
    "open_questions", "current_plan", "cross_level_notes",
)


def _empty_world_model() -> dict[str, str]:
    return {field: "" for field in WORLD_MODEL_FIELDS}


def _extract_scientist_note_from_code(code: str) -> dict[str, str]:
    comment_lines = []
    started = False
    for raw_line in str(code or "").splitlines():
        stripped = raw_line.lstrip()
        if not started and not stripped:
            continue
        if stripped.startswith("#"):
            started = True
            comment_lines.append(stripped[1:].lstrip())
            continue
        break
    return _extract_scientist_note("\n".join(comment_lines))
```

Implement `_update_summarized_knowledge` so only non-empty known fields replace prior values, with per-field and total bounds.

- [x] **Step 4: Run focused tests and verify GREEN**

Run the same `pytest -k` command. Expected: PASS.

### Task 2: Port Deterministic Step Summaries And Boundary Reset

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing summary tests**

Cover a batched action sequence and boundary clearing:

```python
def test_step_summary_counts_exact_actions_and_boundary_flags():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    summary = agent._summarize_step_sequence([{
        "executed": True,
        "action_num": 4,
        "level": 2,
        "executed_count": 3,
        "executed_actions": ["LEFT", "RIGHT", "SPACE"],
        "level_completed": True,
        "board_changed": True,
    }])
    assert summary["start_action_num"] == 2
    assert summary["end_action_num"] == 4
    assert summary["executed_count"] == 3
    assert summary["level_transition"] is True


def test_level_transition_clears_level_memory_but_preserves_cross_level_notes():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"))
    agent._summarized_knowledge.update({
        "world_model": "level-local",
        "current_plan": "local plan",
        "cross_level_notes": "SPACE confirms selections",
    })
    agent._last_step_summary = {"level_transition": True}
    agent._update_summarized_knowledge_from_step_summary()
    assert agent._summarized_knowledge["world_model"] == ""
    assert agent._summarized_knowledge["current_plan"] == ""
    assert agent._summarized_knowledge["cross_level_notes"] == "SPACE confirms selections"
```

- [x] **Step 2: Verify RED**

Run:

```powershell
python -m pytest test_v3.py -k "step_summary or level_transition_clears" -q
```

- [x] **Step 3: Port Tufa summary methods**

Implement `_summarize_step_sequence`, `_describe_last_outcome`, `_update_summarized_knowledge_from_step_summary`, and `_summarized_knowledge_lines` with Tufa-compatible field names and exact executed counts.

- [x] **Step 4: Verify GREEN**

Run the focused tests.

### Task 3: Integrate Comment Memory And Summary Into Analyze/Prompt

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing integration tests**

Test that a structured comment is stored before code execution and appears in the next top-level user prompt, while the model-facing prompt omits the game ID.

```python
def test_comment_memory_persists_across_analyze_calls_without_game_id_prompt():
    agent = CodeGenAgent(llm_config=LLMConfig(mode="vllm"), max_tool_steps=1)
    agent.game_id = "public-looking-id"
    requests = []
    responses = iter([
        ("", [{"id": "a", "type": "function", "name": "python", "arguments": {
            "code": "# World model: blue moves left\n# Plan: continue left\naction(['LEFT'])"
        }}], ""),
        ("", [{"id": "b", "type": "function", "name": "python", "arguments": {
            "code": "action(['LEFT'])"
        }}], ""),
    ])
    agent.llm.generate = lambda messages, **kwargs: requests.append(json.loads(json.dumps(messages))) or next(responses)
    step_env = lambda args: {"executed": True, "action_num": 1, "level": 1, "grid": [[0]]}
    agent.analyze(valid_actions=["ACTION3"], current_grid=[[0]], step_env=step_env)
    agent.analyze(valid_actions=["ACTION3"], current_grid=[[0]], step_env=step_env)
    latest_user = [m for m in requests[-1] if m.get("role") == "user"][-1]
    rendered = json.dumps(latest_user)
    assert "blue moves left" in rendered
    assert "public-looking-id" not in rendered
```

- [x] **Step 2: Verify RED**

Run the focused test.

- [x] **Step 3: Integrate behind flags**

In `analyze`, parse leading comments immediately after `_clean_python_code` and before `_run_python_tool` when both `ARC_TUFA_WORLD_MODEL` and `ARC_CODE_COMMENT_MEMORY` are enabled. Parse assistant content through the same Tufa updater when content exists. Replace `_build_user_message`'s legacy game-type hints with Tufa summary lines and deterministic previous-step text. Do not put `self.game_id` in model-facing text.

- [x] **Step 4: Verify GREEN and existing protocol tests**

Run:

```powershell
python -m pytest test_v3.py -k "comment_memory or native_tool_history or persisted_native_history" -q
```

### Task 4: Fix Terminal Callback Semantics And Metrics

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing terminal tests**

Add a model snippet that calls `action()` twice after the first call completes a level. Assert the host callback is invoked once, the second sandbox result has `executed=False` and `executed_count=0`, and agent total actions is one.

- [x] **Step 2: Verify RED**

Run:

```powershell
python -m pytest test_v3.py -k "terminal_followup" -q
```

- [x] **Step 3: Port Tufa's terminal payload**

Add `_terminal_action_stop_detail`. In `_handle_action`, replace the cached successful payload path with a fresh compact terminal payload containing zero execution, empty valid actions, `stopped_early=True`, `stop_reason=previous_<reason>`, and `stop_detail`.

- [x] **Step 4: Verify GREEN and action-count tests**

Run:

```powershell
python -m pytest test_v3.py -k "terminal_followup or confirmed_action or action_batch" -q
```

### Task 5: Make Runtime Action Metadata Match The Prompt

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing metadata tests**

Assert successful `GameSession.step_env` payloads and `_compact_action_result` include `reward`, `state`, `action_name`, `action_data`, `run_elapsed_seconds`, and `time_remaining_seconds`.

- [x] **Step 2: Verify RED**

Run focused metadata tests.

- [x] **Step 3: Add truthful metadata**

Capture previous levels before `env.step`, compute a non-negative level delta reward, serialize the engine state name, preserve action identity/data, and include session timing. Port Tufa's compact payload inclusion rules. Keep all values JSON-safe and bounded.

- [x] **Step 4: Verify GREEN**

Run focused metadata and sandbox state tests.

### Task 6: Abort Cleanly On LLM Transport Failure

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing timeout-history test**

Simulate a typed timeout on the first LLM request. Assert only one request occurs, `retryable_failure=True`, and `_history_messages` remains equal to its previous valid value.

- [x] **Step 2: Verify RED**

Run:

```powershell
python -m pytest test_v3.py -k "llm_timeout_aborts" -q
```

- [x] **Step 3: Implement typed failure semantics**

Add:

```python
class LLMGenerationError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable
```

Raise it from vLLM generation after the existing duplicate-system normalization attempt. In `analyze`, catch it around `llm.generate`, restore previous history, and return a retryable result without appending fake assistant/user messages. Gate this with `ARC_ABORT_ON_LLM_ERROR`.

- [x] **Step 4: Verify GREEN and no-random-fallback tests**

Run focused timeout and fallback tests.

### Task 7: Add Host Syntax Validation And Sandbox Diagnostics

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing syntax test**

Return malformed generated code followed by corrected code. Assert the first native tool result reports `Python syntax error`, no subprocess action occurs, and the second tool call can act.

- [x] **Step 2: Verify RED**

Run the focused test.

- [x] **Step 3: Compile before sandbox launch**

After cleaning code, call `compile(code, "<python_tool>", "exec")`. On `SyntaxError`, append a native tool result with the sanitized error and continue the tool loop. Add a stable SHA-1 code hash and normalized exception type to debug telemetry for actual sandbox failures.

- [x] **Step 4: Verify GREEN**

Run syntax, empty-arguments, and sandbox tests.

### Task 8: Port Tufa Context And Persistent-History Trimming

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Write failing tool-aware trimming tests**

Assert token estimation includes the tool definition and `tool_choice`, retains complete assistant/tool pairs, starts persisted history on a user message, and respects a 32768 context with a 4096 reply reserve and safety margin.

- [x] **Step 2: Verify RED**

Run context-related tests.

- [x] **Step 3: Port trimming functions**

Add tool-aware request estimation, oldest-history-block deletion, recent assistant-turn retention, and context-overflow forced reduction. Preserve the current system message at index zero. Gate the new persistent-history behavior with `ARC_TUFA_HISTORY_TRIM`.

- [x] **Step 4: Verify GREEN**

Run all history/context tests.

### Task 9: Apply Resource And Runtime Defaults

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`
- Modify: `generate_notebook.py`
- Modify: `check_packaging.py`

- [x] **Step 1: Write failing defaults and image tests**

Assert `LLMConfig` defaults to context 32768 and output 4096, `GAME_TIMEOUT` is 2700, `TOTAL_RUNTIME_SECONDS` is 30600, and a 64x64 grid rendered at configured 4x produces a 256x256 PNG.

- [x] **Step 2: Verify RED**

Run defaults/image tests.

- [x] **Step 3: Update runtime configuration**

Use `MULTIMODAL_UPSCALE` in `_build_user_message` instead of hard-coded 16. Set notebook defaults to 4/32768/4096/2700/30600 while keeping vLLM server `--max-model-len 65536`, request timeout 120, sandbox timeout 30, tool steps 12, and concurrency 16.

- [x] **Step 4: Update packaging assertions and verify GREEN**

Make `check_packaging.py` require the new values and feature flags. Run focused tests.

### Task 10: Preserve ACTION7 And Remove Model-Facing Game Identity

**Files:**
- Modify: `test_v3.py`
- Modify: `code_gen_agent.py`

- [x] **Step 1: Add explicit generalization tests**

Assert `normalize_valid_actions([7]) == ["ACTION7"]`, `to_model_action("ACTION7") == "ACTION7"`, sandbox normalization accepts it, and no current user prompt contains `agent.game_id`.

- [x] **Step 2: Verify current behavior and RED only for prompt identity**

Run focused tests.

- [x] **Step 3: Keep generic action behavior and remove identity text**

Do not add a game-specific ACTION7 branch. Remove game ID only from model-facing prompts; retain it in logs and metrics.

- [x] **Step 4: Verify GREEN**

Run action mapping and prompt tests.

### Task 11: Add Deterministic End-To-End WIN Test

**Files:**
- Modify: `test_v3.py`

- [x] **Step 1: Build a minimal fake environment**

Create a fake SDK-compatible environment whose first LEFT action returns `GameState.WIN`. Drive it through `CodeGenAgent.analyze`, the real subprocess sandbox callback, and `GameSession` state handling.

- [x] **Step 2: Verify the complete path**

Assert exactly one environment step, `run_complete=True`, session status `win`, matching confirmed action metrics, and no terminal duplicate.

- [x] **Step 3: Run the focused end-to-end test**

Expected: PASS after Tasks 1-10.

### Post-Implementation Review Hardening

- [x] Preserve the complete requested-action list when a terminal prefix stops a batch.
- [x] Distinguish `action()` call count from confirmed environment-action count in tool feedback.
- [x] Recover once from explicit vLLM context-length rejection by dropping complete old history blocks.
- [x] Make generated notebooks fail visibly on zero environments, incomplete runs, or worker errors.
- [x] Validate one real local ARC SDK environment action through `GameSession.step_env`.

### Task 12: Full Local Verification And Notebook Regeneration

**Files:**
- Modify: `arc3-codegen-v3.ipynb` by running the generator
- Verify: all project files

- [x] **Step 1: Run the complete test suite**

```powershell
python test_v3.py
python test_sandbox_local.py
```

Expected: every listed test passes with no traceback.

- [x] **Step 2: Regenerate the notebook**

```powershell
python generate_notebook.py
```

Expected: valid `arc3-codegen-v3.ipynb` with v15 code and metadata.

- [x] **Step 3: Run packaging validation**

```powershell
python check_packaging.py
```

Expected: every check reports OK and notebook size is below 1 MB.

- [x] **Step 4: Compile and scan artifacts**

Run:

```powershell
python -m py_compile code_gen_agent.py generate_notebook.py test_v3.py check_packaging.py
rg -n "0a0ad940|271a04aa|1944f8ab|random action|placeholder" code_gen_agent.py generate_notebook.py
```

Expected: compilation succeeds; no public game ID or random-action fallback appears in production files.

- [x] **Step 5: Review size, GPU, and runtime metadata**

Confirm `kernel-metadata.json` keeps `machine_shape=NvidiaRtxPro6000`, notebook metadata keeps `accelerator=NvidiaRtxPro6000`, internet is disabled, datasets are unchanged, and the notebook-wide deadline starts before vLLM setup.

### Task 13: Verification-Before-Upload Review

**Files:**
- Verify: `v15_design.md`
- Verify: `docs/superpowers/plans/2026-07-13-arc3-v15-persistent-memory.md`
- Verify: production and generated artifacts

- [x] **Step 1: Re-run the hidden-set generalization checklist**

Confirm every behavior depends only on observations, transitions, valid actions, level/score state, and time. Reject any game ID, public coordinate, public action sequence, or per-game threshold.

- [x] **Step 2: Re-run all verification commands from a fresh process**

Do not rely on earlier output.

- [x] **Step 3: Decide whether a Kaggle upload is justified**

Upload only if all local gates pass and the remaining evidence gaps require the RTX Pro 6000 model runtime. Do not submit to the competition. The Kaggle validation must measure tool-call rate, timeout rate, sandbox error classes, action-count consistency, world-model presence/reset, WIN count, level/action efficiency, and projected hidden-set wall time.

# ARC3 CodeGen v16 Root-Cause Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a locally verified v16 candidate that closes every root cause found in the v15 Kaggle run while remaining game-independent, bounded to the Kaggle runtime, and safe to package without submitting to the competition.

**Architecture:** Keep the single required Python tool and Tufa-derived loop. Add a typed vLLM response boundary, one bounded non-thinking continuation after an explicit length stop, an exact sandbox/runtime contract, faithful Tufa segmentation, conservative per-state code evidence, and fail-closed competition output validation. Every new behavior is independently controlled by an environment flag.

**Tech Stack:** Python 3.12, standard library subprocess sandbox, ARC SDK 0.9.8, arcengine 0.9.3, vLLM 0.19 OpenAI-compatible API, Qwen3.6 chat template, pandas/parquet, nbformat-compatible JSON.

---

## File Map

- Modify `code_gen_agent.py`: generation result, continuation orchestration, prompt/schema, sandbox contract, action validation, segmentation, evidence map, telemetry, rerun and submission helpers.
- Modify `test_v3.py`: all unit, protocol, integration, regression, and feature-flag tests.
- Modify `generate_notebook.py`: v16 resource values, rerun parsing, output validation, embedded version strings, notebook metadata.
- Modify `check_packaging.py`: semantic v16 checks and actual placeholder detection.
- Modify `kernel-metadata.json`: v16 identity while retaining the proven RTX Pro 6000 machine shape and attached data.
- Regenerate `arc3-codegen-v3.ipynb`: generated artifact only after source and tests pass.
- Keep `docs/superpowers/specs/2026-07-13-arc3-v16-root-cause-hardening-design.md` as the behavioral source of truth.

This directory is not a Git repository. Do not initialize one implicitly. The
usual commit checkpoints are replaced by test, compile, generated-artifact,
and SHA-256 checkpoints after each task.

### Task 1: Typed Generation Result And 4,608-Token Primary Request

**Files:**
- Modify: `code_gen_agent.py:1100-1611`
- Test: `test_v3.py:70-108`
- Test: `test_v3.py:482-550`

- [x] **Step 1: Write failing tests for the response type and resource limit**

Add imports for `LLMGenerationResult` and tests with a mocked `urlopen` response:

```python
def test_v16_primary_output_budget_and_prompt_discipline():
    assert LLMConfig().max_output_tokens == 4608
    assert MAX_OUTPUT_TOKENS == 4608
    assert "complete Python tool call immediately" in SYSTEM_PROMPT
    assert "fixed reasoning length" not in SYSTEM_PROMPT


def test_vllm_result_preserves_finish_reason_usage_and_reasoning():
    body = {
        "choices": [{
            "finish_reason": "length",
            "message": {"content": None, "reasoning_content": "full plan"},
        }],
        "usage": {"prompt_tokens": 123, "completion_tokens": 4608},
    }
    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def read(self):
            return json.dumps(body).encode()
    llm = LLMInterface(LLMConfig(mode="vllm"))
    with patch("urllib.request.urlopen", return_value=FakeResponse()):
        result = llm.generate_vllm(
            [{"role": "user", "content": "state"}],
            tools=[PYTHON_TOOL_DEFINITION],
            max_tokens=4608,
        )
    assert isinstance(result, LLMGenerationResult)
    assert result.finish_reason == "length"
    assert result.reasoning_content == "full plan"
    assert result.prompt_tokens == 123
    assert result.completion_tokens == 4608
```

- [x] **Step 2: Run the focused tests and verify they fail**

Run with the bundled Python 3.12 test environment:

```powershell
$env:PYTHONPATH="$env:TEMP\arc3-testdeps-098"
& 'C:\Users\29051\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' test_v3.py
```

Expected: the new response type is missing and the default remains 4,096.

- [x] **Step 3: Implement the typed boundary and resource value**

Add this result type near `LLMConfig`:

```python
@dataclass
class LLMGenerationResult:
    content: str = ""
    tool_calls: List[dict] = field(default_factory=list)
    reasoning_content: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0
```

Make both vLLM and transformers paths return this type. Change all tuple
unpacking sites to named fields. Set `LLMConfig.max_output_tokens`,
`MAX_OUTPUT_TOKENS`, and the notebook default to 4,608. Pass both
`enable_thinking` and `preserve_thinking` explicitly in request chat-template
kwargs.

Add exactly this game-independent prompt sentence to the tool-session rules:

```python
"Use reasoning efficiently. Once you have enough evidence for the next "
"inspection or action, emit the complete Python tool call immediately; an "
"unclosed tool call at the response limit cannot be executed."
```

- [x] **Step 4: Run focused and full baseline tests**

Expected: response tests pass and all pre-v16 tests remain green after their
assertions are updated to named fields.

- [x] **Step 5: Record the checkpoint**

Run `python -m py_compile code_gen_agent.py test_v3.py` under Python 3.12 and
record `Get-FileHash code_gen_agent.py,test_v3.py -Algorithm SHA256` in the work
log.

### Task 2: One-Shot Non-Thinking Length Continuation

**Files:**
- Modify: `code_gen_agent.py:1418-1611`
- Modify: `code_gen_agent.py:2440-2844`
- Test: `test_v3.py:482-610`

- [x] **Step 1: Write failing protocol tests**

Use a sequence-model fake that returns a primary length result and a second
tool result:

```python
def test_length_stop_invokes_one_non_thinking_tool_continuation():
    primary = LLMGenerationResult(
        reasoning_content="inspect objects then act",
        finish_reason="length",
        completion_tokens=4608,
    )
    continued = LLMGenerationResult(
        tool_calls=[{"id": "c2", "type": "function", "name": "python",
                     "arguments": {"code": "action(['RIGHT'])"}}],
        finish_reason="tool_calls",
        completion_tokens=80,
    )
    llm = SequenceLLM([primary, continued])
    agent = make_agent(llm, max_tool_steps=1)
    result = agent.analyze(valid_actions=["ACTION4"], current_grid=[[0]],
                           step_env=confirmed_step)
    assert result.step_executed
    assert llm.calls[0]["max_tokens"] == 4608
    assert llm.calls[0]["enable_thinking"] is True
    assert llm.calls[1]["max_tokens"] == 2048
    assert llm.calls[1]["enable_thinking"] is False
    assert llm.calls[1]["request_timeout"] <= 75
    assert len(llm.calls) == 2


def test_empty_reasoning_length_stop_still_continues_once():
    primary = LLMGenerationResult(finish_reason="length")
    continued = tool_result("action(['RIGHT'])")
    llm = SequenceLLM([primary, continued])
    run_one_turn(llm)
    assert len(llm.calls) == 2
    assert not any(m.get("role") == "assistant" for m in llm.calls[1]["messages"][-1:])


def test_normal_tool_call_never_invokes_continuation():
    llm = SequenceLLM([tool_result("action(['RIGHT'])")])
    run_one_turn(llm)
    assert len(llm.calls) == 1


def test_failed_continuation_is_finite_and_restores_history():
    primary = LLMGenerationResult(reasoning_content="plan", finish_reason="length")
    second = LLMGenerationResult(finish_reason="length")
    agent, llm = make_history_agent([primary, second])
    before = list(agent._history_messages)
    result = run_agent(agent)
    assert result.retryable_failure
    assert agent._history_messages == before
    assert len(llm.calls) == 2
```

- [x] **Step 2: Run tests and verify the primary result currently falls into the generic no-tool path**

Expected: no second request is made and the length result is treated as a
thinking-only response.

- [x] **Step 3: Implement continuation orchestration in `analyze()`**

Add a private helper that receives the original messages and primary result,
uses a copied transient message list, and calls `LLMInterface.generate` once
with `enable_thinking=False`, `max_tokens=2048`, and the bounded timeout.

The helper must:

```python
if primary.reasoning_content:
    transient.append({
        "role": "assistant",
        "content": None,
        "reasoning_content": primary.reasoning_content,
    })
transient.append({
    "role": "user",
    "content": (
        "Continue from the existing analysis without re-analyzing or explaining. "
        "Emit exactly one complete python tool call now."
    ),
})
```

It accepts only a response containing parsed tool calls. Combine the primary
reasoning with the continuation tool result without mutating persistent
messages with the synthetic user turn. Raise `LLMGenerationError` on a second
length stop, timeout, or missing tool call.

- [x] **Step 4: Add continuation telemetry and test exact log markers**

Log one line each for eligibility, request start, and result using only lengths,
token counts, finish reasons, and elapsed seconds. Never log reasoning text.

- [x] **Step 5: Run all generation, history, timeout, and context-budget tests**

Expected: native user/assistant/tool blocks remain valid and the continuation
cannot recur.

### Task 3: Exact Python Runtime Contract

**Files:**
- Modify: `code_gen_agent.py:541-817`
- Modify: `code_gen_agent.py:1058-1074`
- Modify: `code_gen_agent.py:1840-1954`
- Test: `test_v3.py:109-480`

- [x] **Step 1: Write failing sandbox contract tests**

```python
def test_sandbox_predefines_result_and_truthful_initial_action_fields():
    state = one_frame_state(last_action=None, last_action_result={})
    result = run_sandboxed_python(
        "print(result is None, last_action_frame is None, "
        "hasattr(current_frame, 'valid_actions'))",
        initial_state=state,
    )
    assert result.success
    assert result.output.strip() == "True True False"


def test_runtime_objects_match_documented_attribute_contract():
    result = run_sandboxed_python(
        "print(history[-1].action, last_transition.before_frame.step, "
        "last_transition.after_frame.step, valid_actions)",
        initial_state=two_frame_state(),
    )
    assert result.success
    assert "RIGHT" in result.output
```

Add schema assertions for the full variable descriptions and
`additionalProperties is False`.

- [x] **Step 2: Run tests and verify `result` is undefined and initial `last_action_frame` is incorrect**

- [x] **Step 3: Align bootstrap globals, schema, and prompt**

Initialize `result=None` in `runtime_globals`; set `last_action_frame` only when
`last_action` is present; keep `valid_actions` global; retain object-only
history and transition access. Replace the short tool description with the
same contract stated in the system prompt.

- [x] **Step 4: Add negative tests for misleading aliases**

Assert that `current_frame.valid_actions`, `current_frame.last_action_result`,
and `history[-1]['action']` fail with native, understandable Python errors. Do
not add aliases that make these invalid expressions work.

- [x] **Step 5: Run sandbox, schema, native-history, and end-to-end tests**

Expected: no regression in callback refresh or protocol pairing.

### Task 4: Strict MOUSE And Confirmed-Action Semantics

**Files:**
- Modify: `code_gen_agent.py:665-732`
- Modify: `code_gen_agent.py:2992-3013`
- Modify: `code_gen_agent.py:3368-3632`
- Test: `test_v3.py:1083-1545`

- [x] **Step 1: Write table-driven failing action-validation tests**

```python
def test_invalid_mouse_never_reaches_sdk():
    invalid_actions = [
        {"action": "MOUSE"},
        {"action": "MOUSE", "row": 2},
        {"action": "MOUSE", "col": 3},
        {"action": "MOUSE", "row": 2.5, "col": 3},
        {"action": "MOUSE", "row": True, "col": 3},
        {"action": "MOUSE", "x": 3, "y": 2},
        {"action": "MOUSE", "row": -1, "col": 3},
        {"action": "MOUSE", "row": 64, "col": 3},
    ]
    for bad in invalid_actions:
        env = CountingEnv()
        session = make_session(env, shape=(64, 64), valid=[6])
        result = session.step_env({"actions": [bad]})
        assert not result["executed"]
        assert result["executed_count"] == 0
        assert env.step_calls == []


def test_none_sdk_result_is_not_a_confirmed_action():
    env = NoneReturningEnv()
    session = make_session(env, valid=[4])
    result = session.step_env({"actions": [{"action": "RIGHT"}]})
    assert not result["executed"]
    assert session.action_count == 0
```

- [x] **Step 2: Verify current code converts x/y, clamps coordinates, and increments on `None`**

- [x] **Step 3: Implement validation at sandbox and GameSession boundaries**

Reject missing fields, bools, non-integers, legacy keys, and out-of-frame
coordinates before `env.step`. Convert validated `(row, col)` to SDK `(y, x)`
exactly once. Reject coordinate keys for non-MOUSE actions. Increment action
count only after a non-`None` frame returns.

- [x] **Step 4: Add a valid MOUSE round-trip test**

Assert `row=7, col=11` reaches the SDK as `y=7, x=11` and returns to model
metadata as `row=7, col=11`.

- [x] **Step 5: Run every GameSession, batch, terminal, metrics, and WIN test**

Expected: confirmed action metrics equal non-`None` SDK transitions only.

### Task 5: Faithful Tufa Segmentation With Additive Geometry

**Files:**
- Modify: `code_gen_agent.py:146-376`
- Test: `test_v3.py:32-69`

- [x] **Step 1: Add exact expected fixtures before implementation**

Cover a most-common-color component, touching components, equal translated
shapes, a ring enclosing two nested colors, a diagonal non-adjacency case, and
a component larger than 80 pixels.

```python
def test_segmentation_includes_background_and_uses_complete_shape_hash():
    grid = [[0] * 12 for _ in range(12)]
    grid[1][1] = grid[1][2] = 1
    grid[8][8] = grid[8][9] = 1
    seg = segment_layer(grid)
    assert {n["color"] for n in seg["nodes"]} == {"W", "w"}
    ones = [n for n in seg["nodes"] if n["color"] == "w"]
    assert len(ones) == 2
    assert ones[0]["hash"] == ones[1]["hash"]


def test_segmentation_adjacency_is_exact_shared_edge():
    grid = [[1, 0, 2]]
    seg = segment_layer(grid)
    assert seg["adjacency_list"] == [[0, 1], [1, 2]]
    assert [0, 2] not in seg["adjacency_list"]
```

- [x] **Step 2: Run fixtures and verify the legacy approximation fails**

- [x] **Step 3: Port Tufa `segmentation.py` as one self-contained source block**

Copy the complete standard-library implementation, retaining its stable IDs,
hash, contour, adjacency, and complement flood-fill containment. Add `bbox`
and integer `center` only after the core node list is constructed.

- [x] **Step 4: Add core-equivalence tests against deterministic fixtures**

Compare node `id/color/hash/pixels/boundary/children` and adjacency exactly;
separately assert `bbox/center` without including them in the core comparison.

- [x] **Step 5: Test the exact/legacy feature switch and sandbox embedding**

Expected: exact is default; disabling `ARC_TUFA_EXACT_SEGMENTATION` returns the
legacy output for ablation.

### Task 6: Persistent Code Evidence And Memory Telemetry

**Files:**
- Modify: `code_gen_agent.py:2116-2240`
- Modify: `code_gen_agent.py:2250-2320`
- Modify: `code_gen_agent.py:2680-2825`
- Test: `test_v3.py:117-304`
- Test: `test_v3.py:877-1082`

- [x] **Step 1: Write failing cross-analyze evidence tests**

```python
def test_identical_failed_code_is_blocked_across_analyze_calls():
    llm = RepeatingLLM("raise ValueError('same')")
    agent = make_agent(llm, max_tool_steps=1)
    first = run_same_state(agent)
    sandbox_count = agent._total_sandbox_calls
    second = run_same_state(agent)
    assert first.retryable_failure and second.retryable_failure
    assert agent._total_sandbox_calls == sandbox_count
    assert "already ran in the identical state" in llm.last_tool_result


def test_state_change_allows_same_code_again():
    agent = evidence_agent("print('inspect')")
    run_state(agent, [[0]])
    before = agent._total_sandbox_calls
    run_state(agent, [[1]])
    assert agent._total_sandbox_calls == before + 1


def test_confirmed_action_code_is_never_blacklisted_for_unchanged_grid():
    agent = evidence_agent("action(['SPACE'])", confirmed=True, same_grid=True)
    run_same_state(agent)
    before = agent._total_sandbox_calls
    run_same_state(agent)
    assert agent._total_sandbox_calls == before + 1
```

- [x] **Step 2: Verify the current per-call counter cannot block the second analyze call**

- [x] **Step 3: Implement the bounded evidence map**

Use an `OrderedDict` of at most 256 entries per agent. Hash canonical JSON of
current grid, level, valid actions, action count, and compact last outcome.
Pair it with SHA-1 of cleaned code. Record only zero-confirmed-action or error
outcomes. Reset the map in `reset_game`.

- [x] **Step 4: Add memory telemetry without content logging**

Log `fields`, per-field normalized lengths, note hash, and reset reason. Test
with a captured logger that secret note text is absent while its field name,
length, and hash are present.

- [x] **Step 5: Run memory, stall, inspection, history, and isolation tests**

Expected: distinct evidence remains allowed and no state transfers between
game agents.

### Task 7: Fail-Closed Rerun And Submission Validation

**Files:**
- Modify: `code_gen_agent.py:1987-2016`
- Modify: `code_gen_agent.py:3810-4185`
- Modify: `generate_notebook.py:431-723`
- Modify: `check_packaging.py:1-115`
- Test: `test_v3.py:976-1033`

- [x] **Step 1: Write truthy-parser and parquet-validator tests**

```python
def test_rerun_truthy_values():
    for value in ("true", "TRUE", "1", "yes", "on"):
        with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": value}):
            assert _competition_rerun_requested()


def test_unknown_nonempty_rerun_value_fails_closed():
    with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": "maybe"}):
        try:
            _competition_rerun_requested()
        except RuntimeError as exc:
            assert "unrecognized" in str(exc).lower()
        else:
            raise AssertionError("unknown rerun value was accepted")


def test_actual_placeholder_signature_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.parquet"
        write_submission(path, [["1_0", "1", True, 1]])
        try:
            _validate_submission_file(path)
        except RuntimeError as exc:
            assert "placeholder" in str(exc).lower()
        else:
            raise AssertionError("known placeholder submission was accepted")
```

Add a positive changed-file case and a bounded polling test using an injected
clock/sleep or zero polling interval.

- [x] **Step 2: Run tests and demonstrate exact-`true` and old-placeholder gaps**

- [x] **Step 3: Implement shared rerun, signature, wait, and validation helpers**

The validator requires official columns, non-empty rows, non-null game IDs, a
new or changed signature, and rejection of the exact placeholder row. It does
not require 135 rows or name hidden games.

- [x] **Step 4: Use helpers in both `_run_with_sdk` and the notebook run cell**

Capture the pre-run signature, close the scorecard, wait no more than 60 seconds
and never beyond the notebook deadline, then validate. Ordinary commit mode
continues to write the known placeholder and clearly labels it offline.

- [x] **Step 5: Replace packaging source-string sentinels with semantic checks**

Parse `kernel-metadata.json` and notebook JSON. Inspect embedded environment
values and execute the placeholder validator test rather than searching for
the obsolete word `placeholder` only.

### Task 8: v16 Notebook And Metadata Packaging

**Files:**
- Modify: `generate_notebook.py`
- Modify: `kernel-metadata.json`
- Modify: `check_packaging.py`
- Generate: `arc3-codegen-v3.ipynb`

- [x] **Step 1: Add failing packaging assertions for v16 identity and resources**

Require:

```python
metadata["id"] == "bingdongni/arc3-codegen-v16"
metadata["title"] == "arc3-codegen-v16"
metadata["machine_shape"] == "NvidiaRtxPro6000"
metadata["enable_internet"] is False
"ARC_MAX_OUTPUT_TOKENS\", \"4608" in embedded_source
"ARC_LENGTH_CONTINUATION_MAX_TOKENS\", \"2048" in embedded_source
```

- [x] **Step 2: Update source version strings and metadata only after logic tests pass**

Keep the existing wheelhouse, model dataset, competition source, served model
name, vLLM launch flags, FlashInfer CUBIN preflight, 65,536 server context,
32,768 active context, concurrency 16, and 30,600-second notebook deadline.

- [x] **Step 3: Regenerate the notebook**

Run:

```powershell
& 'C:\Users\29051\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' generate_notebook.py
```

Expected: seven cells, valid JSON, v16 strings, and size below 1 MB.

- [x] **Step 4: Compile every source cell that is syntactically standalone**

Use a structured notebook reader. Skip shell/magic setup cells explicitly;
compile the embedded agent and run cell with filenames containing cell IDs.

- [x] **Step 5: Run `check_packaging.py` and inspect the complete report**

Expected: every check is `[OK]`, including machine shape, offline mode, dataset
sources, FlashInfer preflight, strict output values, feature flags, no fallback,
real placeholder rejection, and complete-run requirements.

### Task 9: Final Verification And Upload Decision Gate

**Files:**
- Verify all modified and generated files
- Do not upload or submit in this task

- [x] **Step 1: Run all tests in a fresh Python 3.12 process**

Expected: every existing and new test passes with ARC SDK 0.9.8 and arcengine
0.9.3 available from the isolated test dependency directory.

- [x] **Step 2: Run compile and packaging checks independently**

```powershell
& 'C:\Users\29051\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m py_compile code_gen_agent.py generate_notebook.py check_packaging.py test_v3.py
& 'C:\Users\29051\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' check_packaging.py
```

- [x] **Step 3: Run deterministic end-to-end fake games**

Exercise valid movement, valid MOUSE, terminal level completion, GAME_OVER
reset, WIN, batched terminal stopping, a length continuation, and a rejected
repeated error through the real sandbox callback and `GameSession` path.

- [x] **Step 4: Perform static generalization and safety scans**

Search production source and notebook for public game IDs, fixed action
sequences, fixed gameplay coordinates, random-action fallback, internet URLs,
unbounded retries, 8,192 output requests, obsolete v15 identity, and any
unclassified exception swallowing. Review every match manually.

- [x] **Step 5: Recalculate the runtime envelope**

Verify nine 2,700-second waves at concurrency 16 remain below 30,600 seconds.
Use v15 latency data to confirm 4,608 primary requests project below 120 seconds
and reject any later resource change that invalidates that evidence.

- [x] **Step 6: Review the complete diff and test evidence**

Because no Git repository exists, compare current source to the saved v15
notebook/source hashes and inspect all changed regions directly. Confirm every
change maps to one approved design requirement and no unrelated refactor was
introduced.

- [x] **Step 7: Make a separate go/no-go decision**

Only if Tasks 1-9 pass with no unresolved P0/P1 issue may one v16 Kaggle upload
be proposed. Do not execute `kaggle kernels push` and do not submit to the
competition without a separate explicit decision after presenting the final
evidence.

### Task 10: Remove Production Test Fallbacks And Close The Release Gate

**Files:**
- Modify: `code_gen_agent.py:4472-4521`
- Delete from: `code_gen_agent.py:4871-4941`
- Modify: `generate_notebook.py:522-593`
- Modify: `check_packaging.py:52-159`
- Test: `test_v3.py`

- [x] **Step 1: Write fail-closed runner tests**

Add tests that replace `_run_with_sdk` and the legacy standalone entry point
with sentinels. A failed `llm.load()` must raise `RuntimeError` before either
sentinel is reached. With a ready LLM but unavailable `arc_agi`/`arcengine`,
`run_games()` must raise `RuntimeError` instead of returning a synthetic run.

- [x] **Step 2: Verify the tests fail against the legacy paths**

Run:

```powershell
python test_v3.py
```

Expected before implementation: the missing-model case reaches the SDK runner
and the missing-SDK case returns the standalone sentinel.

- [x] **Step 3: Delete the standalone production path**

Make `run_games()` raise immediately when model loading fails or SDK imports
fail, then call `_run_with_sdk()` as the only valid execution path. Delete
`_run_standalone_test()` and its fixed grid, coordinates, and actions. Keep
unit tests on `run_sandboxed_python()` as the only local sandbox harness.

- [x] **Step 4: Make notebook model discovery fail closed**

Accept only model directories whose `config.json` reports one of the supported
Qwen model types. On Kaggle, raise `RuntimeError` if no supported model directory
is found; do not advertise stub mode.

- [x] **Step 5: Strengthen semantic packaging checks**

Require request history to use `reasoning`, reject request-side
`reasoning_content`, require the SDK/model fail-closed messages, and reject any
embedded `_run_standalone_test` path. Run the checker only against a freshly
regenerated notebook.

- [x] **Step 6: Execute the complete release verification**

Regenerate the notebook; run all 88+ tests, `py_compile`, standalone-cell
compilation, packaging validation, static generalization scans, runtime-budget
calculation, and SHA-256 recording. Any unresolved P0/P1 finding is a no-go.

Final local evidence on 2026-07-14: 92/92 tests passed; the independent
sandbox, security, and lifecycle matrix passed; all four Python sources and
all seven notebook code cells compiled; every packaging check was `[OK]`; the
embedded agent matched the current source exactly; and one real ARC SDK 0.9.8
environment action was confirmed through `GameSession.step_env`.

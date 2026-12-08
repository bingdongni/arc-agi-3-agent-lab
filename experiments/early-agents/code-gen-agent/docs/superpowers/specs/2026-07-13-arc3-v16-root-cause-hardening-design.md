# ARC3 CodeGen v16 Root-Cause Hardening Design

Date: 2026-07-13
Status: Local implementation and verification complete; Kaggle GPU validation pending

## Objective

Produce one evidence-driven v16 candidate that removes the known v15 failure
modes without adding game-specific rules, guessed actions, public-game
coordinates, or an expensive independent reflection stage. The candidate must
remain within Kaggle's nine-hour limit and must not be uploaded until every
local correctness and packaging gate in this document passes.

This design cannot guarantee a leaderboard medal on an unseen stochastic
evaluation. Its purpose is to maximize the justified probability of a strong
hidden-set result while making every remaining uncertainty explicit.

## Non-Goals

- Do not add public-game strategies, action sequences, object names, or IDs.
- Do not add random, heuristic, or round-robin action fallbacks.
- Do not add a separate long reflection request, candidate arbiter, or model.
- Do not globally disable ACTION7.
- Do not hide runtime errors behind permissive object aliases or guessed data.
- Do not submit to the competition as part of the v16 implementation cycle.

## Evidence Baseline

The design is based on the complete v15 Kaggle logs, the official vLLM 0.19
tool-calling documentation, the Qwen3.6 README and chat template, ARC SDK 0.9.8,
Tufa's released inference source, and the released third-place candidate.

Observed v15 behavior:

- 25 games completed, with zero full wins and seven completed levels.
- 2,315 LLM calls; 2,305 returned successfully.
- 414 responses ended at exactly 4,096 completion tokens with
  `finish_reason=length` and no parsed tool call.
- A 4,096-token truncated request averaged 82.92 seconds, with P95 97.06
  seconds and a maximum of 103.78 seconds.
- There were 1,842 sandbox executions, 47 runtime errors, 30 host-detected
  Python syntax errors, and 525 successful zero-action executions in the
  model debug log.
- The repeated runtime errors matched concrete contract mismatches:
  `HistoryEntryView` subscript access, attributes incorrectly read from
  `current_frame`, and an undefined top-level `result` variable.
- Invalid MOUSE payloads reached the SDK and caused `KeyError: 'x'` and a
  `None` step result.
- Identical failed or zero-action code repeated across separate `analyze()`
  calls because the existing stall counter was local to one call.
- The v15 segmentation implementation excluded the most common color and used
  approximate adjacency, truncated hashes, and approximate containment while
  the prompt claimed exact Tufa semantics.

Output-limit evidence:

- Projecting v15's measured 4,096-token latency to 4,608 tokens gives a mean
  of about 93.3 seconds, P95 about 109.2 seconds, and a maximum about 116.8
  seconds. None of the 414 measured traces project past 120 seconds.
- The same projection reaches at least ten 120-second timeouts at 4,864 and at
  least twenty-five at 5,120.
- In v14, the successful tool calls that naturally closed after 4,096 tokens
  ended at 4,387, 4,418, and 4,506 tokens. A 4,608 limit covers all three;
  4,352 does not.

Therefore v16 uses 4,608 primary completion tokens. This is a bounded,
evidence-supported increase, not a general invitation to extend reasoning.

## Architecture

v16 keeps the existing single Python tool and the Tufa-derived
observe-plan-code-act loop. It hardens five boundaries:

1. LLM response boundary: preserve finish reason and complete long reasoning
   with one bounded non-thinking tool-closure request.
2. Python runtime boundary: make the tool schema, prompt, sandbox globals, and
   host payload describe the same object contract.
3. Visual structure boundary: replace approximate segmentation semantics with
   Tufa's exact game-independent implementation.
4. Progress boundary: persist evidence that exact code has already failed in
   an identical environment state.
5. Competition boundary: fail closed if rerun detection, scorecard closure, or
   gateway-generated submission output is not trustworthy.

Each component is independently switchable for ablation and rollback.

## Generation Result Contract

The vLLM client returns a typed result containing:

- `content`
- parsed `tool_calls`
- full `reasoning_content`
- `finish_reason`
- prompt and completion token usage
- elapsed request time

The analyzer must not infer truncation from empty content or token count. Only
the explicit `finish_reason == "length"` condition selects the continuation
path.

Add one concise, game-independent output-discipline instruction to the system
prompt: use reasoning efficiently; once enough evidence exists for the next
inspection or action, emit the complete Python tool call immediately because
an unclosed call at the response limit cannot be executed. Do not prescribe a
fixed reasoning length and do not force an unsupported action.

The OpenAI-compatible response is read from `reasoning_content`, but assistant
messages sent back to vLLM use the request-side key `reasoning`. vLLM 0.19's
input parser reads `message.get("reasoning")` before mapping it to its internal
reasoning field. Sending request history as `reasoning_content` would silently
discard the preserved chain of thought.

## Bounded Length-Continuation Protocol

### Primary request

- `tool_choice="required"`
- `max_tokens=4608`
- request timeout: 120 seconds
- `chat_template_kwargs={"enable_thinking": true,
  "preserve_thinking": true}`
- one Python function schema

When the response includes a parsed tool call, it follows the normal execution
path regardless of content or reasoning text.

### Continuation eligibility

Run a continuation only when all of these are true:

- `finish_reason` is exactly `length`;
- no parsed tool call exists;
- the continuation feature is enabled;
- the session and notebook deadlines leave enough time for one request.

### Continuation request

Build a transient continuation context from the same trimmed request:

1. When `reasoning_content` is non-empty, append an assistant message
   containing the complete returned reasoning and no fabricated content. When
   it is empty, do not fabricate an assistant message; continue directly from
   the original request context.
2. Append one short user instruction to continue from the preserved reasoning,
   avoid re-analysis or explanation, and emit exactly one Python tool call.
3. Send the same Python schema with `tool_choice="required"`,
   `enable_thinking=false`, `preserve_thinking=true`, `max_tokens=2048`, and a
   timeout no greater than 75 seconds or the remaining session time.

There is at most one continuation. A second length stop, timeout, transport
error, or malformed result ends the analyzer call as a retryable failure. It
does not trigger an 8,192-token request, a guessed action, or an unbounded
retry.

On successful continuation, collapse the transient exchange into one logical
assistant tool-call message for persistent history. Attach the original full
response reasoning under the request-side `reasoning` key and pair it with the
native tool result.
Do not persist the synthetic continuation instruction. On failure, restore the
previous valid persistent history.

Telemetry records primary and continuation finish reasons, token counts,
elapsed times, continuation eligibility, and final outcome without logging
the reasoning text itself.

## Python Tool And Runtime Contract

The Python tool schema and system prompt must explicitly and consistently say:

- `current_frame` exposes only `.ascii`, `.step`, `.level`, `.shape`, and
  `.segmentation`.
- `history` is a list of objects; each entry exposes `.action` and `.frame` and
  is not subscriptable.
- `transitions` contains objects with `.action`, `.before_frame`,
  `.after_frame`, `.frame`, and `.result`.
- `valid_actions` is a global list, not a frame attribute.
- `previous_frame`, `last_transition`, `last_action`, `last_action_frame`, and
  `last_action_result` have the exact Tufa semantics.
- `result` exists at sandbox start and is initialized to `None`.

The tool schema remains a single required string field named `code`. It adds
`additionalProperties=false` and a full runtime description. It does not add
nested memory or action arguments that could destabilize the proven parser
contract.

`last_action_frame` is `None` before any real action. It becomes the current
post-action frame only when a real action exists. No compatibility attribute is
added to `FrameView` for fields that belong in globals or action results.

## Strict Action Validation

Action normalization is deterministic and fails before calling the SDK:

- Input must be a non-empty string, action object, or list of strings/objects.
- Every object must contain a non-empty action name.
- The resolved engine action must be present in the current advertised action
  set, except for the runner-controlled RESET path.
- MOUSE requires both `row` and `col`.
- MOUSE `row` and `col` must be integers, excluding booleans.
- Coordinates must fall inside the current frame shape.
- Legacy `x` and `y` fields are rejected.
- Missing or invalid coordinates are never guessed, defaulted, or clamped.
- Non-MOUSE actions do not silently retain coordinate fields.

An invalid action returns a native tool error containing the violated contract
and executes zero environment actions. `GameSession.action_count` increments
only after a non-`None` SDK frame confirms the step.

## Exact Tufa Segmentation

Port Tufa's self-contained segmentation implementation as one unit:

- segment every color, including the most common color;
- 4-connected same-color components;
- stable top-left component ordering;
- complete translation-invariant color-and-shape hash;
- exact shared-edge adjacency;
- complement flood-fill containment with the innermost parent;
- Moore-neighbor outer contour and corner reduction.

The v15 `bbox` and `center` fields may remain as additive derived fields because
they are game-independent and useful for code generation. They must not alter
component IDs, hashes, adjacency, containment, or boundary semantics. The
prompt must distinguish these extensions from the Tufa core fields.

The exact and legacy implementations remain selectable during v16 ablation.
The production default is exact segmentation.

## Persistent Evidence Guard

Each per-game agent owns a bounded evidence map keyed by:

`(state_fingerprint, cleaned_code_hash)`

The state fingerprint is a canonical hash of the current grid, current level,
current valid-action set, action count, and the compact last-action outcome. It
does not contain the game ID or any public-game feature.

Record an entry only when executing the exact code produced zero confirmed
environment actions or returned a syntax/runtime/tool error. Store only a
compact outcome signature and counters.

If the same cleaned code is proposed again under the identical state
fingerprint, do not spawn another sandbox. Return a native tool result stating
that this exact code and state already produced the recorded outcome and must
be revised.

Do not block code that previously executed a confirmed action, even if the
visible grid did not change. Do not block reuse after any state-fingerprint
change. This preserves games with hidden counters, repeated key presses, or
time-dependent transitions.

The evidence map is reset for every new game and bounded to 256 entries.

## Structured Memory Telemetry

Retain the v15 leading-comment scientist note and Tufa step summary. Do not add
a separate reflection request.

Add privacy-preserving telemetry for:

- whether a leading note was detected;
- which labeled fields were present;
- normalized length of each updated field;
- a note hash;
- level-transition, GAME_OVER, WIN, and new-game clearing events.

Do not log the note contents. Missing fields continue to preserve prior values,
and cross-level notes survive level transitions while level-local hypotheses
are cleared.

## Competition And Submission Safety

Use one explicit truthy parser for rerun flags. Accept case-insensitive
`true`, `1`, `yes`, and `on`; treat empty or missing as false. Reject an
unrecognized non-empty value instead of silently entering offline mode.

In competition mode:

- require `OperationMode.COMPETITION`;
- require the gateway readiness probe to succeed;
- record the pre-run submission file signature if one exists;
- require scorecard close to succeed;
- poll for at most 60 seconds, additionally bounded by the notebook deadline,
  for `/kaggle/working/submission.parquet` to be created or changed after
  scorecard close;
- parse the parquet with a structured reader;
- require the official columns `row_id`, `game_id`, `end_of_game`, and `score`;
- require at least one row and non-null game IDs;
- reject the exact known placeholder signature
  `('1_0', '1', true, 1)`;
- require a newly created file or a post-run signature change.

Do not hard-code the hidden game count or game IDs in submission validation.
The gateway remains the only producer of competition scores.

Kaggle CLI 2.2.2 reads `machine_shape` from `kernel-metadata.json`; therefore
the metadata must keep `machine_shape: NvidiaRtxPro6000`. The generated
notebook also keeps its RTX Pro 6000 accelerator metadata and the runtime
`nvidia-smi` name/count assertion. An unknown legacy `accelerator` field is not
added to kernel metadata.

## Time Budget

Keep these hard limits:

- vLLM server maximum model length: 65,536.
- active analyzer context: 32,768.
- primary output: 4,608.
- continuation output: 2,048.
- primary request timeout: 120 seconds.
- continuation request timeout: at most 75 seconds.
- Python sandbox timeout: 30 seconds.
- tool steps per analyzer call: 12.
- per-game timeout: 2,700 seconds.
- game concurrency: 16.
- notebook deadline: 30,600 seconds from notebook start.

For 135 games, 16 workers require at most nine 45-minute waves: six hours and
45 minutes. The notebook deadline still leaves setup, request-tail, scorecard,
output validation, and teardown margin. The continuation does not change this
upper bound because it remains inside both the per-game and notebook deadlines.

## Feature Flags

All new behavior defaults on and can be disabled independently:

- `ARC_LENGTH_CONTINUATION`
- `ARC_STRICT_RUNTIME_CONTRACT`
- `ARC_TUFA_EXACT_SEGMENTATION`
- `ARC_PERSISTENT_CODE_EVIDENCE`
- `ARC_MEMORY_TELEMETRY`
- `ARC_STRICT_SUBMISSION_VALIDATION`

Resource values remain separately configurable:

- `ARC_MAX_OUTPUT_TOKENS=4608`
- `ARC_LENGTH_CONTINUATION_MAX_TOKENS=2048`
- `ARC_LENGTH_CONTINUATION_TIMEOUT=75`

Disabling a component restores the v15 behavior for that boundary without
changing unrelated components.

## Hidden-Set Generalization Review

Every new decision depends only on game-independent interfaces or observed
runtime state:

- explicit API finish reason;
- model reasoning and tool-call protocol;
- frame pixels, component topology, action availability, transitions, and
  level/state metadata;
- exact repetition of code in an identical observed state;
- Kaggle/SDK runtime and file contracts.

No component uses a game ID, a public-game rule, a coordinate, a solution
sequence, or a public leaderboard outcome. Strict action validation and exact
segmentation reduce representational ambiguity for both public and hidden
games. The evidence guard is deliberately conservative so that repeated
actions with confirmed execution remain possible.

The 4,608-token choice is based on system-level latency and response closure,
not on game behavior. It therefore does not fit a public puzzle distribution.

## TDD Requirements

Tests must be added before the corresponding production change for:

1. Typed generation result preserves `finish_reason`, usage, and full
   `reasoning_content`.
2. A normal primary tool call never invokes continuation.
3. Only `finish_reason=length` plus no tool call invokes continuation, including
   the observed empty-reasoning edge case.
4. Continuation uses 2,048 tokens, non-thinking mode, required tools, and a
   bounded timeout.
5. Successful continuation collapses to a valid user/assistant/tool protocol
   block with request-side `reasoning` and no request-side
   `reasoning_content`.
6. Failed continuation restores previous persistent history and never retries
   a second time.
7. Request budgeting includes the 4,608-token reserve and tool schema.
8. The tool schema and prompt state the exact object contract.
9. The prompt contains the concise complete-tool-call discipline and does not
   require a blind action or a fixed reasoning length.
10. `result` exists and starts as `None`.
11. `last_action_frame` is `None` before the first real action.
12. History and transition objects expose the documented attributes.
13. MOUSE rejects missing, non-integer, legacy, and out-of-range coordinates
    before the SDK callback.
14. Valid MOUSE coordinates preserve row/column semantics through the SDK
    conversion.
15. A `None` SDK result does not increment confirmed action count.
16. Exact segmentation matches Tufa fixtures for all-color components, hashes,
    adjacency, nested containment, contours, and stable IDs.
17. `bbox` and `center` extensions do not change Tufa core output.
18. Identical zero-action or failed code is blocked in an identical state
    across separate `analyze()` calls.
19. State changes allow the same code again.
20. Confirmed-action code is never blocked solely because the grid is unchanged.
21. The evidence map is per-game and bounded.
22. Memory telemetry records metadata but not note contents.
23. Rerun values `true`, `1`, `yes`, and `on` select competition mode.
24. Empty rerun values select offline mode and unknown non-empty values fail
    closed.
25. Submission validation rejects the actual one-row placeholder and accepts a
    structurally valid changed gateway file.
26. Every new feature flag restores its documented v15 behavior.
27. A deterministic fake-model game reaches WIN through the real sandbox,
    callback, session, metrics, and scorecard-facing path.

All existing tests remain required. Tests that import the ARC SDK run under
Python 3.12 with the competition's `arc_agi==0.9.8` and `arcengine==0.9.3`
packages.

## Packaging And Static Gates

Before an upload candidate can be generated:

- all existing and new tests pass in fresh Python 3.12 processes;
- all source files compile;
- the notebook is regenerated from source;
- notebook JSON parses and embedded Python cells compile where applicable;
- the notebook is below 1 MB;
- packaging checks inspect semantic values rather than obsolete source-string
  sentinels;
- kernel metadata names v16, disables internet, attaches only the required
  datasets and competition, and selects `NvidiaRtxPro6000`;
- source contains no public game IDs, game-specific rules, fixed coordinates,
  random-action fallback, or hidden network dependency;
- a clean static review has no unresolved P0 or P1 finding.

## Kaggle Upload Go/No-Go Gates

Passing local tests is necessary but cannot prove model behavior on the RTX Pro
6000. One v16 upload may be considered only after all local gates pass and the
diff contains only the approved root-cause changes.

The uploaded commit run must then prove:

- RTX Pro 6000 is selected in metadata and runtime logs;
- FlashInfer 0.6.6 finds the sm_120 precompiled CUBIN and vLLM starts without
  CUDA, OOM, engine, or JIT failure;
- continuation attempts are finite and their success/latency is measured;
- normal completed responses retain near-perfect structured tool calls;
- known runtime-contract error classes fall to zero;
- invalid MOUSE payloads never reach the SDK;
- exact failed-code repetition is eliminated without blocking confirmed
  repeated actions;
- memory update/reset telemetry is present and bounded;
- at least one real public-suite run reaches WIN;
- level and action efficiency materially improve over v15;
- the projected 135-game wall time remains below the notebook deadline with
  teardown margin.

If any gate fails, v16 is not submitted to the competition. A failure must be
treated as new root-cause evidence, not covered by a fallback.

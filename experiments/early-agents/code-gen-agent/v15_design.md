# ARC3 CodeGen v15 Design

Date: 2026-07-13
Status: Implemented and locally verified; Kaggle runtime validation pending

## Objective

Build a faithful Tufa-derived agent that preserves the proven v14 required-tool
protocol while restoring Tufa's persistent step-summary and world-model loop.
The design must remain game-agnostic, avoid public-game rules or coordinates,
fit the Kaggle 9-hour limit, and keep every new behavior independently
switchable for ablation and rollback.

This design does not claim that a leaderboard medal can be guaranteed locally.
It defines the strongest evidence-based implementation and the gates that must
pass before another Kaggle upload or competition submission is considered.

## Evidence From v14

- 4061 LLM calls; 3624 successful responses.
- 3616/3624 successful responses contained a tool call (99.779%).
- 437 calls timed out at 120 seconds (10.761% of all calls).
- 120/3621 sandbox calls failed (3.31%). The retained logs do not contain the
  error strings for all failures, so their exact distribution is unknown.
- 2512 sandbox calls executed at least one real environment action.
- 9313 real `env.step` calls were made, but all 25 games timed out and no full
  run was won.
- Only 7/3624 successful responses exceeded 4096 output tokens; one reached the
  8192-token cap.
- Only 6/3624 successful responses exceeded 32000 input tokens. The v14 image
  scale was 16x, while Tufa's Kaggle configuration defaults to 4x.
- vLLM completed normally: no OOM, HTTP 500, CUDA failure, or engine ERROR.

## Tufa Mechanism To Port Faithfully

The following functions and behavior from Tufa are one coupled mechanism and
must be ported together rather than as isolated patches:

1. `_extract_labeled_blocks` and `_extract_scientist_note` parse these fields:
   world model, goal model, action model, recent findings, open questions,
   current plan, and cross-level notes.
2. `_summarize_step_sequence` records the exact executed action span, action
   names, level, level transition, board change, GAME_OVER, WIN, and stop reason.
3. `_describe_last_outcome` converts that deterministic summary into a compact
   next-turn reminder.
4. `_update_summarized_knowledge_from_step_summary` clears level-specific
   hypotheses at a level transition, GAME_OVER, or WIN while preserving
   cross-level notes.
5. `_summarized_knowledge_lines` reinjects the compact state after old chat
   history has been trimmed.
6. Tufa history trimming removes complete oldest user/assistant/tool blocks,
   includes the tool schema in the token estimate, and never leaves orphan tool
   results.
7. A request timeout aborts the analyzer turn as a retryable failure without
   inserting fake assistant text or follow-up prompts into persistent history.
8. Once an action reaches a terminal transition, later `action()` calls in the
   same Python snippet return `executed=false`, `executed_count=0`, and a clear
   stop detail.

## Required-Tool Compatibility Layer

Tufa updates its semantic memory from assistant content. Under v14's
`tool_choice="required"`, all 3624 successful responses had empty assistant
content, so that channel cannot be relied on.

The primary v15 memory channel will keep the already proven Python tool schema
unchanged. The generated `code` string will begin with an optional valid-Python
comment envelope:

```python
# World model: ...
# Goal model: ...
# Action model: ...
# Recent findings: ...
# Open questions: ...
# Plan: ...
# Cross-level notes: ...
```

The host will parse only the leading contiguous comment block before executing
the code, strip the comment marker, and feed the text through Tufa's scientist
note parser. This gives structured persistent memory without adding nested tool
arguments or changing the qwen3_coder parser contract that achieved 99.779%
tool-call reliability.

Rules:

- Missing comment fields never erase an existing field.
- Missing memory comments never block a valid action.
- Each stored field and the total note are bounded to prevent context growth.
- Tool-call markup and full-board dumps are not stored as memory.
- Assistant content is still parsed when present, matching Tufa, but it is not
  required for v15 correctness.
- Reasoning text is not used as an implicit code or memory fallback.
- Memory is reset for every new game. Nothing transfers between game IDs.

The alternative nested `memory_update` tool argument is intentionally deferred.
It changes the tool schema and cannot be validated against this model without a
scarce Kaggle GPU run. The comment envelope preserves the proven v14 protocol.

## Runtime-State Corrections

Port Tufa's compact action payload fields and make the prompt truthful:

- `executed`, `error`, `action_num`, `level`, `score`, `reward`, `state`
- `valid_actions`, `board_changed`, `done`, `level_completed`, `game_over`
- `run_complete`, `action_name`, `action_data`, `action_display`
- `requested_count`, `executed_count`, requested/executed action lists
- `stopped_early`, `stop_reason`, `stop_detail`
- `run_elapsed_seconds`, `time_remaining_seconds`

The current prompt advertises several of these fields while the current compact
payload omits them. v15 must make prompt, sandbox state, and host payload agree.

`ACTION7` remains available when the environment exposes it. It is an undo
operation in one public game but a valid mechanic in other games, so globally
filtering it would be an overfit and a hidden-set regression.

The model-facing prompt will no longer include the game ID. Game IDs remain in
logs only. This follows Tufa's no-training-game-information principle and
reduces the chance of game-name memorization.

## Failure Semantics

### LLM requests

- Introduce a typed generation failure result/exception.
- A timeout or transport error immediately ends the analyzer call as retryable.
- Preserve the previous valid history; do not append `(thinking)` or an empty
  response follow-up after a transport failure.
- Keep the existing one-time normalization for the specific duplicate-system
  request error.
- Record normalized error type, elapsed time, and call number in debug logs.

### Python sandbox

- Compile cleaned code on the host before spawning the sandbox.
- Return syntax errors through a native tool result so the model can repair
  them without breaking assistant/tool protocol pairs.
- Log a sanitized error type and code hash for every sandbox failure.
- Do not execute random or guessed actions after an error.
- Keep inspection calls allowed; a successful top-level analyze call still
  requires at least one confirmed real environment action.

### Terminal actions

- Cache terminal metadata, not the original successful payload.
- Any later `action()` call in the same snippet reports zero execution.
- Metrics count only confirmed `executed_count` values.
- Batches stop immediately at level completion, GAME_OVER, WIN, deadline,
  action limit, or invalid action.

## Context And Time Budget

Kaggle defaults for v15:

- vLLM server max model length: 65536 (unchanged).
- Active agent context window: 32768.
- Maximum output tokens: 4096.
- Request timeout: 120 seconds.
- Image upscale: 4x nearest-neighbor.
- Python timeout: 30 seconds.
- Tool steps per analyzer call: 12.
- Per-game timeout: 2700 seconds (Tufa's proven 45-minute setting).
- Game concurrency: 16.
- Notebook global deadline: 30600 seconds from notebook start, leaving at
  least 30 minutes before Kaggle's nominal 9-hour limit.

At 135 games and concurrency 16 there are 9 waves. A strict 45-minute game cap
has a worst-case game wall budget of 6 hours 45 minutes, leaving substantial
setup, queue, request-tail, scorecard-close, notebook-save, and teardown margin.

The request token estimate must include messages, tool schema, and tool choice.
Old history must be removed as complete protocol blocks. The compact persistent
world model and last-step summary are always reintroduced in the newest user
turn after trimming.

## Feature Flags

Every new component defaults on in v15 and can be disabled independently:

- `ARC_TUFA_WORLD_MODEL`
- `ARC_CODE_COMMENT_MEMORY`
- `ARC_TUFA_STEP_SUMMARY`
- `ARC_TUFA_HISTORY_TRIM`
- `ARC_TERMINAL_CALLBACK_GUARD`
- `ARC_ABORT_ON_LLM_ERROR`
- `ARC_ACTION_RESULT_METADATA`
- `MULTIMODAL_UPSCALE`

Existing flags for native tool history, reasoning history, inspection, exact
runtime history, and latency collection remain supported.

## Hidden-Set Generalization Review

Allowed signals:

- Current and recent frames, segmentation, observed transitions, valid actions,
  score/level changes, environment state, elapsed time, and remaining time.

Forbidden dependencies:

- Game IDs in model prompts.
- Public-game coordinates, action sequences, object names, answers, or rules.
- Per-game branches or thresholds.
- Random-action fallback.
- Globally disabling ACTION7 based on one public game's semantics.

All proposed behavior is invariant to game identity and applies to unseen games
through observed state transitions only.

## TDD And Verification Gates

Tests must be added before production changes for:

1. Scientist-note extraction from a leading Python comment envelope.
2. Partial memory updates preserving unchanged fields.
3. Level/GAME_OVER/WIN clearing level memory but preserving cross-level notes.
4. Exact deterministic step summaries for single and batched actions.
5. Terminal follow-up calls returning zero execution and zero metric count.
6. Prompt/runtime payload field agreement, including reward/state/timing.
7. LLM timeout aborting the analyzer turn without history pollution.
8. Host-side syntax validation returning a native tool error.
9. Context trimming with the tool schema and complete protocol pairs.
10. 4x image dimensions and config propagation.
11. 32768/4096/2700/30600 default budgets.
12. ACTION7 preservation when advertised by the environment.
13. Feature-flag rollback behavior.
14. A deterministic end-to-end fake-model game that reaches WIN through the
    real sandbox callback and GameSession path.
15. All existing `test_v3.py` tests and packaging checks.

Before a Kaggle upload:

- All tests pass in fresh local processes.
- `generate_notebook.py` regenerates a valid notebook under 1 MB.
- `check_packaging.py` validates GPU, datasets, offline mode, versions, runtime
  budgets, feature flags, and absence of fallback actions.
- Notebook JSON parses and all embedded Python cells compile where applicable.
- No production code contains public game IDs or game-specific rules.

After the first v15 Kaggle upload, but before any competition submission:

- Confirm RTX Pro 6000 in Kaggle metadata and runtime logs.
- Confirm FlashInfer CUBIN preflight and normal vLLM startup.
- Tool calls remain above 99% of successful responses.
- Timeout rate is materially below v14's 10.761%.
- Sandbox failures are fully classified and materially below v14's 3.31%.
- Confirmed action counts match real `env.step` counts.
- Persistent memory and step summaries are present and reset correctly.
- At least one run reaches WIN and aggregate level/action efficiency improves
  materially over v14 without any game-specific code.
- Projected hidden-set wall time stays below 9 hours with teardown margin.

No competition submission is authorized until these runtime gates are met.

## Post-Implementation Review Hardening

The final source review added four game-agnostic corrections before packaging:

- Batch results retain the complete requested-action list even when a terminal
  transition or error stops execution after a prefix of the batch.
- Python tool feedback reports `action()` call count separately from confirmed
  environment actions, so terminal no-op callbacks cannot be misread as steps.
- Explicit server-side context-length rejection drops complete old history
  blocks and retries, while ordinary transport failures still abort immediately.
- The generated notebook fails visibly on zero environments, incomplete game
  results, or worker errors instead of allowing an offline validation run to
  appear successful.

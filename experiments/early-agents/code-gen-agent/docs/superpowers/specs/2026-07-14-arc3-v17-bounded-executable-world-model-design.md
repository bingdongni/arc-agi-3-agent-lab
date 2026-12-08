# ARC3 CodeGen v17 Bounded Executable World Model Design

Date: 2026-07-14
Status: Approved for implementation

## Objective

Build the final locally verifiable Kaggle candidate by combining the proven
single-stage required-Python-tool architecture with a bounded executable world
model. The release must improve closed-loop action quality without adding a
second model, public-game knowledge, random actions, or an unbounded search
stage.

No unseen stochastic evaluation can be guaranteed to win a medal. The release
criterion is the strongest evidence-supported probability of hidden-set
generalization under the nine-hour Kaggle limit.

## Fixed Evidence

- v16 completed 6 levels with 6,659 confirmed environment actions; v15
  completed 7 levels with 4,502 actions.
- v16 action batches had p99 48 and maximum 126. Calls with at least 20 actions
  produced 43 percent of all v16 actions.
- Four zero-level games account for 2,272 more actions than v15, exceeding the
  entire global action increase.
- A hard four-action replay cap would truncate two of six observed v16 level
  transitions. Sixteen is the smallest replay threshold preserving all six.
- Raising the primary output limit from 4,096 to 4,608 did not reduce the
  truncation rate. Ninety-six 2,048-token continuations failed at the length
  limit and averaged 41.8 seconds.
- Automatic RESET leaves agent counters, level, and last-action metadata stale.
- Kaggle milestone solutions independently favor short plans, checkpointed
  execution, compact memory, and exact-state negative evidence.

## Non-Goals

- No game IDs, public coordinates, public action traces, or game-specific rules.
- No random, round-robin, or guessed-action fallback.
- No second LLM, reflection request, candidate generator, or arbiter.
- No exhaustive raw-frame search or research-scale multi-agent world model.
- No hard ban inferred from color, object class, approximate similarity, or one
  no-change observation.
- No submission to the competition during implementation or local validation.

## Architecture

### 1. Boundary-consistent runtime state

The session owns the authoritative frame, level, action count, valid actions,
and engine state. Every normal action, level transition, GAME_OVER, RESET, and
WIN atomically synchronizes those values into the per-game agent.

RESET is an explicit transition. The current `last_action_result` becomes the
RESET result and the previous terminal result is retained separately. The
sandbox and user prompt must report the same step, level, frame, and action.

Feature flag: `ARC_BOUNDARY_STATE_SYNC`, default true.

### 2. Typed persistent scientist memory

The model-authored compact memory has six fields:

- confirmed rules;
- hypotheses;
- disconfirmed hypotheses;
- current goal;
- current plan;
- cross-level notes.

Confirmed rules must cite observed transitions. Hypotheses remain explicitly
uncertain. Deterministic transition facts never depend solely on this free-form
memory.

On GAME_OVER, preserve confirmed rules, hypotheses, disconfirmed hypotheses,
and cross-level notes while clearing the current goal and plan. On a level
transition, preserve confirmed rules and cross-level notes while clearing the
other level-local fields. A new game clears everything.

Feature flag: `ARC_TYPED_WORLD_MODEL`, default true.

### 3. Exact visible-state signature

The deterministic state key is a SHA-1 hash of:

- the complete visible grid;
- the actual current level;
- the normalized valid-action set.

It excludes game ID, action number, elapsed time, model text, and public-game
features. Identical pixels are not assumed to imply identical latent state;
contradictory outcomes make an edge ambiguous rather than forcing a false rule.

### 4. Executable transition graph

Each observed real action creates a typed edge:

`pre_state + normalized_action -> post_state + outcome`

The outcome stores board change, valid-action change, level progress,
GAME_OVER, WIN, and a compact pixel-diff signature. Edge observations are
counted. An exact edge becomes a confirmed prediction only after at least two
consistent observations and no contradictory outcome.

Before a known edge is executed, the world model may predict its exact typed
outcome. After execution, the observation is compared with that prediction. A
mismatch marks the edge ambiguous and stops only the remaining plan tail. It
does not undo the real action, invent a replacement, or blacklist a broader
action class.

Feature flag: `ARC_EXECUTABLE_WORLD_MODEL`, default true.

### 5. Checkpointed plan executor

The prompt defaults to one to four actions when evidence is incomplete.
Runtime limits are independent of prompt compliance:

- at most 16 actions in one `action([...])` request;
- at most 32 confirmed actions in one Python tool execution;
- a request longer than 16 executes only its prefix and returns a normal
  checkpoint result with requested, executed, and deferred metadata;
- repeated `action()` calls may continue to 32 only because the sandbox receives
  refreshed state between calls;
- level progress, GAME_OVER, WIN, valid-action change, prediction mismatch,
  deadline, or action limit immediately stops the remaining plan.

Checkpointing is a normal yield, not an error. No deferred action is executed
automatically on a later turn.

Feature flags: `ARC_CHECKPOINT_EXECUTION`, `ARC_ACTION_CALL_LIMIT`, and
`ARC_TOOL_ACTION_LIMIT`; defaults true, 16, and 32.

### 6. Exact outcome ledger

The per-game ledger records exact visible pre-state, exact normalized executed
sequence, outcome, and count. It survives GAME_OVER/RESET and clears only for a
new game.

- One repeated terminal failure is strong prompt evidence but not a hard ban.
- Two identical terminal failures from the same exact visible state produce
  strong advisory evidence. Because visible state is not guaranteed to include
  latent counters or randomness, host-side blocking is disabled by default.
- Any observed level progress protects that exact state/sequence from a ban.
- Ordinary no-change actions are never hard-blocked.
- Similar objects, colors, coordinates, or code strings are advisory only.

Feature flags: `ARC_SEMANTIC_OUTCOME_MEMORY`, default true, and
`ARC_EWM_HARD_BLOCK`, default false. The latter retains the exact-prefix block
only as an explicit ablation mode.

### 7. Request-visible history

Context trimming occurs before each analyzer request. The persistent protocol
history is replaced by the exact complete user/assistant/tool suffix the model
actually saw, matching Tufa's request-visible history semantics. No orphan tool
messages are allowed.

Feature flag: `ARC_REQUEST_VISIBLE_HISTORY`, default true.

### 8. Strict tool recovery

Native structured tool calls remain primary. Recovery accepts only explicit
Qwen/Tufa function markup. Markdown fences, prose that resembles Python, and
bare code are never promoted to an environment-capable tool call.

Feature flag: `ARC_STRICT_TOOL_RECOVERY`, default true.

### 9. Bounded generation and continuation

- primary output: 4,096 tokens;
- primary request timeout: 120 seconds, bounded by session time;
- one continuation only after explicit `finish_reason=length` and no tool call;
- continuation output: 1,536 tokens;
- continuation timeout: 35 seconds;
- failed continuation preserves a bounded reasoning checkpoint for the next
  normal analyzer turn instead of discarding the whole observation;
- no recursive continuation and no fabricated action.

Feature flags: `ARC_LENGTH_CONTINUATION` and
`ARC_CONTINUATION_CHECKPOINT`, default true.

## Generalization Invariants

1. All learned facts are scoped to one game.
2. Negative evidence is scoped to an exact visible state and exact sequence;
   it remains advisory unless the separate hard-block ablation is enabled.
3. Partial observability creates ambiguity, never false deterministic certainty.
4. Model-authored memory is a proposal layer; raw transition facts are the
   authority.
5. Prediction mismatch stops action tails rather than selecting a fallback.
6. Every action remains validated against current SDK availability.
7. Every component is configurable and independently testable.

## Runtime Budget

Keep 16 concurrent games and the existing 8.5-hour internal global deadline.
The v16 135-game projection is about 6.75 hours before changes. Restoring 4,096
tokens and reducing failed continuation time provides budget for additional
checkpoint calls. Gameplay stops at 8.5 hours; scorecard/submission finalization
has a separately bounded 15-minute grace, leaving another 15 minutes of the
platform limit for teardown and scheduling jitter.

## Release Gates

- All unit and SDK-backed tests pass under a Python version compatible with the
  competition wheels.
- Both long-list and repeated-single-action code respect 16/32 budgets.
- A 14-action level transition remains executable; action 17 in one list yields
  a checkpoint.
- RESET state is internally consistent in prompt, sandbox, and history.
- Contradictory exact transitions disable deterministic prediction.
- Terminal evidence remains advisory by default; the optional exact-prefix
  hard-block mode requires two identical traces, and progress protects the
  sequence.
- Generated notebook is below 1 MB and byte-consistent with source embedding.
- Metadata selects NvidiaRtxPro6000, internet is disabled, and only required
  datasets and competition sources are attached.
- The exact FlashInfer CUBIN wheel hash/file set and the realized RTX Pro 6000
  vLLM backend path, SDK, submission schema, and global deadline preflights
  remain fail-closed.
- No upload is allowed if any gate fails.

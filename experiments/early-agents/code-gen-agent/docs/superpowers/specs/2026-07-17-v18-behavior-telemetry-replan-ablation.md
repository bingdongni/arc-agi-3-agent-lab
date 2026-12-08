# ARC3 CodeGen v18 Behavior Telemetry and Re-plan Ablation

Date: 2026-07-17
Status: Frozen before implementation

## Decision Context

The v15-v17 matched Kaggle runs completed 7, 6, and 5 levels with 4,502,
6,659, and 7,798 confirmed environment actions. v17 spent 87.2% of actions
in games with no level progress. Two zero-progress games consumed 39.9% of
all confirmed v17 actions, and exact same-code sandbox executions rose to
24.3%. At the same time, v17 reduced inspection-only tools and sandbox
failures. The first causal hypothesis to test is therefore cross-turn replay
of actionful but non-progressing Python programs, not GPU saturation, context
overflow, or sandbox reliability.

One stochastic public-game run cannot prove causality or hidden transfer. The
release defaults remain unchanged until paired non-public holdout evidence is
available.

## Non-negotiable Generalization Rules

- No public game IDs, version hashes, coordinates, routes, source imports, or
  per-game dispatch.
- Game ID may correlate content-free telemetry, but never enters eligibility,
  state identity, action choice, or a model-visible re-plan message.
- Equal visible frames do not imply equal latent state. No observation creates
  a permanent action or sequence ban.
- The host never replays an old sequence, guesses a replacement action, or
  promotes visible change to goal progress.
- All actionful evidence is scoped to one game and bounded in memory.
- Public games are protocol and diagnostic tests only, never acceptance data.
- Failed or missing calibration must remain INVALID rather than being replaced
  by a synthetic gold claim.

## Frozen Runtime Defaults

- `ARC_BEHAVIOR_TELEMETRY=true`
- `ARC_ACTIONFUL_REPLAY_REPLAN=false`
- `ARC_EWM_HARD_BLOCK=false`
- `ARC_ACTION_CALL_LIMIT=16`
- `ARC_TOOL_ACTION_LIMIT=32`
- `ARC_LLM_SEED` unset

The canonical submission notebook uses these values. `ARC_TOOL_ACTION_LIMIT=16`
is an independent ablation and is not a new production default.

## Exact Stale-program Evidence

Identity is `(visible_state_signature, cleaned_python_sha1)`. One observation
contains the exact sequence of confirmed canonical actions, a digest of the
host transition trace, and a normalized outcome. An observation is eligible
only after two identical actionful, non-progress outcomes from the same exact
visible state and program, with no contradictory sequence, trace, or outcome.

When `ARC_ACTIONFUL_REPLAY_REPLAN=false`, eligibility is counted but execution
is unchanged. When enabled, the next eligible proposal is rejected once before
sandbox execution and receives a content-free instruction to produce a fresh
proposal. No SDK action is issued. A one-shot bypass then allows the same
proposal to execute normally if the model submits it again, including across
the next analyzer call. This prevents permanent blocking of hidden counters or
other partial-observability mechanisms.

Progress, run completion, contradictory evidence, a changed visible state, or
a reset boundary cancels pending re-plan and bypass state. A new game clears
all records. The fixed ledger cap is 128 entries.

## Metric Definitions

### Behavior

- `actionful_code_executions`: sandbox tools that confirmed at least one action.
- `same_code_executions`: an actionful state/program key observed previously.
- `exact_actionful_repeats`: repeated sequence, trace, and outcome match.
- `replay_observations`: actionful observations inserted or compared.
- `eligible_proposals`: proposals with two prior exact non-progress outcomes.
- `replan_requests`: eligible proposals rejected before sandbox execution.
- `bypass_executions`: same proposal allowed by the one-shot bypass.
- `contradictory_outcomes`: state/program observations that disagree.
- `evidence_clears`: pending/bypass invalidations at state or progress boundaries.

### Executable world model

Keep existing gauges and add transition observations, confirmed predictions,
ambiguity events, prediction mismatches, stopped tails, and emitted advisories.
Counters do not change prediction or block semantics.

### Generation and memory

Count continuation attempts, successes, failures and preserved checkpoints.
Count typed-memory updates, confirmed-rule downgrades, actual truncations, and
resets. Logs contain only game ID, field names, lengths and hashes, never memory
content, generated code, action coordinates, environment values, or credentials.

### Stops

Aggregate finalized stop reasons separately from game statuses. A confirmed
environment action must not be counted twice by replay telemetry.

## Pre-registered Experiments

| Arm | Replay re-plan | Tool action limit |
|---|---:|---:|
| A baseline | false | 32 |
| B stale-program re-plan | true | 32 |
| C tool budget | false | 16 |
| D interaction diagnostic | true | 16 |

Typed-memory/EWM uses a 2x2 factorial. Continuation uses three arms: continuation
with checkpoint preservation, continuation without preservation, and no
continuation. Concurrency 16 vs 8 is a negative control, not a preferred fix.

Every comparison uses at least three paired seeds through `ARC_LLM_SEED` and
reports per-game completion, RHAE-compatible score, confirmed actions per
level, zero-progress action share, action concentration, time/actions to first
level, same-code repeat rate, resets, generation failures, and wall time.

## Promotion Gate

The strategy remains default-off unless all frozen, non-public mechanism,
generator, perturbation, and stress splits show:

1. positive game-cluster paired lower confidence bound versus baseline;
2. no loss in completion or bottom-20% CVaR;
3. materially lower zero-progress action share and repeated-program rate;
4. zero new exceptions, protocol errors, invalid actions, timeouts, missing
   results, submission errors, or hidden-counter/partial-observability failures;
5. no runtime or memory regression that threatens the 110-game, nine-hour run.

A Kaggle Public Leaderboard point is not a promotion gate. Failure reverts the
strategy switch to false and removes unused production code while retaining
content-free diagnostic telemetry.

## Rollback

- `ARC_ACTIONFUL_REPLAY_REPLAN=false`
- `ARC_TOOL_ACTION_LIMIT=32`
- `ARC_EWM_HARD_BLOCK=false`
- `ARC_BEHAVIOR_TELEMETRY=false` only if measured logging overhead is material

Default-off behavior must preserve current action execution. Any baseline
change is an implementation defect.

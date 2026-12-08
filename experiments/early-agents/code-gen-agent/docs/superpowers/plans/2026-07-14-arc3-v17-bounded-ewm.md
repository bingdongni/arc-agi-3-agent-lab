# ARC3 CodeGen v17 Bounded EWM Implementation Plan

**Goal:** Produce a locally verified v17 candidate implementing the approved
checkpoint executor and bounded executable world model without increasing the
model count or violating the Kaggle runtime and packaging constraints.

**Method:** Strict test-driven development. Each behavior starts with a failing
test, receives the smallest coherent implementation, and is followed by the
relevant regression subset before the next behavior begins.

## Task 1: Freeze constants and typed data contracts

- Add v17 constants and environment flags.
- Add visible-state, action, outcome, transition, and ledger data contracts.
- Add tests for canonical signatures, ambiguity, confirmation, and progress
  protection.

## Task 2: Correct boundary state synchronization

- Add failing RESET consistency tests.
- Synchronize session frame, actual level, counters, valid actions, and reset
  result into the agent.
- Preserve the previous terminal result separately.

## Task 3: Implement checkpointed execution

- Add failing tests for 16-action list checkpoints, 32-action cumulative tool
  limits, deferred metadata, and valid-action-change stops.
- Enforce budgets in the host callback so all generated-code shapes share the
  same authority.
- Keep terminal, deadline, SDK availability, and global action-limit guards.

## Task 4: Implement executable transition graph and outcome ledger

- Add transition confirmation, contradiction, prediction mismatch, and exact
  terminal-sequence tests.
- Observe every individual real action.
- Stop pending plan tails on confirmed prediction mismatch.
- Render only bounded, content-safe facts into the next user prompt.

## Task 5: Upgrade structured memory lifecycle

- Add typed scientist-note extraction and partial-update tests.
- Preserve verified knowledge across GAME_OVER and reset level-local fields at
  the correct boundaries.
- Retain compatibility aliases only at parsing time, not in the canonical
  prompt schema.

## Task 6: Align history, recovery, and continuation

- Add request-visible suffix tests.
- Restrict tool recovery to explicit function markup.
- Restore 4,096 primary tokens and set continuation to 1,536 tokens / 35 seconds.
- Preserve a bounded checkpoint after continuation failure.

## Task 7: Package v17

- Update version strings, notebook environment defaults, packaging checks, and
  kernel identity.
- Regenerate `arc3-codegen-v3.ipynb` from source.
- Verify RTX Pro 6000, the exact FlashInfer CUBIN wheel and realized vLLM
  backend path, vLLM 0.19, model, SDK, offline, and output validation contracts.

## Task 8: Final verification

- Run all tests with ARC SDK wheels and parquet support.
- Compile all Python sources.
- Run packaging and generated-notebook consistency checks.
- Scan for public-game identifiers, random fallbacks, hidden network use,
  stale v16 strings, placeholder output, and unbounded loops/retries.
- Recalculate the 135-game runtime envelope and independently review all diffs.
- Do not upload unless every required gate is green.

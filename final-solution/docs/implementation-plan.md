# ARC3 final candidate implementation plan

> Execute tasks in this session with isolated implementers and independent task reviews. Continuous user authorization is recorded in design.md. Do not ask again for authorized local work or Kaggle submission.

**Goal:** Replace the fragile candidate build/runtime and add bounded cross-level episode retention, then release one verified code submission.

**Architecture:** Small launch, memory and release modules surround the frozen Duck/Franzen serving stack. Keep scoring and GPU-budget behavior explicit and bind the shipped artifact to test evidence.

**Tech stack:** Python 3.12, standard-library runtime/memory code, existing arc_agi/TAAF source, IPython/ipykernel only for integration verification.

**Spec:** D:/Kaggle/arc3-research-20261030/design.md

## Global constraints

- At most two Kaggle pushes/submissions; default plan is one full scoring run and one contingency.
- No local model-weight download or model training. Use the existing RTX PRO 6000 W4A16/MTP stack.
- Never infer private performance from the 25 public demonstrations.
- Never use game IDs, hidden source, or private test mechanics as policy inputs.
- Keep memory records bounded; do not load all SQLite frames or archives into RAM at once.
- Never embed account credentials.

## Task 1: launch and deterministic notebook build

Create arc3-final-20261030/release/runtime.py and build.py, plus tests/test_runtime.py and tests/test_build.py. Inputs are a frozen copy of the old base notebook, metadata and source. Runtime produces RunMode, detect_mode(env, gateway_state), async execute_cells(sources, namespace), and validated live-game/one-pass setup. Builder emits an inspectable pure-Python notebook using native await and source SHA-256 verification, with no global account credentials.

- [ ] Write behavioral tests: Batch with no gateway stays commit; rerun flag selects scoring; live gateway fallback selects scoring; unresolved present gateway fails; async benchmark completes in order; raised async errors abort later cells; altered archive bytes fail verification.
- [ ] Run tests and record the expected missing-function failures.
- [ ] Implement the minimal tested runtime and deterministic builder. Preserve original serving launch arguments. Do not use the old two-hour blocking health gate if it prevents the first gateway action; document and test the liveness choice against the existing warmup mechanism.
- [ ] Run unit tests and build validation. Report exact hash and any unverified external assumptions.

## Task 2: bounded episode notebook and direct agent hooks

Create source/inference/agent/episode_notebook.py and tests/test_episode_notebook.py; update only source/inference/agent/tool_agent.py for direct lifecycle/trim hooks. Inputs are HistoryEntry objects, current/previous level and recorded model messages. Output is a bounded prompt snapshot of observed clears, successful action tails and separately labeled interpretations. The module does not execute or reject actions.

- [ ] Write behavioral tests with independently constructed histories: winning action assigned to old level, RESET discards failed tail, solved records survive death, sync is idempotent, games are isolated, terminal WIN is captured, model text is labeled, prompt cap holds.
- [ ] Run tests and record expected failures before implementation.
- [ ] Implement bounded incremental records and hooks without monkey-patching classes. Refresh only on eviction and re-check context budget after the snapshot changes.
- [ ] Run memory and ToolAgent integration tests, including actual prompt-budget behavior and no-change behavior before first eviction.

## Task 3: replay diagnostics and release validation

Create replay.py, validate_release.py and tests for JSON-stream log parsing, SQLite replay and artifact validation. Inputs are archived logs and per-session SQLite files; outputs are audit JSON and an immutable manifest. A policy-replay audit must state it cannot estimate counterfactual model score.

- [ ] Write failing behavioral tests for JSON-stream logs, distinct game/pass records, stale placeholders, empty outputs, missing source members and manifest mismatch.
- [ ] Implement streaming reads and exact game/pass identity checks; use actual local 100-session evidence for a coverage/attempt audit.
- [ ] Execute a generated-notebook integration with an actual ipykernel and synthetic async benchmark/gateway. It must prove that awaited work finishes and failure propagates.
- [ ] Run all targeted tests once more after final changes, audit model/dataset references, and freeze the release manifest.

## Task 4: one verified Kaggle release

Use the authorized account through the CLI token in process memory. No API token is written to the candidate or logs. Push the exact notebook with private visibility and pinned GPU/data/model metadata, wait for the commit to complete, download and match the uploaded source hash, then submit that exact version as a code submission. Record the returned ID. Wait with bounded polls and report real status/score; use a second push/submission only to fix a confirmed release failure. Choose final submissions only with actual score evidence and report any remaining private-set uncertainty.

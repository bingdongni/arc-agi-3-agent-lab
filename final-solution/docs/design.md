# ARC3 final candidate design — 2026-10-30

The objective is the best defensible private-set performance attainable with one full Kaggle GPU run and at most one contingency submission. The user authorized substantial reconstruction and submission. Earlier local-only or HOLD files do not override that authorization.

## Evidence and selection

The live API reports 9.45 GPU hours remaining, refreshing 2026-10-31 00:00 UTC. Public leaderboard snapshots put first at 75.56 and second at 70.02; their private implementations are unknown. Downloaded public notebooks mostly share the same Duck/Franzen model, serving stack and 498,799-character harness patch. Neither their popularity nor public scores identify the leading teams' undisclosed method.

The existing v3 candidate averages 47.7152 on 25 easy public games over four passes against a historical control averaging 46.4932. A game-paired bootstrap interval crosses zero. These are not matched-seed trials. The 0.00 submitted score is confirmed, but the downloaded ordinary kernel log cannot diagnose its scored rerun. The uploaded compressed driver and locally generated notebook predate the Oct 27 builder; the builder's Batch shortcut is not a valid positive scoring signal by itself. The synchronous nested run_cell path has not been tested in a live notebook event loop.

Primary research supports efficient serving, retained cross-level knowledge, informed interaction and compute allocation. Public frontier-model results are not estimates of our private-set score. Keep the existing serving model and base scheduling policy; do not add untested training or private-game-specific heuristics.

## Architecture

Work in a small standalone candidate directory, D:/Kaggle/arc3-final-20261030. Snapshot the existing 51-file inference source and frozen notebook inputs; keep the previous best submissions available. Never embed account credentials. Generated archives include only explicitly allowed source files, with per-file SHA-256 and a deterministic bundle hash.

1. **Launch/runtime module.** Separate commit, diagnostic and scoring execution. The official rerun flag is positive evidence; an answering competition gateway is a fallback. Batch alone is not evidence. A gateway that is present but unready must fail clearly rather than produce a placeholder. A normal commit may produce Kaggle's required placeholder, while the scoring path clears stale output and validates live environments, one pass and the final artifact. Execute pure Python cells with native top-level-await compilation and an awaited coroutine, propagating exceptions, without synchronous nested IPython run_cell. Preserve the official live gateway contract.

2. **Bounded episode notebook.** Retain observed successful-level action tails, action counts and clearly labeled model interpretations from the same game. Clear unsuccessful attempt tails on RESET, retain solved-level records across deaths and levels, and isolate games. The winning action belongs to its previous level. Never turn a model hypothesis into an observed rule or assume an identical image implies identical hidden state. Refresh the bounded pinned prompt when context is already evicted, and re-estimate the final prompt after pinning. The notebook does not block or synthesize game actions. Raw lossless evidence remains available.

3. **Replay and release module.** Read JSON-stream Kaggle logs correctly, align every game/pass against its own evidence database, report levels/actions/failure repeats and memory coverage, and mark any policy improvement unverified until measured. A deterministic manifest binds source, notebook, tests and model/dataset references. Verify the generated artifact under a real ipykernel with a local fake gateway/async benchmark before push. Verify the exact downloaded committed notebook hash before code submission.

## Resource and release constraints

- At most two Kaggle pushes/submissions; default plan is one full scoring run and one contingency.
- No local model-weight download or model training. Use the existing RTX PRO 6000 W4A16/MTP stack.
- Never infer private performance from the 25 public demonstrations.
- Never use game IDs, hidden source, or private test mechanics as policy inputs.
- Keep memory records bounded; do not load all SQLite frames or archives into RAM at once.
- Delete only derived scratch files whose inputs and ownership have been verified. Preserve evidence, prior submissions and source snapshots.
- Keep every required test meaningful: run actual runtime decisions, asynchronous execution and frame histories, not source-text assertions.

## Acceptance and limits

Run unit and integration tests for mode selection, async exceptions, game/attempt boundaries, context eviction, source-archive verification and artifact validation. Run the existing 35 evidence tests against the isolated candidate with an actual separate frozen baseline where equivalence is claimed. Run a complete generated-notebook CPU integration in ipykernel. Check current GPU quota and competition rules immediately before release. Record submission ID and status, and inspect score/run diagnostics when returned. An uploaded or queued run is not a completed or high-scoring submission. A successful test suite cannot prove no possible bug or guarantee a medal.

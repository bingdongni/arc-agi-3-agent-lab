# Task 3 report

## Replay diagnostics

`replay.py` reads the archived JSON array incrementally and also accepts
newline-delimited or concatenated JSON objects. It joins only each stream
object's `data` field while searching for `[finished]` records. The records
expose game id, completion state, levels, score, actions, tokens and per-level
counts; they intentionally carry no pass id. Exact session identity is read
from each SQLite filename (`<game>_p<pass>_...`). Completion order is never
used as pass identity. One SQLite database is opened read-only at a time and
only aggregate transition/frame/occurrence/event counts and status/action
diagnostics are retained. The audit reports attempts, failures and frame
coverage, and states explicitly: observed replay is descriptive only and
cannot estimate a counterfactual policy score.

The actual archived evidence produced 100 log completion records and 100
SQLite sessions across 25 game IDs. Log and SQLite game-ID sets aligned with
no unmatched games, while all repeated log game IDs were reported as
ambiguous because the log has no pass field. Aggregate coverage was 100
sessions, 25 distinct games, 19,102 transitions, 18,937 actions, 139
attempts, 62 failures, 51,171 frames, and 107,006 occurrences.
The audit also emits one per-game alignment entry with log record count,
SQLite session count, exact filename-derived pass IDs, and a status such as
`matched_game_ambiguous_pass`, `unmatched_log`, or `unmatched_sqlite`.

## Release validation

`validate_release.py` rejects missing, empty, unreadable or schema-incomplete
submission parquet files. It requires readable `row_id`, `game_id`,
`end_of_game` and numeric `score` columns, rejects the exact one-row ordinary
commit placeholder (`row_id=1_0`, `game_id=1`, `end_of_game=True`, `score=1`),
and accepts valid zero scores. It checks notebook/kernel regular files,
kernel identity/private status and pinned dataset/model/competition inputs,
and verifies every source member/hash listed in notebook release metadata.
Manifests bind notebook/kernel/source/builder/runtime hashes, tests and model
or dataset references. JSON is stable and written through an fsync plus atomic
replace; credential-like fields are rejected.

`build.py` emits the same stable binding as `dist/release-manifest.json` after
writing the notebook, kernel metadata and build report.

The generated scoring path applies the global notebook-start anchored soft
deadline for scoring and diagnostics. It requires a positive finite
`target.max_runtime_s`, with deadline
`datetime.fromtimestamp(NOTEBOOK_START_EPOCH) + timedelta(seconds=budget -
min(600, budget/2))`; it does not reset the clock after model launch. Existing
watchdog cancellation and the 120-second worker-drain behavior remain intact.

## Baseline fixture

`frozen/upstream_solver.py` is copied from the upstream repository at SHA256
`3c83c4706082c50677cc29c787bb0408dcc27361088a300ba347ba932c547823` and is
kept separate from the candidate solver. The evidence integration test asserts
that the fixture path and bytes differ before loading it. Apache-2.0
attribution is retained in `frozen/UPSTREAM_SOLVER_APACHE-2.0.txt`.

## Generated notebook execution

`tests/test_generated_notebook.py` builds the actual candidate artifact and
executes copied notebooks with `nbclient` and a real `ipykernel` on CPU. A
synthetic awaited cell is observed to finish before its successor, and a
raised awaited cell prevents the later cell from running. This validates async
ordering and failure propagation without claiming GPU or model readiness.

## TDD and validation record

The new replay, release, and deadline tests were first run before production
implementation and failed during collection or on the missing behavior (the
expected red phase). Focused tests now pass, including existing Task 1/2 build
and runtime tests and the generated-kernel integration. The CPU environment
cannot validate the RTX PRO 6000 model launch, gateway scoring, or GPU memory
readiness; those remain release-time checks in the generated notebook.

## Review fixes

The follow-up review added regression coverage for truncated JSON arrays,
zero-row parquet, null placeholder scores, nested kernel credential keys,
submission artifact hash/byte-size binding and manifest mismatch, and direct
execution of the transformed scoring deadline tail. Arrays now require an
explicit closing bracket at EOF. Submission manifests bind content hash and
size without using a local path; `verify_manifest` checks both when a
submission path is supplied. Build output records null artifact bindings
regardless of any local submission file; hash/size are added only after
post-scoring validation.
The generated manifest records a deterministic list of validation evidence
identifiers (test files and the full test command); these are provenance IDs,
not a dynamic claim that a future run has passed. Each listed local test file
also has a SHA-256 entry in `test_evidence`; changing a listed test changes the
build report and manifest.

The final verification path also checks advertised source-member hashes and,
when caller paths are supplied, builder and runtime hashes. Release manifests
require nonempty test-evidence IDs. The validation report carries the notebook
metadata's builder and runtime hashes so those bindings survive manifest
creation.

The final JSON-array parser enforces separator grammar: it rejects leading,
double, and trailing commas, requires commas between values, rejects values
after the closing bracket, and permits trailing whitespace. Chunk-boundary
tests cover valid multi-value arrays.

Build-time manifests mark submission binding `not_scored` with null hash and
size. They ignore any existing `dist/submission.parquet`, including a stale
commit placeholder. A scored artifact is bound only by the post-scoring
`validate_release.write_manifest` path. Build reports also distinguish hashed
test definitions from observed execution: the pre-run state is `not_run`, and
the final post-test build records the actual command, result and UTC time.

Final verification used:

`PYTHONPATH=D:/Kaggle/arc3-final-20261030/source D:/Kaggle/.venv-arc3-evidence/Scripts/python.exe -m pytest -q tests source/tests`

Result: 101 passed, 24 subtests passed, 1 known Windows Proactor/zmq warning
in 93.45 seconds. The final generated notebook was executed directly with
`nbclient` and a real `ipykernel` in commit mode: all 13 code cells completed,
with no scoring artifact produced. `verify_manifest` passed with explicit
source, builder, runtime and test roots. The actual archive audit reports 100
finished records, 100 SQLite sessions and 25 per-game alignment entries; all
25 game entries are marked pass-ambiguous because the log has no pass field.

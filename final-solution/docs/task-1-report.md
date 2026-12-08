# Task 1 report

Status: implemented; focused verification passes. One broader, pre-existing baseline-fixture failure is recorded below for final integration.

## Implemented

- `release/runtime.py` provides `RunMode`, `GatewayState`, `detect_mode`, native awaited `execute_cells`, gateway probing/waiting, live one-pass setup, stale artifact clearing, nonempty artifact validation, verified source installation, and an awaited model readiness/process watchdog.
- Batch execution without positive gateway/rerun evidence stays in commit mode. `KAGGLE_IS_COMPETITION_RERUN` or an answering `/api/games` competition endpoint selects scoring. `ARC3_RUN_MODE=diagnostic` is the explicit offline diagnostic mode; `ARC3_RUN_MODE=scoring` is also an explicit scoring request. An explicitly configured but unresolved gateway is treated as unready, clears stale output, and raises on its readiness deadline.
- `build.py` builds an inspectable notebook, `kernel-metadata.json`, and `build-report.json` under `dist/` by default. `--output-dir` and `--kernel-id` support controlled assembly. The default identity is `bingdongni/arc3-final-20261030`.
- Every original executable source line remains inspectable through adjacent Python string literals in its own guarded cell. Runtime compilation uses `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`; a returned coroutine is awaited before the next source. No nested synchronous IPython execution is used. Exceptions propagate normally.
- The builder removes the original shell-magics/patch cell, installs the verified current source into a fresh candidate bundle, and preserves other bundled repositories. It does not delete the mounted baseline or reuse old inference files.
- Archive inputs are explicitly limited to Python/JSON files under `inference` and `viewer`, JSON configs, and named root packaging/documentation/attribution files. Tests, caches, archives, SQLite evidence, and arbitrary credential files are excluded. LICENSE and NOTICE are preserved. Every member is independently SHA-256 verified before any installation write, in addition to the compressed archive hash; unsafe/duplicate/unexpected members fail.
- Original model/draft paths, launch arguments, serving configuration, pinned data/model/competition inputs, Docker image, and RTX PRO 6000 metadata remain unchanged. The original dummy gateway key is preserved; no account credentials are embedded. Evidence bounds and the Task 2 `ARC3_EPISODE_NOTEBOOK=1` flag are explicit.

## Liveness decision

The old blocking health loop is removed. The launch cell checks for an already-dead serving process and releases Benchmark immediately while the model loads. Benchmark and the watchdog then run concurrently in one awaited function. A process exit or startup readiness deadline cancels Benchmark and propagates to the notebook; a completed Benchmark cannot be accepted while the model is still unready. The two-hour startup allowance is a watchdog deadline, never a pre-action gate.

The existing `ARC3_WARMUP_ACTION_GAMES=1` mechanism is retained. Source inspection confirms `_HarnessGameSession._play_inner` claims the solver's warmup slot and calls `_execute_auto_reset` before the first analyzer request. The runtime creates no extra game, action, or scorecard. The liveness unit test demonstrates Benchmark begins while health is false, then completes after readiness. The original `ARC3_HTTP_RETRY_INITIAL_SECONDS=900` remains unchanged. Actual Kaggle model startup duration and first-action timing require the final external scoring run.

## TDD evidence

Initial RED commands, before runtime/builder implementation:

```text
D:\Kaggle\.venv-arc3-evidence\Scripts\python.exe -m unittest discover -s tests -p 'test_runtime.py'
ImportError: cannot import name 'runtime' from 'release'
Ran 1 test ... FAILED (errors=1)

D:\Kaggle\.venv-arc3-evidence\Scripts\python.exe -m unittest discover -s tests -p 'test_build.py'
ModuleNotFoundError: No module named 'build'
Ran 1 test ... FAILED (errors=1)
```

The failures were expected missing implementation modules, not test syntax or dependency errors. The initial implementation then passed 13 runtime tests and 4 builder tests. Additional behavioral tests cover an actual local HTTP gateway, failed readiness, premature Benchmark success, build-time source refresh, and attribution preservation.

Review regression RED:

```text
D:\Kaggle\.venv-arc3-evidence\Scripts\python.exe -m unittest discover -s tests -p test_build.py
FAIL: test_explicit_unresolved_gateway_fails_after_clearing_stale
AssertionError: RuntimeError not raised
Ran 6 tests ... FAILED (failures=1)
```

This reproduced the explicit-URL/DNS edge case: it had selected commit mode. After classifying an explicitly configured unresolved gateway as unready, the same 6 builder tests passed.

GREEN focused command:

```text
D:\Kaggle\.venv-arc3-evidence\Scripts\python.exe -m pytest tests/test_runtime.py tests/test_build.py -q
22 passed
```

Covered behaviors include Batch-only commit, explicit rerun scoring, gateway fallback scoring, fail-closed unready gateways, sequential async completion, async exception propagation, startup/process failure propagation, removal of stale artifacts, nonempty live games, exactly one pass, nonempty fresh output, deterministic builds, source refresh, and archive/manifest tampering rejection. The generated notebook's 13 code cells and all transformed sources compile with native top-level-await support.

## Broader verification and limits

```text
$env:PYTHONPATH = 'D:\Kaggle\arc3-final-20261030\source'
D:\Kaggle\.venv-arc3-evidence\Scripts\python.exe -m pytest tests/test_runtime.py tests/test_build.py source/tests -q
1 failed, 56 passed, 24 subtests passed in 49.77s
```

The sole failure is `source/tests/test_evidence_integration.py::EvidenceIntegrationTest::test_default_solver_payload_matches_original_baseline`. Its historical relative path expects `D:/Kaggle/arc3-final-20261030/ARC3-Inference/inference/framework/solver.py`; that separate baseline fixture is absent. No Task 2 source/test changes were made to disguise this gap. The controller confirmed this known gap is assigned to Task 3 and identified the genuine upstream solver SHA-256 as `3c83c4706082c50677cc29c787bb0408dcc27361088a300ba347ba932c547823`, distinct from the candidate.

No live Kaggle gateway, GPU serving process, model weights, or scoring run was started. A real ipykernel/CPU integration of the final combined notebook belongs to final assembly; the controller has installed pandas/pyarrow for that integration after the earlier dependency check. They are imported lazily only when writing the ordinary commit placeholder. Final artifact validation here checks freshness through stale removal and a nonempty regular output file; final parquet schema validation is a release-check responsibility. Source edits from Task 2 require rebuilding before release, as designed.

## Build snapshot

Validation command: `D:\Kaggle\.venv-arc3-evidence\Scripts\python.exe build.py --output-dir dist`, followed by native compilation of every generated code cell. Snapshot has 14 total notebook cells, 13 code cells, 47 source files, and 461887 notebook bytes.

```text
notebook_sha256        5007216682b13ad886044cb2749083e8b0902085075b49ba5bebbdb498619c23
source_archive_sha256  e9a595fbc9b1ee12b14bf8e829c31bea2da9ece8503be2bea451a853427a23d7
builder_sha256         cb241bd203d55ec665e0661b15eb98738acbf0eee5cafd44275502c41ff0e4ca
runtime_sha256         a05d78c53fa0155fb5da75d663d07aa7b8e8e2ce87066ff4f9bf6b1248a6232e
kernel_metadata_sha256 765bd418724008f6b8618c3e755b620ebf40c851514a2ffd968feeea69183318
```

The ignored `dist/build-report.json` contains all per-file hashes, transformed-cell hashes, frozen-input hashes, and pinned input references. The snapshot is evidence of this Task 1 build, not the final combined release hash.

## Files changed and self-review

Task-owned files: `release/runtime.py`, `build.py`, `tests/test_runtime.py`, `tests/test_build.py`, and this report. No source/inference file, frozen input, prior builder, account configuration, or remote state was edited.

Self-review read the staged implementation and tests. It found and fixed the explicit configured-gateway/DNS case. It also confirmed serving launch preservation, no health gate before normal Benchmark warmup, cancellation/error propagation through the main awaited function, build-time source refresh, source attribution, and task-only staging. `git diff --cached --check` passed. No implementation correctness issue remains known; live startup behavior and the missing baseline fixture remain external verification limits.

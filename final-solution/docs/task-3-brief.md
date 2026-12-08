# Binding global constraints
- At most two Kaggle pushes/submissions; default plan is one full scoring run and one contingency.
- No local model-weight download or model training. Use the existing RTX PRO 6000 W4A16/MTP stack.
- Never infer private performance from the 25 public demonstrations.
- Never use game IDs, hidden source, or private test mechanics as policy inputs.
- Keep memory records bounded; do not load all SQLite frames or archives into RAM at once.
- Never embed account credentials.
## Task 3: replay diagnostics and release validation

Create replay.py, validate_release.py and tests for JSON-stream log parsing, SQLite replay and artifact validation. Inputs are archived logs and per-session SQLite files; outputs are audit JSON and an immutable manifest. A policy-replay audit must state it cannot estimate counterfactual model score.

- [ ] Write failing behavioral tests for JSON-stream logs, distinct game/pass records, stale placeholders, empty outputs, missing source members and manifest mismatch.
- [ ] Implement streaming reads and exact game/pass identity checks; use actual local 100-session evidence for a coverage/attempt audit.
- [ ] Execute a generated-notebook integration with an actual ipykernel and synthetic async benchmark/gateway. It must prove that awaited work finishes and failure propagates.
- [ ] Run all targeted tests once more after final changes, audit model/dataset references, and freeze the release manifest.

Additional validation requirement: repair the copied source/tests/test_evidence_integration.py baseline comparison. The old path is either self-referential in the prior workspace or absent in this candidate. Freeze a genuinely separate upstream solver fixture from D:/Kaggle/arc3-final-research/repos/arc-agi-3-solution/ARC3-Inference/inference/framework/solver.py (SHA256 3c83c4706082c50677cc29c787bb0408dcc27361088a300ba347ba932c547823) under frozen/; assert its path and bytes differ from the candidate solver before equivalence checks. Do not claim the old test established equivalence. Retain upstream license/attribution.

Make scored-output validation part of the generated scoring path as well as the local release checker: verify a real readable parquet with required columns/types and reject the known ordinary-commit placeholder. Valid zero scores are not errors. Match game IDs to live environment IDs only if the actual framework contract supports that mapping; do not invent an unverified complete-coverage condition. Changes to release/runtime.py/build.py needed for this integration are within Task 3 scope and require focused regression tests. Record any unavoidable CPU/GPU validation limits explicitly.

Release deadline ruling: frozen source currently sets soft_end=None in scoring, while per-game 532 minutes starts only after setup. The target notebook budget is 32400 seconds, so launch/setup can push a run over the global budget. Apply the existing notebook-start-anchored soft deadline (budget minus min(600 seconds, half the budget)) in scoring too, and test the actual generated run source against a synthetic target. Harness cancellation uses the global soft remaining time for HTTP timeouts, drains workers for at most 120 seconds and finishes remaining games. Preserve the scheduler; this change reserves teardown time rather than changing game priorities. Use a valid positive finite target budget and avoid resetting the global clock at model launch.

Observed archive inputs (read-only): D:/Kaggle/arc3-evidence-m2-v1/db-v3-all/arc3-evidence-m2-v1.log is a JSON array of 3248 stream objects with stream_name/time/data; joining data yields 100 [finished] lines. Those lines contain game ID, completed levels, score and action count, but no explicit pass ID. Do not assign completion order to pass indices: sessions complete asynchronously. DB filenames explicitly encode game/pass; use those as exact session identities. Cross-check log records only through uniquely supported fields, and report ambiguity instead of inventing pass attribution. The artifacts directory contains the 100 SQLite files, no benchmark.json. Tables are transitions/frames/occurrences/events; transitions has an initial action=None record plus actual actions. Stream rows/one DB at a time, avoid loading frame payloads. Audit is descriptive only.



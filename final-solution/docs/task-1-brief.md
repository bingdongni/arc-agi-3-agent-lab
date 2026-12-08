# Binding global constraints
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



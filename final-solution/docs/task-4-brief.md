# Binding global constraints
- At most two Kaggle pushes/submissions; default plan is one full scoring run and one contingency.
- No local model-weight download or model training. Use the existing RTX PRO 6000 W4A16/MTP stack.
- Never infer private performance from the 25 public demonstrations.
- Never use game IDs, hidden source, or private test mechanics as policy inputs.
- Keep memory records bounded; do not load all SQLite frames or archives into RAM at once.
- Never embed account credentials.
## Task 4: one verified Kaggle release

Use the authorized account through the CLI token in process memory. No API token is written to the candidate or logs. Push the exact notebook with private visibility and pinned GPU/data/model metadata, wait for the commit to complete, download and match the uploaded source hash, then submit that exact version as a code submission. Record the returned ID. Wait with bounded polls and report real status/score; use a second push/submission only to fix a confirmed release failure. Choose final submissions only with actual score evidence and report any remaining private-set uncertainty.


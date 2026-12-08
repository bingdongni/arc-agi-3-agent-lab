# Binding global constraints
- At most two Kaggle pushes/submissions; default plan is one full scoring run and one contingency.
- No local model-weight download or model training. Use the existing RTX PRO 6000 W4A16/MTP stack.
- Never infer private performance from the 25 public demonstrations.
- Never use game IDs, hidden source, or private test mechanics as policy inputs.
- Keep memory records bounded; do not load all SQLite frames or archives into RAM at once.
- Never embed account credentials.
## Task 2: bounded episode notebook and direct agent hooks

Create source/inference/agent/episode_notebook.py and tests/test_episode_notebook.py; update only source/inference/agent/tool_agent.py for direct lifecycle/trim hooks. Inputs are HistoryEntry objects, current/previous level and recorded model messages. Output is a bounded prompt snapshot of observed clears, successful action tails and separately labeled interpretations. The module does not execute or reject actions.

- [ ] Write behavioral tests with independently constructed histories: winning action assigned to old level, RESET discards failed tail, solved records survive death, sync is idempotent, games are isolated, terminal WIN is captured, model text is labeled, prompt cap holds.
- [ ] Run tests and record expected failures before implementation.
- [ ] Implement bounded incremental records and hooks without monkey-patching classes. Refresh only on eviction and re-check context budget after the snapshot changes.
- [ ] Run memory and ToolAgent integration tests, including actual prompt-budget behavior and no-change behavior before first eviction.

Lifecycle details verified by controller: solver seeds HistoryEntry(action="", frame=initial), then appends one entry for every actual action, including automatic RESET. Each entry's frame is the post-action frame; result includes action_num, action_name/data, state, level_completed, run_complete, game_over, executed and automatic. Use the previous entry/frame to attribute a clearing action. `_run_python_tool` invokes `_step_env_callback` around line 6040 and may return terminal WIN without any subsequent analyze call, so synchronize after executed tool actions as well as at analyze entry. Preserve idempotence for repeated full-history sync. Capture model interpretations from existing assistant messages, without additional model calls, and associate them with the level at the time of the message.

Source scope remains episode_notebook.py, direct tool_agent.py hooks and focused behavioral tests. Enable the module in the final generated release (controller will handle builder environment if needed); do not deliver a disabled feature. Keep pinned text stable until eviction already invalidates the cached prefix. Do not patch model/serving/scheduling settings or add action guards. Builder archive already anticipates the new module.



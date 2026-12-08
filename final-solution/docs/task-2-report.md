# Task 2 report

Implemented the bounded episode notebook and direct `ToolAgent` lifecycle hooks.

## Verification

```text
PYTHONPATH=source D:/Kaggle/.venv-arc3-evidence/Scripts/python.exe -m pytest -q tests/test_episode_notebook.py tests/test_runtime.py
24 passed

PYTHONPATH=source D:/Kaggle/.venv-arc3-evidence/Scripts/python.exe -m py_compile source/inference/agent/episode_notebook.py source/inference/agent/tool_agent.py
success
```

The focused tests cover level attribution for the winning action, failed-tail
discard on RESET, solved records surviving a death, terminal WIN without a
level increment, idempotent sync, game isolation, separately labeled assistant
interpretations, prompt bounds, pinned text stability until eviction, and the
system-prompt budget check after injection. The follow-up regression also
verifies that an explicitly captured level-1 interpretation is not duplicated
at the current level when restored history lacks level metadata, and that the
renderer keeps the newest records while honoring very small hard caps.

## API and limits

`EpisodeNotebook.sync(history, current_level=..., previous_level=..., model_messages=..., game_id=...)`
accepts controller `HistoryEntry` values and returns a bounded prompt snapshot.
`max_chars`, `max_action_tail`, `max_solved_levels`, and `max_interpretations`
bound retained output. Assistant text is stored as hypotheses under a separate
`Model interpretations` heading; it is never promoted to an observed rule.

`ToolAgent` synchronizes at analyzer entry and immediately after an executed
tool callback, which captures a terminal WIN even when no later analyze call is
made. The pinned snapshot remains stable while history grows and refreshes only
after context eviction; the resulting system message is passed through the
existing context estimator/trimmer.

## Concerns

The notebook receives the controller's complete in-memory history on sync and
rebuilds its bounded records deterministically. It does not load evidence
frames, call a model, execute actions, or add action guards. The generated
release builder must include this new agent module in its source archive.

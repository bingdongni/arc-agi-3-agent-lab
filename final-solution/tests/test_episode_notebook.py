from __future__ import annotations

from inference.agent.episode_notebook import EpisodeNotebook
from inference.agent.runtime_state import Frame, HistoryEntry
from inference.agent.tool_agent import ToolAgent


def _entry(action: str, level: int, step: int, **result) -> HistoryEntry:
    return HistoryEntry(
        action=action,
        frame=Frame(grid=((step,),), step=step, level=level),
        result=result,
    )


def test_winning_action_is_recorded_for_the_previous_level():
    notebook = EpisodeNotebook(max_chars=2_000)
    history = [
        _entry("", 1, 0),
        _entry("RIGHT", 1, 1),
        _entry("SPACE", 2, 2, level_completed=True, state="PLAYING"),
    ]

    snapshot = notebook.sync(history, current_level=2, previous_level=1, game_id="g1")

    assert "Level 1" in snapshot
    assert "RIGHT, SPACE" in snapshot
    assert "Level 2" not in snapshot


def test_reset_discards_failed_tail_but_solved_records_survive_death():
    notebook = EpisodeNotebook(max_chars=2_000)
    history = [
        _entry("", 1, 0),
        _entry("RIGHT", 1, 1),
        _entry("SPACE", 2, 2, level_completed=True),
        _entry("", 2, 3, automatic=True, state="GAME_OVER", game_over=True),
        _entry("LEFT", 2, 4),
        _entry("RESET", 2, 5, automatic=True, state="PLAYING"),
        _entry("UP", 2, 6),
    ]

    snapshot = notebook.sync(history, current_level=2, previous_level=2, game_id="g1")

    assert "RIGHT, SPACE" in snapshot
    assert "LEFT" not in snapshot
    assert "UP" not in snapshot


def test_sync_is_idempotent_and_games_are_isolated():
    notebook = EpisodeNotebook(max_chars=2_000)
    history = [_entry("", 1, 0), _entry("RIGHT", 1, 1, run_complete=True, state="WIN")]

    first = notebook.sync(history, current_level=1, previous_level=1, game_id="g1")
    second = notebook.sync(history, current_level=1, previous_level=1, game_id="g1")
    assert first == second

    other = notebook.sync([_entry("", 1, 0)], current_level=1, previous_level=1, game_id="g2")
    assert "RIGHT" not in other


def test_terminal_win_is_captured_without_level_increment():
    notebook = EpisodeNotebook(max_chars=2_000)
    snapshot = notebook.sync(
        [_entry("", 8, 0), _entry("RIGHT", 8, 1, state="WIN", run_complete=True)],
        current_level=8,
        previous_level=8,
        game_id="g1",
    )
    assert "Level 8" in snapshot
    assert "RIGHT" in snapshot


def test_model_text_is_labeled_separately_from_observations():
    notebook = EpisodeNotebook(max_chars=2_000)
    snapshot = notebook.sync(
        [_entry("", 1, 0)],
        current_level=1,
        previous_level=1,
        model_messages=[{"role": "assistant", "content": "The red tile may be a switch."}],
        game_id="g1",
    )
    assert "Model interpretation" in snapshot
    assert "red tile may be a switch" in snapshot
    assert "Observed rule" not in snapshot


def test_prompt_cap_is_respected():
    notebook = EpisodeNotebook(max_chars=120)
    history = [_entry("", 1, 0)] + [
        _entry(f"ACTION_{i}", 1, i) for i in range(1, 30)
    ] + [_entry("WIN", 1, 30, run_complete=True, state="WIN")]
    snapshot = notebook.sync(
        history,
        current_level=1,
        previous_level=1,
        model_messages=[{"role": "assistant", "content": "x" * 400}],
        game_id="g1",
    )
    assert len(snapshot) <= 120


def test_prompt_cap_keeps_newest_clear_and_honors_small_caps():
    notebook = EpisodeNotebook(max_chars=120)
    history: list[HistoryEntry] = [_entry("", 1, 0)]
    for index in range(1, 5):
        history.extend(
            [
                _entry(f"A{index}", index, index),
                _entry(f"WIN{index}", index + 1, index + 10, level_completed=True),
            ]
        )
    snapshot = notebook.sync(history, current_level=5, previous_level=4, game_id="g1")
    assert len(snapshot) <= 120
    assert "WIN4" in snapshot

    tiny = EpisodeNotebook(max_chars=10)
    tiny_snapshot = tiny.sync(history, current_level=5, previous_level=4, game_id="g1")
    assert len(tiny_snapshot) <= 10


def test_tool_agent_keeps_pinned_snapshot_stable_until_eviction(tmp_path):
    state_path = tmp_path / "game.json"
    agent = ToolAgent(model="test-model", base_url="http://127.0.0.1:1/v1")
    agent._ensure_session(state_path)
    agent._system_prompt = "base"
    first_history = [_entry("", 1, 0), _entry("RIGHT", 1, 1, run_complete=True, state="WIN")]
    agent._sync_episode_notebook(
        state_path,
        current_frame=first_history[-1].frame,
        history_entries=first_history,
    )
    pinned = agent._episode_notebook_prompt

    changed_history = first_history + [
        _entry("LEFT", 1, 2),
        _entry("SPACE", 2, 3, run_complete=True, state="WIN"),
    ]
    agent._sync_episode_notebook(
        state_path,
        current_frame=changed_history[-1].frame,
        history_entries=changed_history,
    )
    assert agent._episode_notebook_prompt == pinned

    agent._note_history_evicted()
    agent._sync_episode_notebook(
        state_path,
        current_frame=changed_history[-1].frame,
        history_entries=changed_history,
    )
    assert agent._episode_notebook_prompt != pinned


def test_episode_snapshot_is_in_system_prompt_before_context_trim(tmp_path):
    state_path = tmp_path / "game.json"
    agent = ToolAgent(model="test-model", base_url="http://127.0.0.1:1/v1")
    agent._ensure_session(state_path)
    agent._system_prompt = "base"
    history = [_entry("", 1, 0), _entry("RIGHT", 1, 1, run_complete=True, state="WIN")]
    agent._sync_episode_notebook(
        state_path,
        current_frame=history[-1].frame,
        history_entries=history,
    )
    messages = [{"role": "system", "content": agent._system_prompt_with_episode()}]
    trimmed = agent._trim_messages_for_context(messages, preserve_recent=1)
    assert "Observed clears" in trimmed[0]["content"]
    assert agent._estimate_request_input_tokens(trimmed) <= agent._context_budget_tokens


def test_captured_interpretation_keeps_original_level_without_duplicate(tmp_path):
    state_path = tmp_path / "game.json"
    agent = ToolAgent(model="test-model", base_url="http://127.0.0.1:1/v1")
    agent._ensure_session(state_path)
    agent._capture_episode_interpretation("The red tile may be a switch.", level=1)
    agent._history_messages = [
        {"role": "assistant", "content": "The red tile may be a switch."}
    ]
    history = [_entry("", 2, 3)]
    agent._sync_episode_notebook(
        state_path,
        current_frame=history[-1].frame,
        history_entries=history,
    )

    assert len(agent._episode_notebook.interpretations) == 1
    assert agent._episode_notebook.interpretations[0].level == 1
    assert "Level 2: The red tile" not in agent._episode_notebook_prompt

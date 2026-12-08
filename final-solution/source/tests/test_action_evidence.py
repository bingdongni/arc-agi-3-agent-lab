from inference.agent.action_evidence import ActionEvidence, describe_effect
from inference.agent.runtime_state import Frame, HistoryEntry


def entry(grid, step, action='', level=1, **result):
    return HistoryEntry(action, Frame(tuple(tuple(row) for row in grid), step, level), result)


def test_overlapping_object_translation_uses_full_pixels_not_edge_distance():
    before = [[0, 8, 8, 8, 8, 8, 0, 0]]
    after = [[0, 0, 8, 8, 8, 8, 8, 0]]
    text, feature = describe_effect(before, after)
    assert 'all R pixels translate (drow,dcol)=(0, 1), n=5' in text
    assert '(0, 5)' not in text


def test_static_same_color_prevents_an_unjustified_translation_claim():
    text, _ = describe_effect([[8, 0, 8, 0]], [[8, 0, 0, 8]])
    assert 'all R pixels translate' not in text
    assert 'R removed=1, added=1' in text


def test_repeated_visible_state_with_different_outcomes_is_not_a_hard_rule():
    memory = ActionEvidence()
    history = [entry([[0, 0]], 0), entry([[8, 0]], 1, 'RIGHT'),
               entry([[0, 0]], 2, 'RESET', automatic=True), entry([[0, 8]], 3, 'RIGHT')]
    memory.sync(history, game_id='one')
    text = memory.render()
    assert 'steps 1 and 3' in text
    assert 'Hidden state/stochasticity is unresolved' in text
    assert 'not universal rules' in text


def test_idempotence_reset_boundary_and_game_isolation():
    memory = ActionEvidence()
    history = [entry([[0, 0]], 0), entry([[8, 0]], 1, 'RIGHT')]
    memory.sync(history, game_id='one')
    first = memory.render()
    memory.sync(history, game_id='one')
    assert first == memory.render()
    assert len(memory._records) == 1
    history.append(entry([[0, 0]], 2, 'RESET', automatic=True))
    memory.sync(history, game_id='one')
    assert memory.render() == ''
    memory.sync([entry([[0, 0]], 0)], game_id='two')
    assert memory.render() == ''
    assert memory._records == []


def test_refused_actions_and_level_redraws_are_not_motion_evidence():
    memory = ActionEvidence()
    history = [entry([[0, 0]], 0), entry([[0, 0]], 1, 'RIGHT', executed=False),
               entry([[8, 8]], 2, 'RIGHT', level=2, level_completed=True)]
    memory.sync(history, game_id='one')
    assert memory.render() == ''
    assert memory._records == []


def test_summary_and_storage_are_bounded():
    memory = ActionEvidence(max_records=3, max_alias_keys=2, max_chars=150)
    history = [entry([[0, 0]], 0)]
    for step in range(1, 15):
        history.append(entry([[step % 9, 0]], step, 'RIGHT'))
        memory.sync(history, game_id='one')
    assert len(memory._records) <= 3
    assert len(memory._aliases) <= 2
    assert len(memory.render()) <= 150


def test_unchanged_pixels_does_not_claim_no_hidden_effect():
    text, _ = describe_effect([[0, 8]], [[0, 8]])
    assert 'hidden effects remain possible' in text


def test_transcript_keeps_auxiliary_feedback_alongside_normal_tool_output():
    import json
    from inference.agent.tool_agent import _render_tool_result_display
    payload = {'stdout': 'action completed',
               'observed_action_effects': 'Observed action effects: all R pixels translate',
               'observed_action_effects_error': 'fixture channel failure',
               'model_checks': [{'checked': 2, 'counterexamples': []}]}
    rendered = _render_tool_result_display(json.dumps(payload))
    for key in payload:
        assert payload[key] in rendered if isinstance(payload[key], str) else key in rendered
    assert _render_tool_result_display('{"stdout": "legacy output"}') == 'legacy output'

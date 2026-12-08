"""Pure-standard-library tests for the ARC Scientist core."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "bundle" / "src" / "ARC3-Inference"
sys.path.insert(0, str(SRC))

from inference.scientist.controller import ScientistConfig, ScientistController
from inference.scientist.mechanisms import (
    CEGISBelief,
    GoalBelief,
    ProgramSynthesizer,
    _effect_parameters,
    predict_next_grid_with_reason,
)
from inference.scientist.memory import (
    SKILL_SCHEMA_VERSION,
    TypedSkillMemory,
    frame_signature,
    game_fingerprint,
)
from inference.scientist.perception import compare_frames, perceive_frame
from inference.scientist.planning import (
    BeliefProblem,
    ContingentProblem,
    ModelProfile,
    SearchBudget,
    SearchProblem,
    and_or_search,
    astar,
    beam_search,
    bfs,
    ida_star,
    mcts,
    pomcp,
    select_planner,
)
from inference.scientist.types import (
    ActionToken,
    EffectKind,
    MechanismProgram,
    PlanCandidate,
    PlannerKind,
    SkillArtifact,
    SkillScope,
)


def _frame(grid, step=0, level=1):
    return perceive_frame(grid, step=step, level=level)


def test_action_token_is_opaque_and_parameter_safe():
    token = ActionToken("ACTION7")
    assert token.key == "ACTION7"
    assert token.as_payload() == {"action": "ACTION7"}
    assert ActionToken("ACTION6", 4, 9).as_payload() == {
        "action": "ACTION6",
        "row": 4,
        "col": 9,
    }
    with pytest.raises(ValueError):
        ActionToken("ACTION6", row=1)


def test_perception_and_transition_translation():
    before = _frame([[0, 0, 0], [0, 1, 0], [0, 0, 0]], step=0)
    after = _frame([[0, 0, 0], [0, 0, 1], [0, 0, 0]], step=1)
    transition = compare_frames(before, ActionToken("ACTION4"), after)
    assert transition.effect == EffectKind.TRANSLATE
    assert transition.changed_cells == ((1, 1), (1, 2))
    assert transition.object_deltas[0].displacement == (0, 1)


def test_transition_identity_includes_temporal_context():
    grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    after = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]
    first = compare_frames(
        _frame(grid, step=0, level=1),
        ActionToken("ACTION4"),
        _frame(after, step=1, level=1),
    )
    later = compare_frames(
        _frame(grid, step=4, level=1),
        ActionToken("ACTION4"),
        _frame(after, step=5, level=1),
    )
    next_level = compare_frames(
        _frame(grid, step=0, level=2),
        ActionToken("ACTION4"),
        _frame(after, step=1, level=2),
    )

    assert len({first.transition_id, later.transition_id, next_level.transition_id}) == 3


def test_duplicate_transition_cannot_inflate_program_support():
    synthesizer = ProgramSynthesizer()
    transition = compare_frames(
        _frame([[0, 0, 0], [0, 1, 0], [0, 0, 0]], step=0),
        ActionToken("ACTION4"),
        _frame([[0, 0, 0], [0, 0, 1], [0, 0, 0]], step=1),
    )

    for _ in range(3):
        programs = synthesizer.observe(transition)

    assert programs
    assert max(program.support for program in programs) == 1
    assert all(not program.certified for program in programs)


def test_colored_layout_change_is_not_misclassified_as_pure_translation():
    before = _frame(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 2, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    after = _frame(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 1, 2, 0],
            [0, 0, 0, 0, 0],
        ],
        step=1,
    )
    transition = compare_frames(before, ActionToken("ACTION4"), after)

    assert transition.effect == EffectKind.MIXED
    assert transition.object_deltas[0].kind == EffectKind.MIXED


def test_exact_transform_program_moves_and_repaints_object():
    synthesizer = ProgramSynthesizer()
    action = ActionToken("ACTION4")

    def grids(offset: int, distractor_col: int):
        before = [[0] * 8 for _ in range(6)]
        after = [[0] * 8 for _ in range(6)]
        source = ((1, 2), (1, 1))
        target = ((1, 1), (2, 1))
        for row, values in enumerate(source, start=2):
            for col, value in enumerate(values, start=offset):
                before[row][col] = value
        for row, values in enumerate(target, start=2):
            for col, value in enumerate(values, start=offset + 1):
                after[row][col] = value
        before[5][distractor_col] = 3
        after[5][distractor_col] = 3
        return before, after

    for index, (offset, distractor) in enumerate(((1, 5), (2, 6), (3, 7))):
        before_grid, after_grid = grids(offset, distractor)
        transition = compare_frames(
            _frame(before_grid, step=index),
            action,
            _frame(after_grid, step=index + 1),
        )
        assert transition.effect == EffectKind.MIXED
        synthesizer.observe(transition)

    before_grid, after_grid = grids(1, 6)
    before = _frame(before_grid, step=10)
    program, predicted, reason = synthesizer.predict_exact(action, before)
    assert program is not None
    assert reason == "predicted"
    assert predicted == _frame(after_grid, step=11).grid


def test_action_patch_generalizes_spawn_across_click_coordinates():
    synthesizer = ProgramSynthesizer()

    def grids(click_row, click_col, marker_col):
        before = [[0] * 12 for _ in range(10)]
        before[9][marker_col] = 1
        after = [row[:] for row in before]
        for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
            after[click_row + dr][click_col + dc] = 3
        return before, after

    for index, (row, col, marker) in enumerate(((1, 1, 2), (2, 4, 5), (4, 7, 8))):
        before_grid, after_grid = grids(row, col, marker)
        action = ActionToken("ACTION6", row, col)
        transition = compare_frames(
            _frame(before_grid, step=2 * index),
            action,
            _frame(after_grid, step=2 * index + 1),
        )
        operation = dict(_effect_parameters(transition))["grid_operation"]
        assert operation[0] == "action_patch"
        synthesizer.observe(transition)

    before_grid, after_grid = grids(5, 3, 10)
    action = ActionToken("ACTION6", 5, 3)
    program, predicted, status = synthesizer.predict_exact(
        action, _frame(before_grid, step=10)
    )

    assert program is not None and program.certified
    assert program.parameter("action_coordinate_diversity") == 3
    assert status == "predicted_action_patch"
    assert predicted == _frame(after_grid, step=11).grid

    blocked = [row[:] for row in before_grid]
    blocked[5][3] = 9
    assert synthesizer.predict_exact(action, _frame(blocked, step=10))[1] is None


def test_action_patch_requires_two_training_coordinates():
    synthesizer = ProgramSynthesizer()
    action = ActionToken("ACTION6", 2, 2)
    for index, marker_col in enumerate((5, 6, 7)):
        before = [[0] * 9 for _ in range(8)]
        before[7][marker_col] = 1
        after = [row[:] for row in before]
        after[2][2] = 4
        synthesizer.observe(
            compare_frames(
                _frame(before, step=2 * index),
                action,
                _frame(after, step=2 * index + 1),
            )
        )

    programs = [
        program
        for program in synthesizer.exact_candidates("ACTION6")
        if program.parameter("grid_operation", (None,))[0] == "action_patch"
    ]
    assert len(programs) == 1
    assert programs[0].support == 3
    assert programs[0].distinct_states == 3
    assert programs[0].parameter("action_coordinate_diversity") == 1
    assert not programs[0].certified
    assert synthesizer.predict_exact(action, _frame(before, step=10))[1] is None


def test_mouse_control_requires_explicit_flag_and_planning_certified_patch(tmp_path):
    synthesizer = ProgramSynthesizer()

    def transition(index, row, col):
        before = [[0] * 12 for _ in range(12)]
        before[10][index + 1] = 1
        after = [line[:] for line in before]
        after[row][col] = 3
        return compare_frames(
            _frame(before, step=2 * index),
            ActionToken("ACTION6", row, col),
            _frame(after, step=2 * index + 1),
        )

    evidence = [
        transition(index, row, col)
        for index, (row, col) in enumerate(((2, 2), (4, 5), (7, 8)))
    ]
    for item in evidence:
        synthesizer.observe(item)
    program = next(
        item
        for item in synthesizer.exact_candidates("ACTION6")
        if item.parameter("grid_operation", (None,))[0] == "action_patch"
    )
    for item in evidence:
        synthesizer.record_exact_prediction(
            program,
            item,
            correct=True,
            route_status="predicted_action_patch",
        )
    program = next(
        item
        for item in synthesizer.exact_candidates("ACTION6")
        if item.program_id == program.program_id
    )
    assert program.planning_certified

    current = [[0] * 12 for _ in range(12)]
    current[10][10] = 1
    controller = ScientistController(
        game_id="mouse-control",
        trace_path=tmp_path / "mouse-control.jsonl",
        config=ScientistConfig(
            mode="control",
            skill_memory=False,
            mouse_control=True,
        ),
    )
    controller.start(current, step=20, level=1, valid_actions=["ACTION6"])
    controller.synthesizer = synthesizer
    controller.belief.update((program,))
    controller._no_progress = controller.config.replan_after

    decision = controller.before_turn(
        current,
        step=20,
        level=1,
        valid_actions=["ACTION6"],
    )
    assert decision.control_recommendation is not None
    proposed = decision.control_recommendation.actions[0]
    assert proposed.key == "ACTION6"
    assert proposed.row is not None and proposed.col is not None
    assert controller.may_control(decision)

    disabled = ScientistController(
        game_id="mouse-disabled",
        config=ScientistConfig(
            mode="control",
            skill_memory=False,
            mouse_control=False,
        ),
    )
    disabled.start(current, step=20, level=1, valid_actions=["ACTION6"])
    disabled.synthesizer = synthesizer
    disabled.belief.update((program,))
    disabled._no_progress = disabled.config.replan_after
    assert disabled.before_turn(
        current,
        step=20,
        level=1,
        valid_actions=["ACTION6"],
    ).control_recommendation is None


def test_action_patch_candidate_cache_is_bounded_and_invalidated():
    synthesizer = ProgramSynthesizer()
    evidence = []
    for index, (row, col) in enumerate(((1, 1), (3, 4), (6, 7))):
        before = [[0] * 10 for _ in range(10)]
        before[9][index] = 1
        after = [line[:] for line in before]
        after[row][col] = 3
        transition = compare_frames(
            _frame(before, step=2 * index),
            ActionToken("ACTION6", row, col),
            _frame(after, step=2 * index + 1),
        )
        evidence.append(transition)
        synthesizer.observe(transition)

    program = next(
        item
        for item in synthesizer.exact_candidates("ACTION6")
        if item.parameter("grid_operation", (None,))[0] == "action_patch"
    )
    for transition in evidence:
        synthesizer.record_exact_prediction(
            program,
            transition,
            correct=True,
            route_status="predicted_action_patch",
        )
    current = _frame([[0] * 10 for _ in range(10)], step=20)
    first = synthesizer.action_patch_candidates(
        "ACTION6", current, max_candidates=5
    )
    second = synthesizer.action_patch_candidates(
        "ACTION6", current, max_candidates=5
    )

    assert first == second
    assert len(first) == 5
    assert len(synthesizer._action_patch_candidate_cache) == 1

    refreshed = next(
        item
        for item in synthesizer.exact_candidates("ACTION6")
        if item.program_id == program.program_id
    )
    synthesizer.record_exact_prediction(
        refreshed,
        evidence[-1],
        correct=True,
        route_status="predicted_action_patch",
    )
    assert not synthesizer._action_patch_candidate_cache


def test_program_requires_three_predictions_and_two_states():
    synthesizer = ProgramSynthesizer()
    for index in range(3):
        before = _frame(
            [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, index % 2]],
            step=index,
        )
        after = _frame(
            [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, index % 2]],
            step=index + 1,
        )
        programs = synthesizer.observe(compare_frames(before, ActionToken("ACTION4"), after))
    top = programs[0]
    assert top.support == 3
    assert top.distinct_states >= 2
    assert top.accuracy == 1.0
    assert top.certified


def test_exact_counterexample_forces_world_model_abstention():
    synthesizer = ProgramSynthesizer()
    transitions = []
    for index in range(3):
        before = _frame(
            [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, index % 2]],
            step=index,
        )
        after = _frame(
            [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, index % 2]],
            step=index + 1,
        )
        transition = compare_frames(before, ActionToken("ACTION4"), after)
        transitions.append(transition)
        programs = synthesizer.observe(transition)
    program = programs[0]
    synthesizer.record_exact_prediction(program, transitions[-1], correct=False)
    updated = synthesizer.predict(ActionToken("ACTION4"), transitions[-1].before)

    assert updated is not None
    predicted, reason = predict_next_grid_with_reason(
        updated, transitions[-1].before, ActionToken("ACTION4")
    )
    assert predicted is None
    assert reason == "exact_counterexample"


def test_cegis_budget_is_per_action_and_protects_planning_models():
    belief = CEGISBelief(max_hypotheses_per_action=8)
    planning = MechanismProgram(
        program_id="planning-a",
        action_key="ACTION1",
        effect=EffectKind.TRANSLATE,
        support=3,
        distinct_states=2,
        accuracy=1.0,
        confidence=1.0,
        exact_prediction_evidence=("e1", "e2", "e3"),
        exact_prediction_state_ids=("s1", "s2", "s3"),
    )
    belief.update((planning,))
    crowded_action = tuple(
        MechanismProgram(
            program_id=f"crowded-{index}",
            action_key="ACTION2",
            effect=EffectKind.NO_CHANGE,
            support=100 - index,
            distinct_states=20,
            accuracy=1.0,
            confidence=1.0,
        )
        for index in range(12)
    )

    ranked = belief.update(crowded_action)

    assert planning in ranked
    assert sum(program.action_key == "ACTION1" for program in ranked) == 1
    assert sum(program.action_key == "ACTION2" for program in ranked) == 8
    assert ranked[0] == planning


def test_revisit_cache_is_game_local_exact_and_fails_closed_on_aliasing():
    synthesizer = ProgramSynthesizer()
    before = _frame([[0, 0, 0], [0, 1, 0], [0, 0, 0]], step=0)
    right = _frame([[0, 0, 0], [0, 0, 1], [0, 0, 0]], step=1)
    action = ActionToken("ACTION4")

    synthesizer.observe(compare_frames(before, action, right))
    cached = synthesizer.predict_cached(action, before)
    assert cached is not None
    assert cached[0] == right.grid
    assert cached[1] == pytest.approx(0.5)
    assert cached[2] == 1

    later_before = _frame(before.grid, step=2)
    later_right = _frame(right.grid, step=3)
    synthesizer.observe(compare_frames(later_before, action, later_right))
    cached = synthesizer.predict_cached(action, before)
    assert cached is not None
    assert cached[1] == pytest.approx(0.75)
    assert cached[2] == 2

    aliased_before = _frame(before.grid, step=4)
    left = _frame([[0, 0, 0], [1, 0, 0], [0, 0, 0]], step=5)
    synthesizer.observe(compare_frames(aliased_before, action, left))
    assert synthesizer.predict_cached(action, before) is None


def test_parameter_invariant_cache_requires_three_coordinates_and_nontrivial_effect():
    synthesizer = ProgramSynthesizer()
    before = _frame([[0, 0, 0], [0, 1, 0], [0, 0, 0]], step=0)
    after = _frame([[0, 0, 0], [0, 0, 1], [0, 0, 0]], step=1)
    for row, col in ((0, 0), (0, 2), (2, 0)):
        action = ActionToken("ACTION6", row, col)
        assert synthesizer.predict_parameter_invariant_cached(action, before) is None
        synthesizer.observe(compare_frames(before, action, after))

    prediction = synthesizer.predict_parameter_invariant_cached(
        ActionToken("ACTION6", 2, 2), before
    )
    assert prediction is not None and prediction[0] == after.grid

    synthesizer.observe(
        compare_frames(before, ActionToken("ACTION6", 2, 2), before)
    )
    assert (
        synthesizer.predict_parameter_invariant_cached(
            ActionToken("ACTION6", 1, 2), before
        )
        is None
    )

    no_change = ProgramSynthesizer()
    for row, col in ((0, 0), (0, 2), (2, 0)):
        no_change.observe(
            compare_frames(before, ActionToken("ACTION6", row, col), before)
        )
    assert (
        no_change.predict_parameter_invariant_cached(
            ActionToken("ACTION6", 2, 2), before
        )
        is None
    )


def test_passive_border_cycle_abstains_then_predicts_after_three_periods():
    synthesizer = ProgramSynthesizer()
    action = ActionToken("ACTION1")
    active = 24

    def bar_grid(active_cells: int):
        return [[0] * 24 for _ in range(3)] + [
            [7] * active_cells + [4] * (24 - active_cells)
        ]

    early_status = None
    for step in range(9):
        before = _frame(bar_grid(active), step=step)
        event = step % 3 in {0, 2}
        next_active = active - int(event)
        after = _frame(bar_grid(next_active), step=step + 1)
        if step == 3:
            _program, predicted, early_status = synthesizer.predict_exact(
                action, before
            )
            assert predicted is None
        synthesizer.observe(compare_frames(before, action, after))
        active = next_active

    assert early_status == "passive_residual_not_certified"
    before = _frame(bar_grid(active), step=9)
    expected = _frame(bar_grid(active - 1), step=10)
    program, predicted, status = synthesizer.predict_exact(action, before)
    assert program is not None
    assert status == "predicted_passive_residual"
    assert predicted == expected.grid


def test_passive_only_border_change_ignores_connected_component_artifacts():
    synthesizer = ProgramSynthesizer()
    action = ActionToken("ACTION1")

    def connected_bar_grid(active_cells: int):
        grid = [[1] * 8 for _ in range(5)]
        for row in range(1, 4):
            grid[row][2] = 0
        grid[-1] = [0] * active_cells + [15] * (8 - active_cells)
        return grid

    active = 6
    for step in range(3):
        before = _frame(connected_bar_grid(active), step=step)
        after = _frame(connected_bar_grid(active - 1), step=step + 1)
        transition = compare_frames(before, action, after)
        assert dict(_effect_parameters(transition))["base_no_change"] is True
        synthesizer.observe(transition)
        active -= 1

    before = _frame(connected_bar_grid(active), step=3)
    expected = _frame(connected_bar_grid(active - 1), step=4)
    program, predicted, status = synthesizer.predict_exact(action, before)

    assert program is not None
    assert status == "predicted_passive_residual"
    assert predicted == expected.grid


def test_passive_only_rejects_concurrent_interior_change():
    action = ActionToken("ACTION1")
    before_grid = [[1] * 8 for _ in range(5)]
    before_grid[-1] = [0] * 6 + [15] * 2
    after_grid = [row[:] for row in before_grid]
    after_grid[-1][5] = 15
    after_grid[2][3] = 7
    transition = compare_frames(
        _frame(before_grid, step=0),
        action,
        _frame(after_grid, step=1),
    )

    assert "base_no_change" not in dict(_effect_parameters(transition))


def test_parameterized_no_change_requires_a_reverified_local_context():
    synthesizer = ProgramSynthesizer()

    def bar_grid(active_cells: int, *, marker: bool = False):
        grid = [[1] * 8 for _ in range(7)]
        if marker:
            grid[1][1] = 7
        grid[-1] = [0] * active_cells + [15] * (8 - active_cells)
        return grid

    active = 7
    for step, (row, col) in enumerate(((2, 2), (2, 3), (3, 2))):
        before = _frame(bar_grid(active), step=step)
        after = _frame(bar_grid(active - 1), step=step + 1)
        synthesizer.observe(
            compare_frames(before, ActionToken("ACTION6", row, col), after)
        )
        active -= 1

    safe_before = _frame(bar_grid(active), step=3)
    program, predicted, status = synthesizer.predict_exact(
        ActionToken("ACTION6", 3, 3), safe_before
    )
    assert program is not None
    assert status == "predicted_passive_residual"
    assert predicted == _frame(bar_grid(active - 1), step=4).grid

    assert synthesizer.predict_exact(
        ActionToken("ACTION6", 0, 0), safe_before
    )[1] is None

    risky_after = _frame(bar_grid(active - 1, marker=True), step=4)
    synthesizer.observe(
        compare_frames(
            safe_before,
            ActionToken("ACTION6", 0, 0),
            risky_after,
        )
    )
    program, predicted, status = synthesizer.predict_exact(
        ActionToken("ACTION6", 3, 3), risky_after
    )
    assert program is not None
    assert status == "predicted_passive_residual"
    assert predicted == _frame(bar_grid(active - 2, marker=True), step=5).grid


def test_bounded_hud_run_is_predicted_only_with_matching_sentinels():
    synthesizer = ProgramSynthesizer()
    action = ActionToken("ACTION1")

    def hud_grid(active_cells: int, *, right_guard: int = 5):
        grid = [[0] * 12 for _ in range(12)]
        grid[1] = [5] + [9] * active_cells + [3] * (10 - active_cells) + [right_guard]
        return grid

    active = 10
    for step in range(3):
        before = _frame(hud_grid(active), step=step)
        after = _frame(hud_grid(active - 1), step=step + 1)
        transition = compare_frames(before, action, after)
        assert dict(_effect_parameters(transition))["base_no_change"] is True
        synthesizer.observe(transition)
        active -= 1

    before = _frame(hud_grid(active), step=3)
    program, predicted, status = synthesizer.predict_exact(action, before)
    assert program is not None
    assert status == "predicted_passive_residual"
    assert predicted == _frame(hud_grid(active - 1), step=4).grid

    mismatched = compare_frames(
        _frame(hud_grid(active, right_guard=6), step=3),
        action,
        _frame(hud_grid(active - 1, right_guard=6), step=4),
    )
    assert "base_no_change" not in dict(_effect_parameters(mismatched))


def test_passive_rule_abstains_for_an_unverified_opaque_action():
    synthesizer = ProgramSynthesizer()

    def bar_grid(active_cells: int):
        return [[0] * 12 for _ in range(3)] + [
            [7] * active_cells + [4] * (12 - active_cells)
        ]

    active = 12
    for step in range(3):
        before = _frame(bar_grid(active), step=step)
        after = _frame(bar_grid(active - 1), step=step + 1)
        synthesizer.observe(
            compare_frames(before, ActionToken("ACTION1"), after)
        )
        active -= 1

    before = _frame(bar_grid(active), step=3)
    predicted, reason = synthesizer._apply_passive_prediction(
        before, before.grid, ActionToken("ACTION2")
    )
    assert predicted is None
    assert reason == "passive_action_scope_unverified"


def test_passive_route_counterexample_quarantines_the_current_episode():
    synthesizer = ProgramSynthesizer()
    action = ActionToken("ACTION1")

    def bar_grid(active_cells: int):
        return [[0] * 12 for _ in range(3)] + [
            [7] * active_cells + [4] * (12 - active_cells)
        ]

    active = 12
    for step in range(3):
        before = _frame(bar_grid(active), step=step)
        after = _frame(bar_grid(active - 1), step=step + 1)
        synthesizer.observe(compare_frames(before, action, after))
        active -= 1

    before = _frame(bar_grid(active), step=3)
    expected = _frame(bar_grid(active - 1), step=4)
    program, predicted, status = synthesizer.predict_exact(action, before)
    assert program is not None and predicted == expected.grid

    transition = compare_frames(before, action, expected)
    synthesizer.record_exact_prediction(
        program,
        transition,
        correct=False,
        route_status=status,
    )
    predicted, reason = synthesizer._apply_passive_prediction(
        before, before.grid, action
    )
    assert predicted is None
    assert reason == "passive_episode_quarantined"


def test_bad_cache_hit_does_not_revoke_correct_structural_program(
    tmp_path, monkeypatch
):
    controller = ScientistController(
        game_id="route-isolation",
        trace_path=tmp_path / "route-isolation.jsonl",
        config=ScientistConfig(mode="shadow", skill_memory=False),
    )
    before = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    after = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    wrong = _frame(before, step=1).grid
    program, _source = _certified_translation_program("ACTION4")
    controller.start(before, step=0, level=1, valid_actions=["ACTION4"])

    recorded: list[bool] = []
    counterexamples: list[tuple[str, str]] = []
    monkeypatch.setattr(controller.synthesizer, "predict", lambda *_args: program)
    monkeypatch.setattr(
        controller.synthesizer,
        "predict_cached",
        lambda *_args: (wrong, 0.5, 1),
    )
    monkeypatch.setattr(
        controller.synthesizer,
        "predict_exact",
        lambda *_args: (program, _frame(after, step=1).grid, "predicted"),
    )
    monkeypatch.setattr(
        controller.synthesizer,
        "record_exact_prediction",
        lambda _program, _transition, *, correct, route_status="predicted": recorded.append(
            correct
        ),
    )
    monkeypatch.setattr(controller.synthesizer, "observe", lambda _transition: ())
    monkeypatch.setattr(
        controller.belief,
        "add_counterexample",
        lambda program_id, transition_id: counterexamples.append(
            (program_id, transition_id)
        ),
    )

    transition = controller.observe_action(
        before_grid=before,
        before_step=0,
        before_level=1,
        action_name="ACTION4",
        action_data=None,
        after_grid=after,
        after_step=1,
        after_level=1,
        level_completed=False,
        game_over=False,
        run_complete=False,
        reward=0.0,
    )

    assert transition is not None and transition.prediction_correct is False
    assert recorded == [True]
    assert counterexamples == []


def test_applied_passive_route_cannot_explain_away_a_second_residual(
    tmp_path, monkeypatch
):
    controller = ScientistController(
        game_id="double-passive-residual",
        trace_path=tmp_path / "double-passive-residual.jsonl",
        config=ScientistConfig(mode="shadow", skill_memory=False),
    )
    before = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    after = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    program, _source = _certified_translation_program("ACTION4")
    controller.start(before, step=0, level=1, valid_actions=["ACTION4"])

    recorded: list[tuple[bool, str]] = []
    monkeypatch.setattr(controller.synthesizer, "predict", lambda *_args: program)
    monkeypatch.setattr(controller.synthesizer, "predict_cached", lambda *_args: None)
    monkeypatch.setattr(
        controller.synthesizer,
        "predict_parameter_invariant_cached",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        controller.synthesizer,
        "predict_exact",
        lambda *_args: (
            program,
            _frame(before, step=1).grid,
            "predicted_passive_residual",
        ),
    )
    monkeypatch.setattr(
        controller.synthesizer,
        "is_explainable_passive_residual",
        lambda *_args: True,
    )
    monkeypatch.setattr(
        controller.synthesizer,
        "record_exact_prediction",
        lambda _program, _transition, *, correct, route_status="predicted": recorded.append(
            (correct, route_status)
        ),
    )
    monkeypatch.setattr(controller.synthesizer, "observe", lambda _transition: ())

    controller.observe_action(
        before_grid=before,
        before_step=0,
        before_level=1,
        action_name="ACTION4",
        action_data=None,
        after_grid=after,
        after_step=1,
        after_level=1,
        level_completed=False,
        game_over=False,
        run_complete=False,
        reward=0.0,
    )

    assert recorded == [(False, "predicted_passive_residual")]


def test_typed_skill_library_rejects_arbitrary_source(tmp_path):
    payload = {
        "schema_version": SKILL_SCHEMA_VERSION,
        "skills": [
            {
                "schema_version": SKILL_SCHEMA_VERSION,
                "skill_id": "bad",
                "scope": "cross_game_prior",
                "mechanism": {
                    "program_id": "p",
                    "action_key": "ACTION1",
                    "effect": "no_change",
                },
                "source_game_fingerprint": "g",
                "source_levels": [],
                "validation_transition_ids": [],
                "source": "import os; os.system('bad')",
            }
        ],
    }
    path = tmp_path / "skills.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown skill fields"):
        TypedSkillMemory.load_priors(path)


def _line_problem(goal=5):
    left = ActionToken("LEFT")
    right = ActionToken("RIGHT")
    return SearchProblem(
        initial_state=0,
        actions=lambda state: (left, right),
        transition=lambda state, action: max(0, min(goal, state + (1 if action == right else -1))),
        is_goal=lambda state: state == goal,
        key=lambda state: state,
        heuristic=lambda state: goal - state,
    )


@pytest.mark.parametrize("search", [bfs, astar, ida_star, beam_search])
def test_exact_search_portfolio(search):
    result = search(_line_problem(), SearchBudget(max_nodes=1000, max_depth=10, max_seconds=2))
    assert result.found
    assert len(result.actions) == 5
    assert all(action.name == "RIGHT" for action in result.actions)


def test_mcts_and_pomcp_return_legal_actions():
    budget = SearchBudget(max_nodes=500, max_depth=8, max_seconds=2, simulations=300)
    mcts_result = mcts(_line_problem(goal=3), budget, seed=7)
    assert mcts_result.actions and mcts_result.actions[0].name == "RIGHT"
    right = ActionToken("RIGHT")
    left = ActionToken("LEFT")
    belief = BeliefProblem(
        particles=(0, 0, 1),
        actions=lambda _state: (left, right),
        generate=lambda state, action, _rng: (
            state + (1 if action == right else -1),
            "obs",
            1.0 if action == right else -1.0,
            False,
        ),
    )
    pomcp_result = pomcp(belief, budget, seed=7)
    assert pomcp_result.actions == (right,)


def test_and_or_requires_all_outcomes_to_succeed():
    go = ActionToken("GO")
    problem = ContingentProblem(
        initial_state=0,
        actions=lambda state: (go,) if state < 2 else (),
        outcomes=lambda state, _action: ((0.5, state + 1), (0.5, state + 1)),
        is_goal=lambda state: state == 2,
        key=lambda state: state,
    )
    policy = and_or_search(problem, max_depth=4)
    assert policy == {1: go, 0: go}


def test_planner_selector_hard_gates():
    assert select_planner(ModelProfile(certified=False)) == PlannerKind.PROBE
    assert select_planner(ModelProfile(certified=True, partially_observable=True)) == PlannerKind.POMCP
    assert select_planner(ModelProfile(certified=True, estimated_nodes=20, has_heuristic=True)) == PlannerKind.ASTAR
    assert select_planner(ModelProfile(certified=True, continuous_actions=True, model_error=0.10)) == PlannerKind.PROBE


def test_shadow_mode_cannot_change_duck_behavior(tmp_path):
    config = ScientistConfig(mode="shadow")
    controller = ScientistController(game_id="not-used-for-policy", trace_path=tmp_path / "trace.jsonl", config=config)
    grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    controller.start(grid, step=0, level=1, valid_actions=["ACTION1", "ACTION2"])
    decision = controller.before_turn(grid, step=0, level=1, valid_actions=["ACTION1", "ACTION2"])
    assert decision.recommendation is not None
    assert decision.context is None
    assert not controller.may_control(decision)


def test_exact_prediction_can_require_planning_certification(monkeypatch):
    synthesizer = ProgramSynthesizer()
    frame = _frame([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    action = ActionToken("ACTION4")
    uncertified = MechanismProgram(
        program_id="effect-only",
        action_key=action.key,
        effect=EffectKind.NO_CHANGE,
        parameters=(("model_scope", "exact"),),
        support=3,
        distinct_states=2,
        accuracy=1.0,
        confidence=1.0,
    )
    monkeypatch.setattr(synthesizer, "exact_candidates", lambda _action: (uncertified,))

    program, predicted, reason = synthesizer.predict_exact(
        action, frame, planning_only=True
    )

    assert program is None
    assert predicted is None
    assert reason == "no_planning_certified_program"


def test_exact_reachability_uses_the_same_conflict_and_selector_path(monkeypatch):
    synthesizer = ProgramSynthesizer()
    frame = _frame([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    action = ActionToken("ACTION4")
    item = next(candidate for candidate in frame.objects if candidate.zone == "playfield")
    selector = ("shape", item.zone, item.shape_signature)
    common = {
        "action_key": action.key,
        "support": 3,
        "distinct_states": 2,
        "accuracy": 1.0,
        "confidence": 1.0,
    }
    no_change = MechanismProgram(
        program_id="no-change",
        effect=EffectKind.NO_CHANGE,
        parameters=(("model_scope", "exact"),),
        **common,
    )
    recolor = MechanismProgram(
        program_id="recolor",
        effect=EffectKind.RECOLOR,
        parameters=(
            ("operations", (("recolor", selector, ((1, 2),)),)),
            ("model_scope", "exact"),
        ),
        **common,
    )
    mismatched = MechanismProgram(
        program_id="mismatched",
        effect=EffectKind.NO_CHANGE,
        parameters=(
            ("preconditions", (("palette_size", 99),)),
            ("model_scope", "exact"),
        ),
        **common,
    )
    monkeypatch.setattr(
        synthesizer,
        "exact_candidates",
        lambda _action: (no_change, recolor, mismatched),
    )

    diagnostics = synthesizer.exact_reachability(action, frame)
    program, predicted, reason = synthesizer.predict_exact(action, frame)
    by_id = {item["program_id"]: item for item in diagnostics["candidates"]}

    assert program is None
    assert predicted is None
    assert reason == diagnostics["final_reason"] == "conflicting_exact_programs"
    assert diagnostics["executable_candidates"] == 2
    assert diagnostics["prediction_variants"] == 2
    assert diagnostics["conflict"]
    assert by_id["recolor"]["selectors_total"] == 1
    assert by_id["recolor"]["selectors_resolved"] == 1
    assert by_id["recolor"]["selectors_unique"]
    assert by_id["mismatched"]["final_reason"] == "precondition_mismatch"
    assert by_id["mismatched"]["precondition_mismatch_keys"] == [
        "palette_size"
    ]


def test_goal_improvement_requires_two_progress_levels_and_negative_contrast():
    belief = GoalBelief()
    separate = [[0, 0, 0, 0], [0, 1, 0, 2], [0, 0, 0, 0]]
    touching = [[0, 0, 0, 0], [0, 1, 2, 0], [0, 0, 0, 0]]
    for index in range(4):
        before = _frame(separate, step=index, level=1)
        belief.observe(
            compare_frames(before, ActionToken("ACTION5"), before)
        )
    first_goal = _frame(touching, step=10, level=1)
    belief.observe(
        compare_frames(
            first_goal,
            ActionToken("ACTION4"),
            _frame(separate, step=11, level=2),
            level_completed=True,
            reward=0.2,
        )
    )
    assert belief.certified_improvements(
        _frame(separate, step=12, level=2),
        _frame(touching, step=13, level=2),
    ) == ()

    second_goal = _frame(touching, step=20, level=2)
    belief.observe(
        compare_frames(
            second_goal,
            ActionToken("ACTION4"),
            _frame(separate, step=21, level=3),
            level_completed=True,
            reward=0.2,
        )
    )
    improvements = belief.certified_improvements(
        _frame(separate, step=22, level=3),
        _frame(touching, step=23, level=3),
    )
    assert [item.predicate for item in improvements] == ["make_objects_contact"]


def test_reward_conditioned_action_context_requires_cross_level_precision():
    action = ActionToken("ACTION3")

    def progress(level, step):
        before = _frame(
            [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
            step=step,
            level=level,
        )
        after = _frame(before.grid, step=step + 1, level=level + 1)
        return compare_frames(
            before,
            action,
            after,
            level_completed=True,
            reward=0.5,
        )

    belief = GoalBelief()
    belief.observe(progress(1, 3))
    assert belief.certified_action_improvements(
        action, _frame([[0, 0, 0], [0, 1, 0], [0, 0, 0]], step=5, level=2)
    ) == ()
    belief.observe(progress(2, 7))
    improvements = belief.certified_action_improvements(
        action, _frame([[0, 0, 0], [0, 1, 0], [0, 0, 0]], step=9, level=3)
    )
    assert [item.predicate for item in improvements] == [
        "progress_action_context"
    ]
    assert improvements[0].confidence >= 0.80

    contradicted = GoalBelief()
    contradicted.observe(progress(1, 3))
    contradicted.observe(progress(2, 7))
    frame = _frame(
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]], step=11, level=3
    )
    contradicted.observe(compare_frames(frame, action, frame))
    assert contradicted.certified_action_improvements(action, frame) == ()


def test_control_uses_separate_planning_candidate_and_falls_back_at_limit(
    tmp_path, monkeypatch
):
    controller = ScientistController(
        game_id="control-test",
        trace_path=tmp_path / "control.jsonl",
        config=ScientistConfig(mode="control", replan_after=2, fallback_after=4),
    )
    before = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    predicted = ((0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0))
    controller.start(before, step=0, level=1, valid_actions=["ACTION1", "ACTION2"])
    program = MechanismProgram(
        program_id="planning-program",
        action_key="ACTION1",
        effect=EffectKind.TRANSLATE,
        parameters=(("model_scope", "exact"),),
        support=6,
        distinct_states=3,
        accuracy=1.0,
        confidence=1.0,
        exact_prediction_evidence=("e1", "e2", "e3"),
        exact_prediction_state_ids=("s1", "s2", "s3"),
    )
    controller.belief.update((program,))
    controller._no_progress = 2

    def planning_prediction(action, _frame, *, planning_only=False):
        assert planning_only
        if action.key == "ACTION1":
            return program, predicted, "predicted"
        return None, None, "no_planning_certified_program"

    monkeypatch.setattr(
        controller.synthesizer, "predict_exact", planning_prediction
    )
    monkeypatch.setattr(
        controller.synthesizer,
        "exact_prediction_confidence",
        lambda _program, _route: 0.90,
    )
    probe = PlanCandidate(
        planner=PlannerKind.PROBE,
        actions=(ActionToken("ACTION2"),),
        confidence=0.5,
        reason="test_probe",
    )
    monkeypatch.setattr(controller, "_probe_candidate", lambda *_args: probe)

    decision = controller.before_turn(
        before,
        step=0,
        level=1,
        valid_actions=["ACTION1", "ACTION2"],
    )
    assert decision.probe_recommendation == probe
    assert decision.control_recommendation is not None
    assert decision.control_recommendation.actions == (ActionToken("ACTION1"),)
    assert decision.control_recommendation.reason == "certified_novel_state_escape"
    assert decision.recommendation == decision.control_recommendation
    assert controller.may_control(decision)

    controller._no_progress = 4
    fallback = controller.before_turn(
        before,
        step=0,
        level=1,
        valid_actions=["ACTION1", "ACTION2"],
    )
    assert fallback.control_recommendation is not None
    assert fallback.fallback_required
    assert not controller.may_control(fallback)




def test_assist_context_is_event_triggered_and_bounded(tmp_path):
    config = ScientistConfig(mode="assist", max_context_tokens=60)
    controller = ScientistController(game_id="g", trace_path=tmp_path / "trace.jsonl", config=config)
    grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    controller.start(grid, step=0, level=1, valid_actions=["ACTION1"])
    first = controller.before_turn(grid, step=0, level=1, valid_actions=["ACTION1"])
    second = controller.before_turn(grid, step=0, level=1, valid_actions=["ACTION1"])
    assert first.context is not None and len(first.context.split()) <= 60
    assert second.context is None


def test_scientist_experiment_flags_are_consumed(monkeypatch):
    monkeypatch.setenv("ARC_SCIENTIST_MODE", "assist")
    monkeypatch.setenv("ARC_SCIENTIST_CONTEXT_COMPONENT", "counterexample")
    monkeypatch.setenv("ARC_SCIENTIST_SKILL_MEMORY", "0")
    monkeypatch.setenv("ARC_SCIENTIST_CROSS_GAME_PRIORS", "1")
    monkeypatch.setenv("ARC_SCIENTIST_TRANSFER_ARM", "shuffled")
    config = ScientistConfig.from_env()
    assert config.context_component == "counterexample"
    assert not config.skill_memory
    assert config.cross_game_priors
    assert config.transfer_arm == "shuffled"


def test_prompt_components_are_single_factor_and_event_triggered(tmp_path):
    grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    goal = ScientistController(
        game_id="g",
        trace_path=tmp_path / "goal.jsonl",
        config=ScientistConfig(mode="assist", context_component="goal"),
    )
    goal.start(grid, step=0, level=1, valid_actions=["ACTION1"])
    first = goal.before_turn(grid, step=0, level=1, valid_actions=["ACTION1"])
    second = goal.before_turn(grid, step=0, level=1, valid_actions=["ACTION1"])
    assert first.context and "Goal priors:" in first.context
    assert "Lowest-risk" not in first.context
    assert second.context is None

    budget = ScientistController(
        game_id="g",
        trace_path=tmp_path / "budget.jsonl",
        config=ScientistConfig(mode="assist", context_component="budget"),
    )
    budget.start(grid, step=0, level=1, valid_actions=["ACTION1"])
    assert budget.before_turn(
        grid, step=0, level=1, valid_actions=["ACTION1"], time_remaining_seconds=901
    ).context is None
    warning = budget.before_turn(
        grid, step=0, level=1, valid_actions=["ACTION1"], time_remaining_seconds=900
    )
    assert warning.context and "fifteen_minutes" in warning.context
    assert budget.before_turn(
        grid, step=0, level=1, valid_actions=["ACTION1"], time_remaining_seconds=850
    ).context is None


def test_mechanism_context_exposes_certified_action_patch_anchors(
    tmp_path, monkeypatch
):
    grid = [[0] * 6 for _ in range(6)]
    program = MechanismProgram(
        program_id="patch-context",
        action_key="ACTION6",
        effect=EffectKind.SPAWN,
        parameters=(
            ("grid_operation", ("action_patch", ((0, 0, 0, 3),))),
            ("action_coordinate_diversity", 3),
            ("model_scope", "exact"),
        ),
        support=3,
        distinct_states=3,
        accuracy=1.0,
        confidence=1.0,
        exact_prediction_evidence=("e1", "e2", "e3"),
        exact_prediction_state_ids=("s1", "s2", "s3"),
    )
    controller = ScientistController(
        game_id="patch-context",
        trace_path=tmp_path / "patch-context.jsonl",
        config=ScientistConfig(
            mode="assist",
            context_component="all",
            max_context_tokens=120,
        ),
    )
    controller.start(grid, step=0, level=1, valid_actions=["ACTION6"])
    controller._pending_context_events.add("mechanism")
    monkeypatch.setattr(controller.belief, "ranked", lambda: (program,))
    monkeypatch.setattr(
        controller.synthesizer,
        "action_patch_candidates",
        lambda *_args, **_kwargs: (
            ActionToken("ACTION6", 2, 2),
            ActionToken("ACTION6", 4, 4),
        ),
    )

    decision = controller.before_turn(
        grid,
        step=0,
        level=1,
        valid_actions=["ACTION6"],
    )
    assert decision.context is not None
    assert "Certified coordinate model" in decision.context
    assert "[[2, 2], [4, 4]]" in decision.context
    assert len(decision.context.split()) <= 120


def _certified_translation_program(action_name="ACTION1"):
    synthesizer = ProgramSynthesizer()
    for index in range(3):
        before = _frame(
            [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, index % 2]],
            step=2 * index,
        )
        after = _frame(
            [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, index % 2]],
            step=2 * index + 1,
        )
        programs = synthesizer.observe(compare_frames(before, ActionToken(action_name), after))
    return programs[0], before


def test_imported_skill_needs_two_local_states_and_revokes_on_counterexample(tmp_path):
    program, source_frame = _certified_translation_program()
    prior = SkillArtifact(
        schema_version=SKILL_SCHEMA_VERSION,
        skill_id="prior-translate",
        scope=SkillScope.CROSS_GAME_PRIOR,
        mechanism=program,
        source_game_fingerprint=game_fingerprint(source_frame),
        source_levels=(1,),
        validation_transition_ids=program.evidence,
        source_signature=frame_signature(source_frame),
    )
    memory = TypedSkillMemory([prior])
    controller = ScientistController(
        game_id="target",
        trace_path=tmp_path / "transfer.jsonl",
        config=ScientistConfig(
            mode="shadow",
            cross_game_priors=True,
            transfer_arm="gated",
            transfer_similarity=0.0,
        ),
        memory=memory,
    )
    grids = (
        [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
        [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
        [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]],
    )
    controller.start(grids[0], step=0, level=1, valid_actions=["ACTION4"])
    for index in range(2):
        controller.before_turn(grids[index], step=index, level=1, valid_actions=["ACTION4"])
        controller.observe_action(
            before_grid=grids[index],
            before_step=index,
            before_level=1,
            action_name="ACTION4",
            action_data=None,
            after_grid=grids[index + 1],
            after_step=index + 1,
            after_level=1,
            level_completed=False,
            game_over=False,
            run_complete=False,
            reward=0.0,
        )
    revalidated = memory.imported("prior-translate")
    assert revalidated is not None and revalidated.usable
    assert dict(revalidated.action_binding)["ACTION1"] == "ACTION4"
    assert len(revalidated.local_validation_state_ids) == 2

    controller.before_turn(grids[2], step=2, level=1, valid_actions=["ACTION4"])
    controller.observe_action(
        before_grid=grids[2],
        before_step=2,
        before_level=1,
        action_name="ACTION4",
        action_data=None,
        after_grid=grids[2],
        after_step=3,
        after_level=1,
        level_completed=False,
        game_over=False,
        run_complete=False,
        reward=0.0,
    )
    revoked = memory.imported("prior-translate")
    assert revoked is not None and not revoked.usable
    assert revoked.local_counterexample_ids


def test_disabled_typed_memory_does_not_store_programs(tmp_path):
    controller = ScientistController(
        game_id="g",
        trace_path=tmp_path / "disabled.jsonl",
        config=ScientistConfig(mode="shadow", skill_memory=False),
    )
    before = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    after = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]
    controller.start(before, step=0, level=1, valid_actions=["ACTION4"])
    controller.observe_action(
        before_grid=before,
        before_step=0,
        before_level=1,
        action_name="ACTION4",
        action_data=None,
        after_grid=after,
        after_step=1,
        after_level=1,
        level_completed=False,
        game_over=False,
        run_complete=False,
        reward=0.0,
    )
    assert controller.memory.snapshot() == ()

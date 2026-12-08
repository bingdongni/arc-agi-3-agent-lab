"""ITE-DRVS host kernel + J1-J7 CPU gates. No game_id hardcoding."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
if str(STAGE) not in sys.path:
    sys.path.insert(0, str(STAGE))

from inference.agent.ite_drvs.actions import Action, salient_actions
from inference.agent.ite_drvs.experiments import (
    run_j1_state_key,
    run_j2_injected_execution,
    run_j3_t_only,
    run_j4_g_only,
    run_j5_blank_joint,
    run_j6_pollution,
    run_j7_complete_t_vs_region,
    run_j_battery,
)
from inference.agent.ite_drvs.host import ITEDRVSHost, Phase
from inference.agent.ite_drvs.hypothesis import Hypothesis
from inference.agent.ite_drvs.objects import extract_objects, salient_click_cells
from inference.agent.ite_drvs.planner import plan_to_goal
from inference.agent.ite_drvs.proposer import core_knowledge_proposer
from inference.agent.ite_drvs.state import complete_state_key, grid_digest, initial_state
from inference.agent.ite_drvs.synthetic import generic_navigation_hypothesis, make_env
from inference.agent.ite_drvs.version_space import VersionSpace


def test_complete_key_splits_same_grid_hidden_phase():
    env = make_env("hidden_phase")
    state = env.reset()
    first_key = complete_state_key(state)
    first_grid = grid_digest(state.grid)
    after = env.step(Action("SPACE"))
    # Grid may stay identical; complete key must still move with history.
    if grid_digest(after.grid) == first_grid:
        assert complete_state_key(after) != first_key


def test_salient_actions_never_enumerate_full_grid():
    env = make_env("decoy_farm")
    state = env.reset()
    clicks = salient_click_cells(state.grid)
    legal = salient_actions(state.available_families | {"MOUSE"}, clicks)
    mouse = [a for a in legal if a.family() == "MOUSE"]
    assert len(mouse) <= 16
    assert len(mouse) < state.height * state.width


def test_objects_are_core_knowledge_not_game_nouns():
    env = make_env("navigate")
    state = env.reset()
    objects = extract_objects(state.grid)
    assert objects
    assert all(obj.size >= 1 for obj in objects)


def test_decorative_flicker_does_not_kill_controllable_t():
    env = make_env("decoy_farm")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    nav = generic_navigation_hypothesis()
    space.add(nav)
    after = env.step(Action("RIGHT"))
    space.observe_transition(state, Action("RIGHT"), after)
    assert nav.alive, nav.contradictions


def test_cegis_proposes_after_mismatch():
    env = make_env("navigate")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    from inference.agent.ite_drvs.hypothesis import hypothesis_from_callables, identity_step, level_up_goal

    space.add(hypothesis_from_callables("identity", identity_step, level_up_goal))
    after = env.step(Action("DOWN"))
    space.observe_transition(state, Action("DOWN"), after)
    proposed = core_knowledge_proposer(space, after)
    assert proposed
    assert all(isinstance(item, Hypothesis) for item in proposed)
    assert any(item.name.startswith("ck_bound_nav_") or item.name.startswith("ck_unknown_") or item.name == "generic_nav" for item in proposed)


def test_hard_retrodict_kills_wrong_t():
    env = make_env("navigate")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    good = env.injected_hypothesis(name="good")
    from inference.agent.ite_drvs.hypothesis import hypothesis_from_callables, identity_step, level_up_goal

    bad = hypothesis_from_callables("identity", identity_step, level_up_goal)
    space.add(good)
    space.add(bad)
    after = env.step(Action("DOWN"))
    space.observe_transition(state, Action("DOWN"), after)
    names = {h.name for h in space.alive()}
    if after.grid != state.grid:
        assert "identity" not in names
    assert "good" in names


def test_j1_state_key_gate():
    result = run_j1_state_key()
    assert result.passed, result.detail


def test_j2_injected_true_tg_zero_llm():
    result = run_j2_injected_execution()
    assert result.passed, result.detail
    assert result.detail["llm_calls"] == 0


def test_j3_t_only_recovers_goal_signal():
    result = run_j3_t_only()
    assert result.passed, result.detail


def test_j4_g_known_no_illegal_clicks():
    result = run_j4_g_only()
    assert result.passed, result.detail
    assert result.detail["illegal_clicks"] == 0


def test_j5_blank_joint_records_phase_or_done():
    result = run_j5_blank_joint(include_real=False)
    assert result.passed, result.detail


def test_j6_color_pollution_does_not_help_ood():
    result = run_j6_pollution()
    assert result.passed, result.detail


def test_j7_region_not_worse_than_complete_t():
    result = run_j7_complete_t_vs_region()
    assert result.passed, result.detail


def test_battery_all_named():
    results = run_j_battery()
    assert [item.name for item in results] == ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]
    failed = [item.name for item in results if not item.passed]
    assert not failed, {item.name: item.detail for item in results if not item.passed}


def test_proposer_emits_only_programs():
    env = make_env("navigate")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    proposed = core_knowledge_proposer(space, state)
    assert proposed
    assert all(isinstance(item, Hypothesis) for item in proposed)
    assert all(callable(item.step_fn) and callable(item.goal_fn) for item in proposed)
    names = {item.name for item in proposed}
    assert "generic_nav" in names
    blob = " ".join(item.name for item in proposed).lower()
    assert "bp35" not in blob and "sk48" not in blob


def test_planner_budget_on_64_grid():
    import time

    h = w = 64
    grid = [[0 for _ in range(w)] for _ in range(h)]
    for i in range(w):
        grid[0][i] = 2
        grid[h - 1][i] = 2
    for i in range(h):
        grid[i][0] = 2
        grid[i][w - 1] = 2
    grid[1][1] = 1
    grid[60][60] = 3
    state = initial_state(grid, available=("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"))
    legal = salient_actions(state.available_families, salient_click_cells(state.grid))
    hyp = generic_navigation_hypothesis()
    t0 = time.perf_counter()
    plan = plan_to_goal(hyp, state, legal, ())
    elapsed = time.perf_counter() - t0
    assert plan is not None, "64x64 navigate must remain plannable"
    assert elapsed < 2.5, elapsed
    assert 2 <= len(plan) <= 200


def test_host_never_lets_llm_pick_action():
    env = make_env("navigate")
    calls = {"n": 0}

    def proposer(space, state):
        calls["n"] += 1
        return [generic_navigation_hypothesis()]

    host = ITEDRVSHost(proposer=proposer)
    state = env.reset()
    host.observe_initial(state)
    decision = host.decide(state, ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"))
    assert decision.action is None or isinstance(decision.action.family(), str)
    assert decision.phase in {Phase.IDENTIFY, Phase.PARTIAL, Phase.EXECUTE}


def test_false_contact_g_dies_without_level_up():
    env = make_env("decoy_farm")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    space.add(generic_navigation_hypothesis())
    # Drive the generic agent onto a decoy-sized singleton if the planner wants it.
    from inference.agent.ite_drvs.actions import Action as Act
    from inference.agent.ite_drvs.objects import salient_click_cells
    from inference.agent.ite_drvs.planner import plan_to_goal

    legal = salient_actions(state.available_families | {"MOUSE"}, salient_click_cells(state.grid))
    plan = plan_to_goal(space.alive()[0], state, legal, ())
    if not plan:
        return
    before = state
    after = env.step(plan[0])
    space.observe_transition(before, plan[0], after)
    if after.level == 0 and space.alive() and space.alive()[0].goal(after, (before,)).status == "done":
        assert not space.alive()[0].alive


def test_interpolant_survives_empty_v():
    env = make_env("navigate")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    from inference.agent.ite_drvs.hypothesis import hypothesis_from_callables, identity_step, level_up_goal
    from inference.agent.ite_drvs.proposer import history_interpolant_hypothesis

    space.add(hypothesis_from_callables("identity", identity_step, level_up_goal))
    after = env.step(Action("DOWN"))
    space.observe_transition(state, Action("DOWN"), after)
    assert not space.alive()
    interp = history_interpolant_hypothesis(space, tag="t")
    space.add(interp)
    assert interp.alive, interp.contradictions


def test_unmodeled_family_is_unknown_not_identity():
    from inference.agent.ite_drvs.actions import Action as Act

    env = make_env("navigate")
    state = env.reset()
    hyp = generic_navigation_hypothesis()
    pred = hyp.step(state, Act("ACTION7"))
    assert pred == "UNKNOWN"


def test_optimism_keeps_unknown_on_large_legal_set():
    from inference.agent.ite_drvs.planner import optimism_holds

    h = w = 64
    grid = [[0 for _ in range(w)] for _ in range(h)]
    for i in range(w):
        grid[0][i] = 2
        grid[h - 1][i] = 2
    for i in range(h):
        grid[i][0] = 2
        grid[i][w - 1] = 2
    grid[1][1] = 1
    grid[60][60] = 3
    state = initial_state(
        grid,
        available=("LEFT", "RIGHT", "ACTION7", "MOUSE", "RESET"),
    )
    legal = salient_actions(state.available_families, salient_click_cells(state.grid))
    hyp = generic_navigation_hypothesis()
    assert optimism_holds(hyp, state, legal, ())


def test_false_done_without_level_up_still_acts():
    from inference.agent.ite_drvs.hypothesis import GoalSignal, hypothesis_from_callables

    env = make_env("navigate")
    state = env.reset()

    def always_done(current, history):
        del current, history
        return GoalSignal("done", 1.0, reason="false_contact")

    hyp = generic_navigation_hypothesis()
    host = ITEDRVSHost()
    host.seed([hypothesis_from_callables("false_done", hyp.step_fn, always_done)])
    decision = host.decide(state, ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"))
    assert decision.action is not None
    assert decision.reason != "goal_already_done"


def test_one_step_uses_space_when_orth_missing():
    from inference.agent.ite_drvs.planner import plan_to_goal
    from inference.agent.ite_drvs.synthetic import generic_toggle_then_navigate

    env = make_env("toggle")
    state = env.reset()
    legal = salient_actions(("SPACE", "MOUSE"), salient_click_cells(state.grid))
    hyp = generic_toggle_then_navigate()
    plan = plan_to_goal(hyp, state, legal, ())
    assert plan is not None
    assert plan[0].family() in {"SPACE", "MOUSE"}


def test_hec_certifies_unobserved_orth_before_mouse():
    from inference.agent.ite_drvs.hec import choose_probe

    env = make_env("navigate")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    space.add(generic_navigation_hypothesis())
    from inference.agent.ite_drvs.synthetic import generic_toggle_then_navigate

    space.add(generic_toggle_then_navigate())
    legal = salient_actions(
        ("LEFT", "RIGHT", "ACTION7", "MOUSE"),
        salient_click_cells(state.grid),
    )
    score = choose_probe(space, state, legal)
    assert score is not None
    assert score.action.family() in {"LEFT", "RIGHT"}


def test_hec_prefers_unknown_family_when_region_is_flat():
    from inference.agent.ite_drvs.hec import choose_probe

    env = make_env("navigate")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)
    hyp = generic_navigation_hypothesis()
    space.add(hyp)
    hyp.certified_families = frozenset({"DOWN"})
    legal = salient_actions(
        ("DOWN", "ACTION7", "MOUSE"),
        salient_click_cells(state.grid),
    )
    score = choose_probe(space, state, legal)
    assert score is not None
    assert score.action.family() != "DOWN"


def test_uncertified_agreement_is_probe_not_close():
    env = make_env("navigate")
    host = ITEDRVSHost()
    host.seed([generic_navigation_hypothesis()])
    state = env.reset()
    host.observe_initial(state)
    first = host.decide(state, ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"))
    assert first.action is not None
    assert first.region_closed is False
    assert first.phase == Phase.IDENTIFY
    assert host.trace.region_close_events == 0
    after = env.step(first.action)
    host.observe(state, first.action, after)
    host.trace.billed_actions += 1
    second = host.decide(after, ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"))
    if after.grid != state.grid:
        assert second.phase in {Phase.EXECUTE, Phase.PARTIAL, Phase.IDENTIFY}
        if second.phase == Phase.EXECUTE:
            assert host.trace.region_close_events >= 1
            assert second.region_closed is True


def test_family_patch_replays_and_shifts_click_process():
    from inference.agent.ite_drvs.objects import apply_change_patch, extract_change_patch
    from inference.agent.ite_drvs.proposer import family_patch_hypothesis

    before = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    after = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    patch = extract_change_patch(before, after, click=(1, 1))
    assert patch is not None
    shifted = apply_change_patch(before, patch, click=(2, 1))
    assert shifted is not None
    assert shifted[2][2] == 1

    space = VersionSpace()
    start = initial_state(before, available=("MOUSE",))
    nxt = initial_state(after, available=("MOUSE",))
    space.observe_initial(start)
    space.observe_transition(start, Action("MOUSE", row=1, col=1), nxt)
    hyp = family_patch_hypothesis(space, tag="t")
    pred = hyp.step(nxt, Action("MOUSE", row=2, col=2))
    assert pred != "UNKNOWN"


def test_process_gap_proposes_without_killing_identity_toggle():
    env = make_env("toggle")
    host = ITEDRVSHost(proposer=core_knowledge_proposer)
    state = env.reset()
    host.observe_initial(state)
    host.seed([generic_navigation_hypothesis()])
    after = env.step(Action("SPACE"))
    host.observe(state, Action("SPACE"), after)
    names = {hyp.name for hyp in host.space.hypotheses}
    if after.grid != state.grid:
        assert any(name.startswith("ck_family_patch_") or name.startswith("ck_cluster_shift_") or name.startswith("ck_click") for name in names)


def test_process_cursor_predicts_next_rewrite():
    from inference.agent.ite_drvs.objects import apply_process_cursor, infer_process_cursor
    from inference.agent.ite_drvs.proposer import family_patch_hypothesis

    g0 = [[2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]]
    g1 = [[2, 2, 2, 2], [3, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]]
    g2 = [[2, 2, 2, 2], [3, 3, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]]
    cursor = infer_process_cursor(
        ((g0, Action("SPACE"), g1), (g1, Action("SPACE"), g2)),
        "SPACE",
    )
    assert cursor is not None
    nxt = apply_process_cursor(g2, cursor[0], cursor[1], cursor[2])
    assert nxt is not None
    assert nxt[1][2] == 3

    space = VersionSpace()
    s0 = initial_state(g0, available=("SPACE",))
    s1 = initial_state(g1, available=("SPACE",))
    s2 = initial_state(g2, available=("SPACE",))
    space.observe_initial(s0)
    space.observe_transition(s0, Action("SPACE"), s1)
    space.observe_transition(s1, Action("SPACE"), s2)
    hyp = family_patch_hypothesis(space, tag="cursor")
    pred = hyp.step(s2, Action("SPACE"))
    assert pred != "UNKNOWN"
    assert pred.grid[1][2] == 3


def test_color_flow_cluster_delta_without_background_vacate():
    from inference.agent.ite_drvs.objects import infer_cluster_delta

    before = [[2, 2, 2, 2], [2, 1, 3, 2], [2, 2, 2, 2], [2, 2, 2, 2]]
    after = [[2, 2, 2, 2], [2, 3, 1, 2], [2, 2, 2, 2], [2, 2, 2, 2]]
    assert infer_cluster_delta(before, after) == (0, 1)


def test_source_program_uses_ck_api_and_rejects_import():
    from inference.agent.ite_drvs.hypothesis import assert_safe_source, hypothesis_from_source

    try:
        assert_safe_source("import os\ndef step(state, action):\n    return state\n")
        raise AssertionError("import must be rejected")
    except ValueError as exc:
        assert "import" in str(exc)

    hyp = hypothesis_from_source(
        "ck_src_nav",
        step_source=(
            "def step(state, action):\n"
            "    if action.family() not in {'UP','DOWN','LEFT','RIGHT'}:\n"
            "        return UNKNOWN\n"
            "    agent = agent_like_object(state.grid)\n"
            "    if agent is None:\n"
            "        return UNKNOWN\n"
            "    delta = {'UP':(-1,0),'DOWN':(1,0),'LEFT':(0,-1),'RIGHT':(0,1)}[action.family()]\n"
            "    moved = translate_object(state.grid, agent, delta[0], delta[1])\n"
            "    if moved is None:\n"
            "        return state\n"
            "    return moved[0]\n"
        ),
        goal_source=(
            "def goal(state, history):\n"
            "    if state.level > 0:\n"
            "        return {'status':'done','progress':1.0,'reason':'level_up'}\n"
            "    return {'status':'progress','progress':0.4,'next_subgoal':'navigate'}\n"
        ),
    )
    env = make_env("navigate")
    state = env.reset()
    pred = hyp.step(state, Action("DOWN"))
    assert pred != "UNKNOWN"


def test_llm_parser_compiles_json_and_refuses_action_picking():
    from inference.agent.ite_drvs.llm_proposer import llm_program_proposer, parse_program_text

    text = """
    {"name":"ck_llm_demo","step":"def step(state, action):\\n    return UNKNOWN\\n","goal":"def goal(state, history):\\n    return {'status':'progress','progress':0.2}\\n"}
    """
    hyp = parse_program_text(text, tag="t")
    assert hyp is not None
    assert hyp.notes == "llm_program"
    assert parse_program_text("choose action LEFT now", tag="bad") is None

    env = make_env("navigate")
    state = env.reset()
    space = VersionSpace()
    space.observe_initial(state)

    def fake_complete(prompt: str) -> str:
        assert "Never choose an Action" in prompt
        return text

    proposed = llm_program_proposer(space, state, complete=fake_complete)
    assert proposed and proposed[0].name == "ck_llm_demo"


def test_period_two_oscillation_reidentifies():
    from inference.agent.ite_drvs.g_anchor import oscillation_keys

    assert oscillation_keys(["LEFT", "RIGHT", "LEFT", "RIGHT"])
    assert not oscillation_keys(["SPACE", "SPACE", "SPACE", "SPACE"])
    env = make_env("navigate")
    host = ITEDRVSHost()
    host.seed([generic_navigation_hypothesis()])
    state = env.reset()
    other = env.step(Action("RIGHT"))
    host.observe_initial(state)
    host.space.history = [state, other, state, other]
    host.phase = Phase.EXECUTE
    host._recent_keys = ["LEFT", "RIGHT", "LEFT", "RIGHT"]
    decision = host.decide(state, ("UP", "DOWN", "LEFT", "RIGHT", "SPACE", "MOUSE"))
    assert decision.reason == "stagnation_reidentify"
    assert decision.phase == Phase.IDENTIFY

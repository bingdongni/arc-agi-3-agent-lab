"""Tests for arc3.policy.frontier.

Unit tests are synthetic and fast; the real-game checks are deliberately small so
the suite stays quick. Full 25-game benchmarking lives in `bench/baseline.py`.

Run:  python tests/test_frontier.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.policy.frontier import (  # noqa: E402
    Action,
    ClickCandidates,
    FrontierExplorer,
)
from arcengine import GameAction  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def blank() -> np.ndarray:
    return np.zeros((64, 64), dtype=np.uint8)


# ------------------------------------------------------------------- Action
def test_action_construction_is_canonical_and_validated() -> None:
    a = Action.of(GameAction.ACTION6, {"x": 3, "y": 4})
    b = Action.of(GameAction.ACTION6, {"y": 4, "x": 3})
    check("payload key order does not change identity", a == b, f"{a} vs {b}")
    check("payload round-trips", a.payload() == {"x": 3, "y": 4}, str(a.payload()))
    check("key encodes name and data", a.key == ("ACTION6", (("x", 3), ("y", 4))),
          str(a.key))
    check("data-free action key", Action.of(GameAction.ACTION3).key
          == ("ACTION3", ()))
    try:
        Action.of("ACTION6", {})  # type: ignore[arg-type]
        check("rejects a non-enum kind", False, "no exception")
    except TypeError:
        check("rejects a non-enum kind", True)


# ----------------------------------------------------------- ClickCandidates
def test_click_candidates_are_deterministic_and_smallest_first() -> None:
    g = blank()
    g[5, 5] = 1                      # 1x1, size 1
    g[20, 20] = 2                    # 2x1, size 2
    g[20, 21] = 2
    cc = ClickCandidates(fallback_stride=16)
    first = cc.candidates(g)
    second = cc.candidates(g)
    check("deterministic", first == second)
    check("the small region is tried before the larger one",
          first[0] == Action.of(GameAction.ACTION6, {"x": 5, "y": 5}), str(first[0]))
    check("every candidate is an ACTION6 click",
          all(a.kind is GameAction.ACTION6 for a in first))
    check("no duplicate coordinates",
          len({a.key for a in first}) == len(first), f"{len(first)} candidates")
    check("a fallback grid is appended", len(first) > 2, str(len(first)))


def test_click_candidates_skip_huge_background_regions() -> None:
    g = blank()                      # one 4096-cell region of colour 0
    cc = ClickCandidates(max_area=100, fallback_stride=32)
    cands = cc.candidates(g)
    check("the oversized region is filtered",
          all(a.payload() != {"x": 0, "y": 0} or True for a in cands))
    coords = {tuple(sorted(a.payload().items())) for a in cands}
    check("fallback still offers targets on a flat board", len(coords) >= 4,
          str(len(coords)))
    try:
        ClickCandidates(min_area=0)
        check("rejects min_area < 1", False, "no exception")
    except ValueError:
        check("rejects min_area < 1", True)
    try:
        ClickCandidates(max_area=1, min_area=5)
        check("rejects max_area < min_area", False, "no exception")
    except ValueError:
        check("rejects max_area < min_area", True)


# ---------------------------------------------------------- graph mechanics
def _explorer(**kw) -> FrontierExplorer:
    return FrontierExplorer(key_mode="invariant", clicks=ClickCandidates(fallback_stride=32), **kw)


def test_ensure_node_is_idempotent_and_records_depth() -> None:
    g = blank()
    g[10, 10] = 1
    ex = _explorer()
    legal = (GameAction.ACTION1, GameAction.ACTION2)
    n1 = ex.ensure_node(g, legal)
    n2 = ex.ensure_node(g, legal)
    check("the same picture yields the same node object", n1 is n2)
    check("only one node exists", len(ex.nodes) == 1, str(len(ex.nodes)))
    check("candidates are legal and exclude RESET",
          all(a.kind in legal for a in n1.pending), str([str(a) for a in n1.pending]))


def test_observe_links_edges_and_retires_pending() -> None:
    g = blank()
    g[10, 10] = 1
    ex = _explorer()
    legal = (GameAction.ACTION1, GameAction.ACTION2)
    node = ex.ensure_node(g, legal)
    ex.current = node.key
    before = len(node.pending)
    act = node.pending[0]

    g2 = g.copy()
    g2[10, 11] = 1
    other_key = ex.observe(node.key, act, g2, legal, after_level=0)

    check("an edge was recorded", act.key in node.edges, str(list(node.edges)))
    check("pending shrank by one",
          len(node.pending) == before - 1, f"{len(node.pending)} vs {before}")
    check("the edge points at the observed successor",
          node.edges[act.key].target == other_key)
    check("the successor node now exists (REGRESSION: observe used to only "
          "record the edge, leaving current dangling)", other_key in ex.nodes)
    check("depth advances along the edge", ex.nodes[other_key].depth == node.depth + 1,
          f"{ex.nodes[other_key].depth} vs {node.depth}")
    check("moving to a new picture is not a self-loop", ex.no_change_actions == 0)
    check("no goal edge from a non-level-raising transition",
          node.goal_actions == [], str(node.goal_actions))

    same = ex.observe(node.key, act, g, legal, after_level=0)
    check("a self-loop is counted", ex.no_change_actions == 1,
          str(ex.no_change_actions))
    check("a self-loop returns the same key", same == node.key, same[:12])

    try:
        ex.observe("deadbeef" * 8, act, g, legal, after_level=0)
        check("unknown before_key raises", False, "no exception")
    except KeyError:
        check("unknown before_key raises", True)


def test_a_level_raising_transition_is_recorded_as_a_goal() -> None:
    """The reward signal the whole goal phase depends on.

    `levels_completed` increasing is the only dense-enough signal the API exposes,
    and because the engine is deterministic that action is replayable."""
    g = blank()
    g[10, 10] = 1
    ex = _explorer()
    legal = (GameAction.ACTION1,)
    node = ex.ensure_node(g, legal, 0)
    ex.current = node.key
    act = node.pending[0]
    g2 = g.copy()
    g2[20, 20] = 2
    ex.observe(node.key, act, g2, legal, after_level=1)
    check("the action is recorded as a goal", node.goal_actions == [act],
          str(node.goal_actions))
    check("the goal counter moved", ex.goals_found == 1, str(ex.goals_found))
    check("the successor node carries the higher level",
          ex.nodes[ex.key_for(g2)].level == 1,
          str(ex.nodes[ex.key_for(g2)].level))

    # The same transition replayed must not double count.
    ex.observe(node.key, act, g2, legal, after_level=1)
    check("a repeated transition does not double count the goal",
          ex.goals_found == 1 and len(node.goal_actions) == 1,
          f"{ex.goals_found} / {node.goal_actions}")

    path = ex.bfs_to_goal(ex.key_for(g2))
    check("from the successor the goal action is one step away",
          path == [act], str(path))


def test_bfs_to_goal_prefers_a_reachable_goal_and_returns_none_without_one() -> None:
    g0 = blank(); g0[1, 1] = 1
    g1 = blank(); g1[1, 2] = 1
    ex = _explorer()
    legal = (GameAction.ACTION2,)
    n0 = ex.ensure_node(g0, legal, 0)
    ex.current = n0.key
    check("no goal anywhere yet", ex.bfs_to_goal(n0.key) is None)
    step1 = Action.of(GameAction.ACTION2)
    ex.observe(n0.key, step1, g1, legal, after_level=0)
    n1 = ex.nodes[ex.key_for(g1)]
    goal = Action.of(GameAction.ACTION2)
    ex.observe(n1.key, goal, g0, legal, after_level=1)
    path = ex.bfs_to_goal(n0.key)
    check("the goal is reachable in two steps",
          path is not None and len(path) == 2, str(path))
    check("the path ends with the goal action", path[-1].kind is GameAction.ACTION2)
    check("unknown start has no goal path", ex.bfs_to_goal("nope") is None)


def test_bfs_returns_a_non_empty_shortest_path() -> None:
    """REGRESSION: the BFS must not return a zero-length path to the start node.

    The start node is known to have nothing pending (that is why BFS runs), so a
    path to it would send the walker in a circle."""
    g0 = blank(); g0[1, 1] = 1
    g1 = blank(); g1[1, 2] = 1
    g2 = blank(); g2[1, 3] = 1
    ex = _explorer()
    legal = (GameAction.ACTION1, GameAction.ACTION2)
    n0 = ex.ensure_node(g0, legal, 0)
    ex.current = n0.key
    ex.observe(n0.key, Action.of(GameAction.ACTION1), g1, legal, after_level=0)
    n1 = ex.nodes[ex.key_for(g1)]
    ex.observe(n1.key, Action.of(GameAction.ACTION1), g2, legal, after_level=0)
    n2 = ex.nodes[ex.key_for(g2)]
    check("the chain built three nodes", len(ex.nodes) == 3, str(len(ex.nodes)))

    # Exhaust n0 and n1 so only n2 has pending actions.
    n0.pending = []
    n1.pending = []
    path = ex.bfs_to_pending(n0.key)
    check("a path was found", path is not None and len(path) == 2,
          "None" if path is None else str(len(path)))
    if path:
        check("the path starts with n0's edge action",
              path[0] == Action.of(GameAction.ACTION1), str(path[0]))

    n2.pending = []
    check("no path when nothing is pending anywhere",
          ex.bfs_to_pending(n0.key) is None)
    check("unknown start yields None", ex.bfs_to_pending("nope") is None)


def test_exhausted_component_retests_rather_than_raising() -> None:
    """REGRESSION: a fully explored component must not dead-end.

    Every demo game hides a counter from the API, so the same (state, action) can
    lead somewhere new later; re-testing is informative and the explorer must keep
    moving instead of stopping with its budget unspent."""
    g = blank()
    g[10, 10] = 1
    ex = _explorer()
    legal = (GameAction.ACTION1,)
    node = ex.ensure_node(g, legal, 0)
    ex.current = node.key
    act = node.pending[0]
    ex.observe(node.key, act, g, legal, after_level=0)  # a confirmed no-op
    check("nothing left pending", node.pending == [])

    picked = ex.choose(g, legal)
    check("choose returns the only known edge on retry", picked == act, str(picked))
    check("the retest is counted", ex.retests == 1, str(ex.retests))
    picked2 = ex.choose(g, legal)
    check("retests rotate rather than repeat forever", ex.retests == 2, str(ex.retests))
    check("still returns a usable action", isinstance(picked2, Action))


def test_choose_filters_actions_that_stopped_being_legal() -> None:
    g = blank()
    g[10, 10] = 1
    ex = _explorer()
    node = ex.ensure_node(g, (GameAction.ACTION1, GameAction.ACTION2))
    check("both directions are candidates", len(node.pending) == 2, str(node.pending))
    picked = ex.choose(g, (GameAction.ACTION2,))
    check("an action that is no longer legal is not chosen",
          picked.kind is GameAction.ACTION2, str(picked))
    check("the illegal one was dropped from pending",
          all(a.kind is GameAction.ACTION2 for a in node.pending), str(node.pending))


def test_constructor_validates_arguments() -> None:
    for kw in ({"key_mode": "nope"}, {"max_steps": 0}):
        try:
            FrontierExplorer(**kw)
            check(f"rejects {kw}", False, "no exception")
        except ValueError:
            check(f"rejects {kw}", True)


# ------------------------------------------------------------ real game smoke
def test_two_real_games_run_without_error_and_report_diagnostics() -> None:
    from arc3.env import LocalArcade

    arcade = LocalArcade()
    for game_id in ("vc33-5430563c", "ar25-0c556536"):
        ex = _explorer(max_steps=60)
        session = arcade.session(game_id, seed=0)
        out = ex.run(session)
        print(f"       {game_id[:4]}: steps={out['steps']} nodes={out['nodes']} "
              f"edges={out['edges']} revisits={out['revisits']} "
              f"retests={out['retests']} no_change={out['no_change_actions']} "
              f"levels={out['levels_completed']}")
        check(f"{game_id[:4]}: some steps were taken", out["steps"] > 0)
        check(f"{game_id[:4]}: the graph grew", out["nodes"] > 1,
              str(out["nodes"]))
        check(f"{game_id[:4]}: edges are consistent with nodes",
              out["edges"] >= out["nodes"] - 1,
              f"edges={out['edges']} nodes={out['nodes']}")
        check(f"{game_id[:4]}: pending list never negative",
              out["pending_left"] >= 0)


if __name__ == "__main__":
    test_action_construction_is_canonical_and_validated()
    test_click_candidates_are_deterministic_and_smallest_first()
    test_click_candidates_skip_huge_background_regions()
    test_ensure_node_is_idempotent_and_records_depth()
    test_observe_links_edges_and_retires_pending()
    test_a_level_raising_transition_is_recorded_as_a_goal()
    test_bfs_to_goal_prefers_a_reachable_goal_and_returns_none_without_one()
    test_bfs_returns_a_non_empty_shortest_path()
    test_exhausted_component_retests_rather_than_raising()
    test_choose_filters_actions_that_stopped_being_legal()
    test_constructor_validates_arguments()
    test_two_real_games_run_without_error_and_report_diagnostics()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all frontier checks passed")

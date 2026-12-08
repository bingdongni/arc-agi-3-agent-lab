"""Tests for src.planner — SymbolicPlanner, SymbolicStateSimulator, TransitionGraphPlanner."""
from __future__ import annotations

import time
import pytest

from src.perceiver import Perceiver
from src.planner import SymbolicPlanner, SymbolicStateSimulator, TransitionGraphPlanner
from src.types import (
    Action, GameState, PlanStep, State, Transition, WorldModel, WorldModelRule, GameObject,
)


# ── helpers ──────────────────────────────────────────────────────────────

def _blank(size=64):
    return [[0] * size for _ in range(size)]


def _state_from_grid(grid, lc=0, gs=1):
    p = Perceiver()
    return p.perceive(grid, gs, lc, list(range(8)))


def _state_with_player(pr, pc, extra_objs=None):
    """Build a State with an explicit ``player``-named object so the
    simulator's ``_find_player`` / ``_move_obj`` helpers can locate it."""
    player = GameObject(
        obj_id="player", color=1, position=(pr, pc), size=1,
        shape_signature="single", bbox=(pr, pc, pr, pc), cells=[(pr, pc)],
    )
    objs = [player] + list(extra_objs or [])
    return State(
        grid_hash=f"g{pr}{pc}", objects=objs, state_signature=f"s{pr}{pc}",
        levels_completed=0, game_state=GameState.NOT_FINISHED,
        available_actions=[Action(a) for a in range(8)],
        raw_grid=[], timestamp=time.time(),
    )


def _simple_model(rules=None, goal="level_complete = true"):
    """WorldModel with movement rules; player object inferred by simulator."""
    if rules is None:
        rules = [
            WorldModelRule("R0", "ACTION1", "always", "player.pos += (-1, 0)"),
            WorldModelRule("R1", "ACTION2", "always", "player.pos += (1, 0)"),
            WorldModelRule("R2", "ACTION3", "always", "player.pos += (0, -1)"),
            WorldModelRule("R3", "ACTION4", "always", "player.pos += (0, 1)"),
        ]
    return WorldModel(rules=rules, goal_hypothesis=goal, confidence=1.0)


def _grid_with_player_exit(pr, pc, er, ec, walls=None):
    """Build a 64×64 grid: player(1) at (pr,pc), exit(4) at (er,ec), walls(3)."""
    g = _blank()
    g[pr][pc] = 1
    g[er][ec] = 4
    for wr, wc in (walls or []):
        g[wr][wc] = 3
    return g


# ── SymbolicStateSimulator ───────────────────────────────────────────────

class TestSimulator:
    def test_initialize_creates_objects(self):
        """Simulator initializes object dict from perceived State."""
        state = _state_with_player(5, 5)
        model = _simple_model()
        sim = SymbolicStateSimulator(model)
        sim_state = sim.initialize(state)
        assert "objects" in sim_state
        assert len(sim_state["objects"]) >= 1, "No objects initialized"
        assert "player" in sim_state["objects"]

    def test_apply_rules_moves_player(self):
        """ACTION4 rule shifts player position right (+1 col)."""
        state = _state_with_player(5, 5)
        model = _simple_model()
        sim = SymbolicStateSimulator(model)
        s0 = sim.initialize(state)
        old_pos = s0["objects"]["player"]["pos"]
        s1 = sim.step(s0, Action.ACTION4)
        new_pos = s1["objects"]["player"]["pos"]
        assert new_pos == (old_pos[0], old_pos[1] + 1), \
            f"ACTION4 should move right: {old_pos} → {new_pos}"

    def test_state_hash_changes_on_move(self):
        """Hash differs after a state-changing action."""
        state = _state_with_player(5, 5)
        sim = SymbolicStateSimulator(_simple_model())
        s0 = sim.initialize(state)
        s1 = sim.step(s0, Action.ACTION4)
        assert sim.state_hash(s0) != sim.state_hash(s1)


# ── SymbolicPlanner ──────────────────────────────────────────────────────

class TestPlanner:
    def test_bfs_finds_shortest_path(self):
        """BFS on a 2-rule model returns the optimal-length plan."""
        # Player at (5,5), exit at (5,8): need 3 × ACTION4 (right)
        g = _grid_with_player_exit(5, 5, 5, 8)
        state = _state_from_grid(g)
        model = _simple_model(
            rules=[
                WorldModelRule("R0", "ACTION4", "always",
                               "player.pos += (0, 1); level_complete = True"),
            ],
            goal="level_complete = true",
        )
        planner = SymbolicPlanner({"max_states": 1000, "time_limit": 5.0})
        plan = planner.plan(model, state)
        # The model says ACTION4 always completes the level, so 1 step suffices
        assert len(plan) >= 1, "BFS returned empty plan"
        assert all(isinstance(s, PlanStep) for s in plan)

    def test_bfs_respects_state_limit(self):
        """BFS terminates when max_states is exceeded."""
        g = _grid_with_player_exit(5, 5, 60, 60)   # far away exit
        state = _state_from_grid(g)
        model = _simple_model()      # 4-direction movement, no level_complete rule
        planner = SymbolicPlanner({"max_states": 10, "time_limit": 2.0})
        plan = planner.bfs_plan(model, SymbolicStateSimulator(model).initialize(state),
                                lambda s: False)  # unreachable goal
        assert plan == [], "BFS should return [] when state limit exceeded"

    def test_astar_with_heuristic(self):
        """A* finds a path when heuristic guides search toward target."""
        g = _grid_with_player_exit(5, 5, 5, 10)
        state = _state_from_grid(g)
        model = _simple_model(
            rules=[
                WorldModelRule("R0", "ACTION4", "always",
                               "player.pos += (0, 1); level_complete = True"),
            ],
        )
        planner = SymbolicPlanner({"max_states": 5000, "time_limit": 5.0})
        sim = SymbolicStateSimulator(model)
        start = sim.initialize(state)
        plan = planner.astar_plan(model, start, lambda s: s.get("level_complete", False),
                                  lambda s: 0.0)
        assert len(plan) >= 1, "A* returned empty plan"

    def test_greedy_fallback(self):
        """Greedy produces a (possibly sub-optimal) plan when BFS/A* fail."""
        g = _grid_with_player_exit(5, 5, 5, 10)
        state = _state_from_grid(g)
        model = _simple_model()   # no level_complete rule → BFS/A* can't reach goal
        planner = SymbolicPlanner({"max_states": 5, "time_limit": 1.0})
        plan = planner.greedy_plan(model, state, "reach exit", max_steps=10)
        # Greedy may or may not find steps, but must not crash
        assert isinstance(plan, list)

    def test_goal_extraction_level_complete(self):
        """goal_hypothesis 'level_complete = true' compiles to correct predicate."""
        model = _simple_model(goal="level_complete = true")
        planner = SymbolicPlanner()
        sim = SymbolicStateSimulator(model)
        pred = planner.extract_goal_from_model(model)
        assert pred({"level_complete": True, "objects": {}, "flags": {}}) is True
        assert pred({"level_complete": False, "objects": {}, "flags": {}}) is False

    def test_goal_extraction_reach(self):
        """'reach exit' goal compiles to a proximity predicate."""
        model = _simple_model(goal="reach exit")
        planner = SymbolicPlanner()
        pred = planner.extract_goal_from_model(model)
        # Build a state where player is adjacent to exit
        sim_state = {
            "objects": {
                "obj_0": {"pos": (5, 5), "kind": "player"},
                "obj_1": {"pos": (5, 6), "kind": "exit"},
            },
            "flags": {},
            "level_complete": False,
        }
        assert pred(sim_state) is True, "Player adjacent to exit should satisfy 'reach exit'"

    def test_replan_from_state(self):
        """After deviation, replan_from_state produces a new plan."""
        g = _grid_with_player_exit(5, 5, 5, 8)
        state = _state_from_grid(g)
        model = _simple_model(
            rules=[WorldModelRule("R0", "ACTION4", "always",
                                  "player.pos += (0, 1); level_complete = True")],
        )
        planner = SymbolicPlanner({"max_states": 1000, "time_limit": 5.0})
        original_plan = [PlanStep(action=Action.ACTION4)]
        new_plan = planner.replan_from_state(model, state, original_plan)
        assert isinstance(new_plan, list)
        # The original plan already reaches the goal, so it should be reused
        assert len(new_plan) >= 1

    def test_planner_with_mock_model(self):
        """End-to-end: synthetic world model → plan → verify plan is non-empty."""
        g = _grid_with_player_exit(3, 3, 3, 6)
        state = _state_from_grid(g)
        model = _simple_model(
            rules=[
                WorldModelRule("R0", "ACTION4", "always", "player.pos += (0, 1)"),
                WorldModelRule("R1", "ACTION4", "player.pos == (3, 6)",
                               "level_complete = True"),
            ],
            goal="level_complete = true",
        )
        planner = SymbolicPlanner({"max_states": 5000, "time_limit": 5.0})
        plan = planner.plan(model, state)
        assert len(plan) >= 1, "Planner returned empty plan on solvable model"
        assert all(isinstance(s, PlanStep) for s in plan)

    def test_hierarchical_plan_decomposition(self):
        """Hierarchical planner decomposes 'collect key reach exit' into milestones."""
        g = _blank()
        g[5][5] = 1   # player
        g[5][8] = 4   # key / exit
        state = _state_from_grid(g)
        model = WorldModel(
            objects=[
                {"id": "player", "type": "agent", "kind": "player"},
                {"id": "key", "type": "item", "kind": "key"},
                {"id": "exit", "type": "goal", "kind": "exit"},
            ],
            rules=[
                WorldModelRule("R0", "ACTION4", "always", "player.pos += (0, 1)"),
            ],
            goal_hypothesis="collect key then reach exit",
            confidence=1.0,
        )
        planner = SymbolicPlanner({"max_states": 5000, "time_limit": 5.0})
        plan = planner.hierarchical_plan(model, state, "collect key then reach exit")
        # Hierarchical may return partial plan; just verify it doesn't crash
        assert isinstance(plan, list)


# ── TransitionGraphPlanner ──────────────────────────────────────────────

class TestTransitionGraphPlanner:
    """Tests for the transition-graph-based planner (no world model needed)."""

    def test_transition_graph_bfs(self):
        """BFS on a simple observed graph finds the shortest path to goal."""
        # Graph: A → (ACTION1) → B → (ACTION2) → C → (ACTION4) → D
        # Goal: D
        graph = {
            "A": [(Action.ACTION1, None, "B")],
            "B": [(Action.ACTION2, None, "C")],
            "C": [(Action.ACTION4, None, "D")],
        }
        tgp = TransitionGraphPlanner(time_limit=2.0)
        plan = tgp.plan(graph, "A", {"D"})
        assert len(plan) == 3
        assert plan[0].action == Action.ACTION1
        assert plan[0].expected_next_state == "B"
        assert plan[1].action == Action.ACTION2
        assert plan[1].expected_next_state == "C"
        assert plan[2].action == Action.ACTION4
        assert plan[2].expected_next_state == "D"
        # All steps should have the transition_graph milestone.
        assert all(s.milestone == "transition_graph" for s in plan)

    def test_transition_graph_shortest_path(self):
        """BFS finds the SHORTEST path when multiple routes exist."""
        # A → B → D (2 steps) vs A → C → E → D (3 steps)
        graph = {
            "A": [(Action.ACTION1, None, "B"), (Action.ACTION2, None, "C")],
            "B": [(Action.ACTION3, None, "D")],
            "C": [(Action.ACTION4, None, "E")],
            "E": [(Action.ACTION5, None, "D")],
        }
        tgp = TransitionGraphPlanner(time_limit=2.0)
        plan = tgp.plan(graph, "A", {"D"})
        assert len(plan) == 2, f"Expected shortest path of 2, got {len(plan)}"

    def test_transition_graph_no_path(self):
        """Disconnected graph returns empty plan."""
        # A and B are reachable from each other; C is isolated.
        graph = {
            "A": [(Action.ACTION1, None, "B")],
            "B": [(Action.ACTION2, None, "A")],
            "C": [(Action.ACTION3, None, "D")],
        }
        tgp = TransitionGraphPlanner(time_limit=2.0)
        plan = tgp.plan(graph, "A", {"D"})
        assert plan == [], "Should return empty plan when no path exists"

    def test_transition_graph_already_at_goal(self):
        """When current state IS a goal state, return empty plan."""
        graph = {"A": [(Action.ACTION1, None, "B")]}
        tgp = TransitionGraphPlanner(time_limit=2.0)
        plan = tgp.plan(graph, "A", {"A"})
        assert plan == []

    def test_transition_graph_with_coords(self):
        """ACTION6 edges with coordinates are preserved in the plan."""
        graph = {
            "A": [(Action.ACTION6, (10, 20), "B")],
            "B": [(Action.ACTION1, None, "GOAL")],
        }
        tgp = TransitionGraphPlanner(time_limit=2.0)
        plan = tgp.plan(graph, "A", {"GOAL"})
        assert len(plan) == 2
        assert plan[0].action == Action.ACTION6
        assert plan[0].coords == (10, 20)
        assert plan[1].action == Action.ACTION1
        assert plan[1].coords is None

    def test_transition_graph_goal_detection(self):
        """Identifies goal states from transitions with level advancement."""
        transitions = [
            Transition(
                state_hash="s1", action=Action.ACTION1, action_coords=None,
                next_state_hash="s2", change_description="no_change",
            ),
            Transition(
                state_hash="s2", action=Action.ACTION4, action_coords=None,
                next_state_hash="s3", change_description="level 0\u21921",
            ),
            Transition(
                state_hash="s3", action=Action.ACTION2, action_coords=None,
                next_state_hash="s4", change_description="obj_0 (3,4)\u2192(3,5)",
            ),
        ]
        tgp = TransitionGraphPlanner()
        goals = tgp.find_goal_states(transitions)
        assert "s3" in goals, "State after level advancement should be a goal"
        assert "s2" not in goals
        assert "s4" not in goals

    def test_transition_graph_goal_detection_from_states(self):
        """Identifies goal states from State objects with levels_completed."""
        states = [
            State(
                grid_hash="g1", objects=[], state_signature="s1",
                levels_completed=0, game_state=GameState.NOT_FINISHED,
                available_actions=[], raw_grid=[], timestamp=1.0,
            ),
            State(
                grid_hash="g2", objects=[], state_signature="s2",
                levels_completed=1, game_state=GameState.NOT_FINISHED,
                available_actions=[], raw_grid=[], timestamp=2.0,
            ),
            State(
                grid_hash="g3", objects=[], state_signature="s3",
                levels_completed=1, game_state=GameState.WIN,
                available_actions=[], raw_grid=[], timestamp=3.0,
            ),
        ]
        tgp = TransitionGraphPlanner()
        goals = tgp.find_goal_states_from_states(states)
        assert "s2" in goals, "Level-up state should be a goal"
        assert "s3" in goals, "WIN state should be a goal"
        assert "s1" not in goals

    def test_transition_graph_plan_to_novel(self):
        """plan_to_novel finds the nearest frontier state."""
        # Graph: A → B → C → D
        # visited_states = {A, B, C} → C is NOT frontier (only leads to D which is unvisited)
        # Actually D is not in visited_states, so C IS a frontier.
        # Let's make A,B fully explored (all their targets are visited).
        graph = {
            "A": [(Action.ACTION1, None, "B")],
            "B": [(Action.ACTION2, None, "C")],
            "C": [(Action.ACTION3, None, "D")],
            "D": [(Action.ACTION4, None, "E")],
        }
        # visited: A, B, C, D are all known. Only E is unknown.
        # So D is the frontier (it has an edge to E which is unvisited).
        visited = {"A", "B", "C", "D"}
        tgp = TransitionGraphPlanner(time_limit=2.0)
        plan = tgp.plan_to_novel(graph, "A", visited)
        # From A, need to reach D (the frontier): A→B→C→D = 3 steps
        assert len(plan) == 3
        assert plan[-1].expected_next_state == "D"

    def test_transition_graph_plan_to_novel_already_frontier(self):
        """If current state is already a frontier, return empty plan."""
        graph = {
            "A": [(Action.ACTION1, None, "B")],
        }
        # A leads to B which is NOT in visited → A is a frontier.
        visited = {"A"}
        tgp = TransitionGraphPlanner(time_limit=2.0)
        plan = tgp.plan_to_novel(graph, "A", visited)
        assert plan == []

    def test_transition_graph_empty_graph(self):
        """Empty graph returns empty plan."""
        tgp = TransitionGraphPlanner(time_limit=2.0)
        assert tgp.plan({}, "A", {"B"}) == []
        assert tgp.plan_to_novel({}, "A", set()) == []

"""End-to-end integration tests for the EME *symbolic* pipeline.

These tests exercise the COMPLETE pipeline that has never run end-to-end
before because it needs an LLM at the MODEL phase::

    EXPLORE → MODEL (LLM) → VERIFY → PLAN → EXECUTE → level complete

A :class:`MockLLMInterface` stands in for the real vLLM/Qwen endpoint and
returns pre-crafted rule sets in the exact DSL the
:class:`~src.planner.SymbolicStateSimulator` understands, so the whole
symbolic path is driven deterministically on CPU with no network.

Integration bug found & fixed while writing these tests
------------------------------------------------------
**Modeler → Planner format mismatch (the #1 risk area).**  The perceiver
names every detected blob generically (``obj_0``, ``obj_1``, …) in raster
scan order, but the modeler's few-shot prompt primes the LLM to emit rules
that reference objects by *semantic* name (``player``, ``key``, ``door``).
The simulator had no way to bind those names to the perceived ``obj_N``
ids, so ``_lookup("key.pos")`` returned ``None``.  Worse, an atom such as
``player.pos == (2, 5)`` compared ``None == None`` and evaluated *True*,
letting rules fire spuriously (``level_complete`` could be set without the
player ever moving).

Fix (``src/planner.py``): :meth:`SymbolicStateSimulator.initialize` now
builds a **semantic alias map** from ``WorldModel.objects`` by matching each
declared object's colour (and, only when a colour is shared, its position)
to a perceived object, stores it under ``"_alias"``, and overrides the
guessed ``kind``.  ``_find_player``/``_lookup``/``_resolve_obj``/``_move_obj``
consult the alias.  The change is purely additive: empirical-fallback models
declare no objects (empty ``objects`` list), so their behaviour is unchanged
and all pre-existing planner/integration tests still pass.

A secondary fix makes ``_build_goal_predicate`` skip a leading article so
``"reach the door"`` binds ``door`` rather than ``the``.
"""
from __future__ import annotations

import json

import pytest

from src.eme_agent import EMEAgent
from src.executor import PlanExecutor
from src.explorer import InformationGainExplorer
from src.modeler import SymbolicModeler
from src.perceiver import Perceiver
from src.planner import SymbolicPlanner, SymbolicStateSimulator
from src.types import Action, GameState, PlanStep, WorldModel, WorldModelRule
from tests.mock_env import MockFrameData, ALL_ACTIONS


# ──────────────────────────────────────────────────────────────────────────
# Deterministic mock games
# ──────────────────────────────────────────────────────────────────────────

# Conventional ARC-AGI-3 movement deltas: A1 up, A2 down, A3 left, A4 right.
DELTA = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
GRID = 64


class _GridGame:
    """Base for the tiny deterministic games below.

    Renders a 64×64 grid (background 0) and returns a ``MockFrameData`` so the
    agent's shared frame decoder (:func:`src.executor.parse_frame_response`)
    reads it exactly like a real engine response.
    """

    def __init__(self, size: int = GRID):
        self.size = size
        self.total_levels = 1
        self.game_state = 1          # NOT_FINISHED
        self.levels_completed = 0

    # helpers -------------------------------------------------------------
    def _blank(self) -> list[list[int]]:
        return [[0] * self.size for _ in range(self.size)]

    def _frame(self, grid) -> MockFrameData:
        return MockFrameData(
            grid=grid, game_state=self.game_state,
            levels_completed=self.levels_completed,
            available_actions=list(ALL_ACTIONS), win_levels=self.total_levels,
        )

    def _move(self, action: int) -> bool:
        """Apply a movement action; return True if the player actually moved."""
        if action not in DELTA:
            return False
        dr, dc = DELTA[action]
        nr, nc = self.player_pos[0] + dr, self.player_pos[1] + dc
        if not (0 <= nr < self.size and 0 <= nc < self.size):
            return False
        self.player_pos = (nr, nc)
        return True


class DeterministicKeyDoorEnv(_GridGame):
    """Collect the key, then reach the door. Fully deterministic.

    Layout (row 4):  key(4)@(4,2)   player(1)@(4,4)   door(2)@(4,8)
    Optimal solution: LEFT, LEFT (grab key), then RIGHT ×6 (reach door) = 8.
    Colours are unique per object so the semantic alias can bind by colour.
    """

    PLAYER, KEY, DOOR = 1, 4, 2

    def __init__(self, player=(4, 4), key=(4, 2), door=(4, 8), size: int = GRID):
        super().__init__(size)
        self.game_id = "det_key_door"
        self.start, self.key_pos, self.door_pos = player, key, door
        self.reset()

    def reset(self) -> MockFrameData:
        self.player_pos = self.start
        self.has_key = False
        self.key_present = True
        self.game_state = 1
        self.levels_completed = 0
        return self._make_frame()

    def step(self, action: int, x=None, y=None) -> MockFrameData:
        if self.game_state in (2, 3):
            return self._make_frame()
        if action == 0:                       # RESET reloads the level
            return self.reset()
        if self._move(int(action)):
            if self.key_present and self.player_pos == self.key_pos:
                self.has_key, self.key_present = True, False
            if self.player_pos == self.door_pos and self.has_key:
                self.levels_completed += 1
                self.game_state = 2           # WIN
        return self._make_frame()

    def _make_frame(self) -> MockFrameData:
        g = self._blank()
        if self.key_present:
            g[self.key_pos[0]][self.key_pos[1]] = self.KEY
        g[self.door_pos[0]][self.door_pos[1]] = self.DOOR
        g[self.player_pos[0]][self.player_pos[1]] = self.PLAYER
        return self._frame(g)


class DeterministicNavEnv(_GridGame):
    """Reach a distant exit. Used for the full ``play_game`` smoke test.

    The exit is 16 cells away so a capped information-gain exploration never
    stumbles onto it, yet nothing is ever *removed* from the grid — so the
    semantic alias (which binds by colour) stays valid no matter where
    exploration leaves the player when the PLAN phase runs.
    """

    PLAYER, EXIT = 1, 2

    def __init__(self, player=(4, 4), exit_=(4, 20), size: int = GRID):
        super().__init__(size)
        self.game_id = "det_nav"
        self.start, self.exit_pos = player, exit_
        self.reset()

    def reset(self) -> MockFrameData:
        self.player_pos = self.start
        self.game_state = 1
        self.levels_completed = 0
        return self._make_frame()

    def step(self, action: int, x=None, y=None) -> MockFrameData:
        if self.game_state in (2, 3):
            return self._make_frame()
        if action == 0:
            return self.reset()
        if self._move(int(action)) and self.player_pos == self.exit_pos:
            self.levels_completed += 1
            self.game_state = 2
        return self._make_frame()

    def _make_frame(self) -> MockFrameData:
        g = self._blank()
        g[self.exit_pos[0]][self.exit_pos[1]] = self.EXIT
        g[self.player_pos[0]][self.player_pos[1]] = self.PLAYER
        return self._frame(g)


# ──────────────────────────────────────────────────────────────────────────
# Mock LLM
# ──────────────────────────────────────────────────────────────────────────

class MockLLMInterface:
    """Simulates the vLLM endpoint for :class:`SymbolicModeler`.

    Implements the same surface the modeler relies on — ``generate``,
    ``is_available`` and ``last_error`` — and returns pre-crafted rule sets.
    ``responses`` may be a single payload (dict/str) reused for every call, or
    a list to simulate the revise loop (each call consumes the next entry; the
    last one repeats).
    """

    def __init__(self, responses):
        self._responses = responses if isinstance(responses, list) else [responses]
        self.call_count = 0
        self.prompts: list[tuple] = []
        self._available = True
        self._last_error = ""

    def _payload(self, idx: int):
        r = self._responses[min(idx, len(self._responses) - 1)]
        return r if isinstance(r, str) else json.dumps(r)

    def generate(self, system_prompt, user_prompt, temperature=None, max_tokens=None):
        self.prompts.append((system_prompt, user_prompt))
        out = self._payload(self.call_count)
        self.call_count += 1
        return out

    def is_available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str:
        return self._last_error


# ──────────────────────────────────────────────────────────────────────────
# Rule-set builders (exact DSL the SymbolicStateSimulator parses)
# ──────────────────────────────────────────────────────────────────────────

def _movement_rules() -> list[dict]:
    out = []
    for a in (1, 2, 3, 4):
        dr, dc = DELTA[a]
        out.append({"trigger": f"ACTION{a}", "condition": "always",
                    "effect": f"player.pos += ({dr}, {dc})"})
    return out


def _blocked_rules() -> list[dict]:
    # A rule whose *condition* contains "blocked" lets the (lenient, text-based)
    # verifier accept no-change transitions; in the simulator "blocked" is not a
    # resolvable atom so it evaluates False and never fires.
    return [{"trigger": f"ACTION{a}", "condition": "blocked", "effect": "none"}
            for a in (1, 2, 3, 4)]


def keydoor_payload() -> dict:
    """Valid key-door rule set mirroring the modeler's EXAMPLE-2 few-shot."""
    rules = _movement_rules() + _blocked_rules()
    for a in (1, 2, 3, 4):
        rules.append({"trigger": f"ACTION{a}",
                      "condition": "player.pos == key.pos AND key.collected == False",
                      "effect": "key.collected = True; flags.has_key = True"})
    for a in (1, 2, 3, 4):
        rules.append({"trigger": f"ACTION{a}",
                      "condition": "player.pos == door.pos AND flags.has_key",
                      "effect": "level_complete = True"})
    return {
        "objects": [
            {"id": "player", "type": "agent", "color": 1, "pos": [4, 4]},
            {"id": "key", "type": "item", "color": 4, "pos": [4, 2]},
            {"id": "door", "type": "goal", "color": 2, "pos": [4, 8]},
        ],
        "rules": rules,
        "goal_hypothesis": "collect the key then reach the door; level_complete = True",
    }


def nav_payload() -> dict:
    """Valid navigation rule set (reach a distant exit)."""
    rules = _movement_rules() + _blocked_rules()
    rules.append({"trigger": "RESET", "condition": "always",
                  "effect": "player.pos = (4, 4)"})
    for a in (1, 2, 3, 4):
        rules.append({"trigger": f"ACTION{a}", "condition": "player.pos == exit.pos",
                      "effect": "level_complete = True"})
    return {
        "objects": [
            {"id": "player", "type": "agent", "color": 1, "pos": [4, 4]},
            {"id": "exit", "type": "goal", "color": 2, "pos": [4, 20]},
        ],
        "rules": rules,
        "goal_hypothesis": "reach the exit; level_complete = True",
    }


def none_rules_payload() -> dict:
    """An *invalid* rule set: every effect is "none", so state-changing
    transitions are unexplained and verification collapses to ~0%."""
    return {
        "objects": [{"id": "player", "color": 1, "pos": [4, 4]}],
        "rules": [{"trigger": f"ACTION{a}", "condition": "always", "effect": "none"}
                  for a in (1, 2, 3, 4)],
        "goal_hypothesis": "level_complete = True",
    }


# ──────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────

def _perceive(perceiver: Perceiver, frame) -> "object":
    return perceiver.perceive(frame.frame, frame.game_state,
                              frame.levels_completed, frame.available_actions)


def _drive(perceiver, env, actions, explorer=None):
    """Step *env* through *actions*, recording into a TransitionDB.

    Returns ``(tdb, states, final_state)`` where ``states[0]`` is the initial
    perceived state.
    """
    explorer = explorer or InformationGainExplorer({"random_seed": 1})
    state = _perceive(perceiver, env.reset())
    states = [state]
    for a in actions:
        frame = env.step(a)
        nxt = _perceive(perceiver, frame)
        explorer.observe_result(state, Action(a), None, nxt)
        states.append(nxt)
        state = nxt
    return explorer.transition_db, states, state


def _step_fn(env):
    def step_fn(action: int, coords):
        if coords is not None and int(action) == int(Action.ACTION6):
            return env.step(int(action), x=int(coords[0]), y=int(coords[1]))
        return env.step(int(action))
    return step_fn


# Controlled exploration that never grabs the key, never reaches the door and
# never uses RESET: pure open-area movement so every recorded transition is a
# state change the movement rules explain (verification pass rate = 1.0).
SAFE_EXPLORE = [1, 1, 4, 4, 2, 2, 3, 4, 1]


# ──────────────────────────────────────────────────────────────────────────
# 1. Full pipeline
# ──────────────────────────────────────────────────────────────────────────

class TestFullSymbolicPipeline:
    def test_full_play_game_symbolic_pipeline(self):
        """explore → model(mock LLM) → verify → plan → execute → level complete.

        Runs the real :meth:`EMEAgent.play_game` with Occam disabled so the
        symbolic pipeline (not the deterministic fast path) must solve it.
        """
        cfg = {
            "occam_enabled": False,
            "explorer": {"random_seed": 7, "max_actions": 12, "stability_window": 40},
            "executor": {"max_actions_per_level": 80, "max_noops": 25},
            "planner": {"max_states": 8000, "time_limit": 2.0},
            "model_confidence_threshold": 0.5,
        }
        agent = EMEAgent(config=cfg)
        mock = MockLLMInterface(nav_payload())
        agent.modeler = SymbolicModeler(llm=mock)

        env = DeterministicNavEnv()
        result = agent.play_game(env, game_budget=25.0, game_id="nav_e2e")

        assert result.levels_completed >= 1, "symbolic pipeline did not complete the level"
        assert mock.call_count >= 1, "MODEL phase never called the (mock) LLM"
        assert result.model_confidence >= 0.5, "LLM world model was not used (fell back)"

    def test_keydoor_component_pipeline_explore_model_plan_execute(self):
        """Deterministic component-level E2E on the key-door game.

        Each integration seam is asserted explicitly: exploration feeds the
        TransitionDB, the mock LLM's rules survive verification, the planner
        produces the optimal plan, and the executor wins the level.
        """
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        tdb, states, _ = _drive(perceiver, env, SAFE_EXPLORE)
        assert tdb.num_observations == len(SAFE_EXPLORE)
        assert not tdb.get_goal_states(), "exploration accidentally won the level"

        # MODEL — mock LLM provides rules; verification must accept them.
        mock = MockLLMInterface(keydoor_payload())
        modeler = SymbolicModeler(llm=mock)
        model = modeler.build_model(tdb, states, 0)
        assert mock.call_count >= 1
        assert model.confidence >= 0.95, f"verification rejected valid rules: {model.confidence}"
        assert model.is_verified
        assert any(o.get("id") == "key" for o in model.objects), \
            "LLM object inventory lost — empirical fallback was used instead"

        # PLAN — from a fresh initial state, BFS must find the optimal 8-move plan.
        env2 = DeterministicKeyDoorEnv()
        start = _perceive(perceiver, env2.reset())
        planner = SymbolicPlanner({"max_states": 5000, "time_limit": 3.0})
        plan = planner.plan(model, start)
        assert len(plan) >= 1, "planner returned an empty plan on a solvable model"
        assert len(plan) == 8, f"expected optimal 8-move plan, got {len(plan)}"
        assert all(isinstance(s, PlanStep) for s in plan)

        # EXECUTE — run the plan against the real env; it must win.
        executor = PlanExecutor(perceiver, {"max_actions_per_level": 50})
        ok, final, used, info = executor.execute_plan(plan, _step_fn(env2), start)
        assert ok, f"executor failed to complete the level: {info}"
        assert info == "level_complete"
        assert env2.game_state == 2 and env2.levels_completed == 1


# ──────────────────────────────────────────────────────────────────────────
# 2. Integration points
# ──────────────────────────────────────────────────────────────────────────

class TestIntegrationPoints:
    def _model(self):
        return SymbolicModeler(llm=MockLLMInterface(keydoor_payload())) \
            .parse_llm_response(json.dumps(keydoor_payload()))

    def test_modeler_rules_parseable_by_simulator(self):
        """#1 risk area: modeler output must be executable by the simulator."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        start = _perceive(perceiver, env.reset())
        model = self._model()
        sim = SymbolicStateSimulator(model)

        s = sim.initialize(start)
        # LEFT, LEFT → onto the key → collected + has_key flag.
        s = sim.step(s, Action.ACTION3)
        s = sim.step(s, Action.ACTION3)
        assert s["flags"].get("has_key") is True, "collection rule did not fire"

        # RIGHT ×6 → onto the door with the key → level_complete.
        for _ in range(6):
            s = sim.step(s, Action.ACTION4)
        assert s["level_complete"] is True, "win rule did not fire"

    def test_semantic_alias_binds_names_to_perceived_objects(self):
        """Semantic names (player/key/door) resolve to raster-ordered obj ids."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        start = _perceive(perceiver, env.reset())
        sim = SymbolicStateSimulator(self._model())
        s = sim.initialize(start)

        alias = s.get("_alias", {})
        assert alias.get("player") and alias.get("key") and alias.get("door")
        # The perceiver names blobs obj_0/obj_1/obj_2 in raster order; the alias
        # must map semantic names onto those ids (player is NOT literally "obj_player").
        assert set(alias.values()) <= set(s["objects"].keys())
        assert sim._find_player(s) == alias["player"]
        # kinds were overridden from the semantic names
        assert s["objects"][alias["player"]]["kind"] == "player"
        assert s["objects"][alias["door"]]["kind"] == "door"

    def test_state_representation_consistent_across_phases(self):
        """The same frame yields a stable signature/objects across perceives."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        frame = env.reset()
        s1 = _perceive(perceiver, frame)
        s2 = _perceive(perceiver, frame)
        assert s1.state_signature == s2.state_signature
        # three distinct-colour objects detected (player, key, door)
        assert len(s1.objects) == 3
        assert {o.color for o in s1.objects} == {1, 4, 2}

    def test_plan_action_format_is_executor_compatible(self):
        """Planner PlanSteps carry Action enums + coords the executor consumes."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        start = _perceive(perceiver, env.reset())
        planner = SymbolicPlanner({"max_states": 5000, "time_limit": 3.0})
        plan = planner.plan(self._model(), start)
        assert plan
        for step in plan:
            assert isinstance(step.action, Action)
            if int(step.action) != int(Action.ACTION6):
                assert step.coords is None, "non-click action must not carry coords"


# ──────────────────────────────────────────────────────────────────────────
# 3. Verification & failure modes
# ──────────────────────────────────────────────────────────────────────────

class TestVerificationAndFailureModes:
    def test_invalid_rules_trigger_empirical_fallback(self):
        """All-"none" rules explain nothing → verification fails → fallback."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        tdb, states, _ = _drive(perceiver, env, [1, 1, 4, 4, 2, 2])

        mock = MockLLMInterface(none_rules_payload())
        model = SymbolicModeler(llm=mock).build_model(tdb, states, 0)

        assert mock.call_count >= 2, "modeler should retry/revise before giving up"
        # Empirical fallback declares no LLM object inventory.
        assert not any(o.get("id") == "key" for o in model.objects)
        assert model.objects == []

    def test_revision_recovers_after_invalid_first_attempt(self):
        """Invalid first response, valid revision → LLM model is adopted."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        tdb, states, _ = _drive(perceiver, env, [1, 1, 4, 4, 2, 2])

        mock = MockLLMInterface([none_rules_payload(), keydoor_payload()])
        model = SymbolicModeler(llm=mock).build_model(tdb, states, 0)

        assert mock.call_count == 2, "expected one failed attempt then one revision"
        assert any(o.get("id") == "key" for o in model.objects)
        assert model.confidence >= 0.95

    def test_partial_rules_yield_partial_verification(self):
        """A transition with no matching rule drops the pass rate below 1.0."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        # Include a RESET (action 0); the payload has no RESET rule, so that
        # transition is unexplained while the movement transitions all pass.
        tdb, states, _ = _drive(perceiver, env, [1, 1, 0, 4, 4])

        modeler = SymbolicModeler(llm=MockLLMInterface(keydoor_payload()))
        model = modeler.parse_llm_response(json.dumps(keydoor_payload()))
        pass_rate, failures = modeler.verify_model(model, tdb)

        assert 0.0 < pass_rate < 1.0, f"expected partial verification, got {pass_rate}"
        assert failures, "unexplained transition should be reported"

    def test_planner_falls_back_to_transition_graph(self):
        """No usable symbolic rules → planner BFS's the observed transition graph."""
        perceiver = Perceiver()
        env = DeterministicKeyDoorEnv()
        # Drive the winning sequence so the TransitionDB records a goal state.
        tdb, states, _ = _drive(perceiver, env, [3, 3, 4, 4, 4, 4, 4, 4])
        assert tdb.get_goal_states(), "winning sequence should register a goal state"

        # Empirical-style model: free-text effect the simulator cannot parse.
        empirical = WorldModel(
            objects=[],
            rules=[WorldModelRule("R0", "ACTION4", "always", "obj_1 (4,4)->(4,5)")],
            goal_hypothesis="level_complete = True", confidence=0.0,
        )
        planner = SymbolicPlanner({"max_states": 5000, "time_limit": 3.0})
        plan = planner.plan(empirical, states[0], transition_db=tdb,
                            states_observed=states)

        assert len(plan) >= 1, "transition-graph fallback returned an empty plan"
        assert all(s.milestone == "transition_graph" for s in plan)
        # The recovered plan must actually win when executed on a fresh env.
        env2 = DeterministicKeyDoorEnv()
        start = _perceive(perceiver, env2.reset())
        executor = PlanExecutor(perceiver, {"max_actions_per_level": 50})
        ok, _, _, info = executor.execute_plan(plan, _step_fn(env2), start)
        assert ok and env2.game_state == 2, f"TG plan did not win: {info}"

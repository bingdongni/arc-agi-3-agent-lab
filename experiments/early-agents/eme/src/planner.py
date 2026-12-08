"""EME Symbolic Planner.

Finds *optimal* (shortest) action sequences on a verified symbolic world
model.  Because the search runs entirely on the abstract object-level
representation (not on raw 64x64 grids), the state space is orders of
magnitude smaller than pixel-space and BFS / A* are essentially free
computationally - no GPU, no LLM calls.

Why shortest matters
--------------------
The ARC-AGI-3 scoring formula is

    s_k = min(115, (h_k / a_k)^2 * 100)

where ``h_k`` is the human baseline action count and ``a_k`` the agent's
count for level ``k``.  The score is *quadratic* in the inverse action
count, so halving the number of actions multiplies the score by four.
A BFS plan that finds the true shortest path therefore maximises the
score directly.

Search strategy
---------------
1. **BFS** - guaranteed shortest, used when the symbolic state space is
   tractable (``<= PLANNER_MAX_STATES``).
2. **A*** - Manhattan-distance heuristic; used when BFS exceeds limits.
3. **Hierarchical** - decompose into milestones (collect key -> reach
   exit) when A* still cannot reach the goal directly.
4. **Greedy** - safe fallback that always terminates.

The planner is pure standard-library Python.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
import time
from collections import deque
from typing import Callable, Optional

from .config import (
    PLANNER_HIERARCHY_THRESHOLD,
    PLANNER_MAX_STATES,
    PLANNER_TIME_LIMIT,
)
from .types import Action, GameState, PlanStep, State, Transition, WorldModel, WorldModelRule

# ──────────────────────────────────────────────────────────────────────────
# Module-level helpers
# ──────────────────────────────────────────────────────────────────────────

# Movement deltas keyed by the conventional direction names that may appear
# in rule effects.  ARC-AGI-3 actions 1-4 are typically U/D/L/R.
_NAMED_DELTAS: dict[str, tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

# Default action -> movement delta when the world model only says
# "ACTION1 moves the player" without an explicit vector.  This mirrors the
# common ARC-AGI-3 layout.
_DEFAULT_ACTION_DELTAS: dict[int, tuple[int, int]] = {
    int(Action.ACTION1): (-1, 0),   # up
    int(Action.ACTION2): (1, 0),    # down
    int(Action.ACTION3): (0, -1),   # left
    int(Action.ACTION4): (0, 1),    # right
}

# Regexes for parsing rule effect strings.
_RE_POS_DELTA = re.compile(
    r"(?P<obj>[\w.]+)\.pos\s*\+=\s*\(\s*(?P<dr>-?\d+)\s*,\s*(?P<dc>-?\d+)\s*\)"
)
_RE_POS_SET = re.compile(
    r"(?P<obj>[\w.]+)\.pos\s*=\s*\(\s*(?P<dr>-?\d+)\s*,\s*(?P<dc>-?\d+)\s*\)"
)
_RE_POS_DIR = re.compile(
    r"(?P<obj>[\w.]+)\.pos\s*\+=\s*(?P<dir>UP|DOWN|LEFT|RIGHT)", re.IGNORECASE
)
_RE_BOOL_PROP = re.compile(
    r"(?P<obj>[\w.]+)\.(?P<prop>collected|walkable|alive|destroyed|open|locked)\s*=\s*(?P<val>True|False|true|false)",
    re.IGNORECASE,
)
_RE_STR_PROP = re.compile(
    r"(?P<obj>[\w.]+)\.(?P<prop>state|kind|color)\s*=\s*['\"]?(?P<val>[\w\-]+)['\"]?"
)
_RE_FLAG = re.compile(
    r"flags?\.(?P<flag>\w+)\s*=\s*(?P<val>True|False|true|false)", re.IGNORECASE
)
_RE_LEVEL_DONE = re.compile(r"level_complete\s*=\s*(?P<val>True|False|true|false)", re.IGNORECASE)
_RE_TRIGGER_ACTION = re.compile(r"ACTION[1-7]|RESET", re.IGNORECASE)
_RE_INT_PAIR = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def _truthy(value: object) -> bool:
    """Interpret strings/booleans/integers as truth values consistently."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "open"}
    return bool(value)


def _md5_hex16(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()[:16]


def _canonical_state(state: dict) -> str:
    """Serialize a simulator state dict deterministically for hashing."""
    payload = json.dumps(state, sort_keys=True, default=str)
    return _md5_hex16(payload.encode("utf-8"))


# ──────────────────────────────────────────────────────────────────────────
# SymbolicStateSimulator
# ──────────────────────────────────────────────────────────────────────────

class SymbolicStateSimulator:
    """Simulates state transitions using a :class:`WorldModel`'s rules.

    The simulator state is a plain dict:

        {
            "objects": {obj_id: {"pos": (r, c), "color": int, "state": str,
                                  "collected": bool, "walkable": bool, ...}},
            "flags":   {"has_key": bool, "door_open": bool, ...},
            "level_complete": bool,
        }

    All operations are pure (the input state is never mutated), so the
    planner can hash and cache states safely.
    """

    def __init__(self, world_model: WorldModel):
        self.model = world_model
        # Bucket rules by their triggering action for O(1) dispatch.
        self._rules_by_trigger: dict[int, list[WorldModelRule]] = {}
        for rule in world_model.rules:
            trigger_action = self._parse_trigger(rule.trigger)
            if trigger_action is None:
                continue
            self._rules_by_trigger.setdefault(trigger_action, []).append(rule)

    # ── state initialization ────────────────────────────────────────────

    def initialize(self, state: State) -> dict:
        """Convert a perceived :class:`State` into a simulator state dict.

        The perceiver names objects generically (``obj_0``, ``obj_1``, ...)
        in raster-scan order, but LLM-authored rules reference them by
        *semantic* name (``player``, ``key``, ``door``).  To bridge that gap
        we build an alias map from :attr:`WorldModel.objects` by matching each
        declared object's ``(color, pos)`` to a perceived object, and store it
        under ``"_alias"``.  We also override the guessed ``kind`` for aliased
        objects so goal predicates and heuristics work on semantic kinds.
        """
        objects: dict[str, dict] = {}
        for obj in state.objects:
            objects[obj.obj_id] = {
                "pos": tuple(obj.position),
                "color": int(obj.color),
                "size": int(obj.size),
                "shape": obj.shape_signature,
                "kind": self._guess_kind(obj),
                "collected": False,
                "walkable": True,
                "alive": True,
            }
        alias = self._build_semantic_alias(objects, self.model.objects)
        for sem, oid in alias.items():
            kind = self._kind_from_semantic(sem)
            if kind and oid in objects:
                objects[oid]["kind"] = kind
        return {
            "objects": objects,
            "_alias": alias,
            "flags": {
                "levels_completed": int(state.levels_completed),
            },
            "level_complete": state.game_state == GameState.WIN,
            "available_actions": [int(a) for a in state.available_actions] or list(range(8)),
        }

    @staticmethod
    def _build_semantic_alias(
        sim_objects: dict[str, dict], model_objects: Optional[list]
    ) -> dict[str, str]:
        """Map semantic object names (from the world model) to perceived ids.

        Matching is by **colour first** (robust to objects that moved between
        the moment the LLM saw them and the moment we plan), falling back to
        exact ``(colour, pos)`` only when several perceived objects share a
        colour.  Only unambiguous (single-candidate) matches are aliased so we
        never mis-bind two objects.  Returns ``{}`` when the model declares no
        objects with a resolvable colour (the empirical-fallback case, whose
        ``objects`` list is always empty).
        """
        alias: dict[str, str] = {}
        if not model_objects:
            return alias
        by_color: dict[int, list[str]] = {}
        by_color_pos: dict[tuple, list[str]] = {}
        for oid, o in sim_objects.items():
            try:
                cval = int(o.get("color", -1))
            except (ValueError, TypeError):
                continue
            by_color.setdefault(cval, []).append(oid)
            pos = o.get("pos")
            if pos and len(pos) == 2:
                by_color_pos.setdefault(
                    (cval, (int(pos[0]), int(pos[1]))), []
                ).append(oid)
        for mo in model_objects:
            if not isinstance(mo, dict):
                continue
            sem = mo.get("id") or mo.get("name")
            if not isinstance(sem, str) or not sem:
                continue
            color = mo.get("color")
            if color is None:
                continue
            try:
                cval = int(color)
            except (ValueError, TypeError):
                continue
            cands = by_color.get(cval, [])
            if len(cands) == 1:
                alias[sem.lower()] = cands[0]
            elif len(cands) > 1:
                pos = mo.get("pos") or mo.get("position")
                if pos is not None:
                    try:
                        pkey = (cval, (int(pos[0]), int(pos[1])))
                    except (ValueError, TypeError, IndexError):
                        pkey = None
                    if pkey is not None:
                        pc = by_color_pos.get(pkey, [])
                        if len(pc) == 1:
                            alias[sem.lower()] = pc[0]
        return alias

    @staticmethod
    def _kind_from_semantic(sem: str) -> Optional[str]:
        """Canonical kind for a semantic name (used to override guessed kind)."""
        s = (sem or "").lower()
        for kw in ("player", "agent", "hero", "avatar"):
            if kw in s:
                return "player"
        for kw in ("key", "exit", "door", "goal", "target", "treasure", "coin"):
            if kw in s:
                return kw
        return None

    @staticmethod
    def _resolve_oid(state: dict, name: str) -> Optional[str]:
        """Resolve a (possibly semantic) object name to a perceived obj id."""
        if not name:
            return None
        objs = state.get("objects", {})
        if name in objs:
            return name
        alias = state.get("_alias", {})
        if name in alias:
            return alias[name]
        low = name.lower()
        if low in alias:
            return alias[low]
        return None

    @staticmethod
    def _guess_kind(obj) -> str:
        """Heuristic kind classification used by goal extraction."""
        sid = (obj.obj_id or "").lower()
        for keyword in ("player", "agent", "hero", "avatar"):
            if keyword in sid:
                return "player"
        for keyword in ("key", "exit", "door", "goal", "target", "treasure", "coin"):
            if keyword in sid:
                return keyword
        # Fallback: small bright objects are usually pickups.
        if obj.size <= 2 and obj.color in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
            return "pickup"
        return "block"

    # ── transitions ─────────────────────────────────────────────────────

    def step(self, sim_state: dict, action: Action, coords: Optional[tuple] = None) -> dict:
        """Apply one action and return the next simulator state.

        Always returns a *new* dict - the input is never mutated.
        """
        new_state = self._deep_copy(sim_state)
        action_int = int(action)

        rules = self._rules_by_trigger.get(action_int, [])
        applied_any = False
        for rule in rules:
            if not self._condition_holds(rule.condition, new_state, coords):
                continue
            if self._apply_effect(rule.effect, new_state, action_int, coords):
                applied_any = True

        # If the model has no rule for this action, fall back to a default
        # movement so BFS can still progress on partially-modeled games.
        if not applied_any and action_int in _DEFAULT_ACTION_DELTAS:
            player_id = self._find_player(new_state)
            if player_id is not None:
                dr, dc = _DEFAULT_ACTION_DELTAS[action_int]
                obj = new_state["objects"][player_id]
                obj["pos"] = (obj["pos"][0] + dr, obj["pos"][1] + dc)

        return new_state

    @staticmethod
    def _deep_copy(state: dict) -> dict:
        """Cheap structural copy - object dicts are shallow but distinct."""
        copy = {
            "objects": {k: dict(v) for k, v in state["objects"].items()},
            "flags": dict(state.get("flags", {})),
            "level_complete": bool(state.get("level_complete", False)),
            "available_actions": list(state.get("available_actions", list(range(8)))),
        }
        if "_alias" in state:
            copy["_alias"] = dict(state["_alias"])
        return copy

    # ── action enumeration ──────────────────────────────────────────────

    def get_applicable_actions(
        self, sim_state: dict
    ) -> list[tuple[int, Optional[tuple[int, int]]]]:
        """Yield (action_int, coords_or_None) pairs that may apply here.

        ACTION6 enumerates the positions of every object in the state -
        never all 4096 grid cells - keeping the branching factor small.
        """
        avail = list(sim_state.get("available_actions", list(range(8))))
        out: list[tuple[int, Optional[tuple[int, int]]]] = []
        for a in avail:
            if a == int(Action.ACTION6):
                seen: set[tuple[int, int]] = set()
                for obj in sim_state["objects"].values():
                    pos = tuple(obj["pos"])
                    if pos in seen:
                        continue
                    seen.add(pos)
                    out.append((int(Action.ACTION6), pos))
            else:
                out.append((a, None))
        return out

    # ── goal test ───────────────────────────────────────────────────────

    def is_goal(self, sim_state: dict) -> bool:
        """Default goal test: ``level_complete`` flag is set."""
        return bool(sim_state.get("level_complete", False))

    # ── hashing ─────────────────────────────────────────────────────────

    def state_hash(self, sim_state: dict) -> str:
        """Stable hash for the visited set used by BFS / A*."""
        compact = {
            "o": sorted(
                (
                    k,
                    tuple(v.get("pos", (0, 0))),
                    v.get("collected", False),
                    v.get("alive", True),
                    v.get("state", ""),
                )
                for k, v in sim_state["objects"].items()
            ),
            "f": sorted(sim_state.get("flags", {}).items()),
            "done": bool(sim_state.get("level_complete", False)),
        }
        return _canonical_state(compact)

    # ── trigger / condition / effect parsing ───────────────────────────

    @staticmethod
    def _parse_trigger(trigger: str) -> Optional[int]:
        if not trigger:
            return None
        m = _RE_TRIGGER_ACTION.search(trigger.upper())
        if not m:
            return None
        token = m.group(0)
        if token == "RESET":
            return int(Action.RESET)
        try:
            return int(Action[token])
        except KeyError:
            return None

    def _find_player(self, sim_state: dict) -> Optional[str]:
        oid = self._resolve_oid(sim_state, "player")
        if oid is not None:
            return oid
        for oid, obj in sim_state["objects"].items():
            if obj.get("kind") == "player" or "player" in oid.lower():
                return oid
        return None

    def _condition_holds(
        self, condition: str, state: dict, coords: Optional[tuple]
    ) -> bool:
        """Evaluate a rule condition against the current simulator state.

        Supports a small, forgiving DSL:
            ``True`` / ``False`` / empty           - constant
            ``<obj>.<prop>``                       - truthy lookup
            ``<obj>.<prop> == <literal>``          - equality
            ``<obj>.<prop> != <literal>``          - inequality
            ``flags.<name>``                       - flag truthiness
            ``C1 AND C2`` / ``C1 OR C2``           - simple boolean ops
        Unknown atoms evaluate to ``True`` so partial models keep working.
        """
        if not condition:
            return True
        cond = condition.strip()
        upper = cond.upper()
        if upper in ("TRUE", "ALWAYS"):
            return True
        if upper in ("FALSE", "NEVER"):
            return False
        if " AND " in upper:
            parts = self._split_bool(cond, "AND")
            return all(self._condition_holds(p, state, coords) for p in parts)
        if " OR " in upper:
            parts = self._split_bool(cond, "OR")
            return any(self._condition_holds(p, state, coords) for p in parts)
        return self._eval_atom(cond, state, coords)

    @staticmethod
    def _split_bool(cond: str, op: str) -> list[str]:
        """Case-insensitive split on a boolean keyword."""
        pattern = re.compile(rf"\s+{op}\s+", re.IGNORECASE)
        return [p.strip() for p in pattern.split(cond) if p.strip()]

    def _eval_atom(self, atom: str, state: dict, coords: Optional[tuple]) -> bool:
        atom = atom.strip()
        if not atom:
            return True

        # coords supplied for ACTION6 - support "coords == obj.pos" patterns.
        m_eq = re.match(r"(.+?)\s*(==|!=)\s*(.+)", atom)
        lhs = m_eq.group(1).strip() if m_eq else atom
        rhs = m_eq.group(3).strip() if m_eq else None
        op = m_eq.group(2) if m_eq else None

        lval = self._lookup(lhs, state, coords)
        if rhs is None:
            return _truthy(lval)
        rval = self._lookup(rhs, state, coords)
        if op == "==":
            return lval == rval
        return lval != rval

    def _lookup(self, expr: str, state: dict, coords: Optional[tuple]) -> object:
        """Resolve a dotted expression against the simulator state."""
        expr = expr.strip()
        if expr in ("True", "true"):
            return True
        if expr in ("False", "false"):
            return False
        if expr.lower().startswith("coords"):
            return coords
        parts = expr.split(".")
        head = parts[0].lower()
        if head == "flags" and len(parts) >= 2:
            return state.get("flags", {}).get(parts[1], False)
        if head == "level_complete":
            return state.get("level_complete", False)
        # Object property: <obj>.<prop>[.<sub>]
        obj = state["objects"].get(parts[0])
        if obj is None:
            # Resolve semantic names (e.g. "key", "door") via the alias map.
            oid = self._resolve_oid(state, parts[0])
            if oid is not None:
                obj = state["objects"].get(oid)
        if obj is None:
            # Allow "player.pos" alias resolving to the first player-kind object.
            if parts[0].lower() == "player":
                pid = self._find_player(state)
                if pid is not None:
                    obj = state["objects"].get(pid)
        if obj is None:
            return None
        val = obj
        for p in parts[1:]:
            if isinstance(val, dict):
                val = val.get(p)
            else:
                return None
        return val

    # ── effect application ─────────────────────────────────────────────

    def _apply_effect(
        self, effect: str, state: dict, action_int: int, coords: Optional[tuple]
    ) -> bool:
        """Apply one rule's effect to ``state`` (mutates the copy).

        Returns True if at least one sub-effect was applied.
        """
        if not effect:
            return False
        applied = False
        # Allow multiple effects separated by ';' or ' AND '.
        chunks = re.split(r";|\bAND\b", effect, flags=re.IGNORECASE)
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            applied |= self._apply_one_effect(chunk, state, action_int, coords)
        return applied

    def _apply_one_effect(
        self, eff: str, state: dict, action_int: int, coords: Optional[tuple]
    ) -> bool:
        # 1) level_complete = True
        m = _RE_LEVEL_DONE.search(eff)
        if m:
            state["level_complete"] = _truthy(m.group("val"))
            return True

        # 2) flags.<name> = bool
        m = _RE_FLAG.search(eff)
        if m:
            state.setdefault("flags", {})[m.group("flag")] = _truthy(m.group("val"))
            return True

        # 3) <obj>.pos += (dr, dc)
        m = _RE_POS_DELTA.search(eff)
        if m:
            return self._move_obj(
                state, m.group("obj"), int(m.group("dr")), int(m.group("dc"))
            )

        # 4) <obj>.pos += UP/DOWN/LEFT/RIGHT
        m = _RE_POS_DIR.search(eff)
        if m:
            dr, dc = _NAMED_DELTAS[m.group("dir").upper()]
            return self._move_obj(state, m.group("obj"), dr, dc)

        # 5) <obj>.pos = (r, c)
        m = _RE_POS_SET.search(eff)
        if m:
            obj = self._resolve_obj(state, m.group("obj"))
            if obj is None:
                return False
            obj["pos"] = (int(m.group("dr")), int(m.group("dc")))
            return True

        # 6) <obj>.collected = True (and friends)
        m = _RE_BOOL_PROP.search(eff)
        if m:
            obj = self._resolve_obj(state, m.group("obj"))
            if obj is None:
                return False
            obj[m.group("prop")] = _truthy(m.group("val"))
            return True

        # 7) <obj>.state|kind|color = literal
        m = _RE_STR_PROP.search(eff)
        if m:
            obj = self._resolve_obj(state, m.group("obj"))
            if obj is None:
                return False
            val = m.group("val")
            if m.group("prop") == "color":
                try:
                    val = int(val)
                except ValueError:
                    pass
            obj[m.group("prop")] = val
            return True

        # 8) Bare action effect: "<obj>.move" / "move <obj>" with no delta ->
        #    use the default action delta if available.
        if action_int in _DEFAULT_ACTION_DELTAS:
            target = self._extract_target(eff, state)
            if target is not None:
                dr, dc = _DEFAULT_ACTION_DELTAS[action_int]
                return self._move_obj(state, target, dr, dc)
        return False

    def _resolve_obj(self, state: dict, ref: str) -> Optional[dict]:
        """Resolve ``ref`` to an object dict, supporting dotted prefixes."""
        head = ref.split(".")[0]
        if head in state["objects"]:
            return state["objects"][head]
        oid = self._resolve_oid(state, head)
        if oid is not None:
            return state["objects"].get(oid)
        if head.lower() == "player":
            pid = self._find_player(state)
            if pid:
                return state["objects"].get(pid)
        return None

    def _extract_target(self, effect: str, state: dict) -> Optional[str]:
        """Pull the first known object id out of an effect string."""
        for oid in state["objects"]:
            if oid in effect:
                return oid
        if "player" in effect.lower():
            return self._find_player(state)
        return None

    def _move_obj(self, state: dict, ref: str, dr: int, dc: int) -> bool:
        head = ref.split(".")[0]
        obj = state["objects"].get(head)
        if obj is None:
            oid = self._resolve_oid(state, head)
            if oid is not None:
                obj = state["objects"].get(oid)
        if obj is None:
            for oid, o in state["objects"].items():
                if o.get("kind") == "player" and head.lower() == "player":
                    obj = o
                    break
        if obj is None:
            return False
        r, c = obj["pos"]
        obj["pos"] = (r + dr, c + dc)
        return True


# ──────────────────────────────────────────────────────────────────────────
# SymbolicPlanner
# ──────────────────────────────────────────────────────────────────────────

class SymbolicPlanner:
    """Plans optimal action sequences on a verified symbolic world model."""

    def __init__(self, config: Optional[dict] = None):
        cfg = config or {}
        self.max_states: int = int(cfg.get("max_states", PLANNER_MAX_STATES))
        self.time_limit: float = float(cfg.get("time_limit", PLANNER_TIME_LIMIT))
        self.hierarchy_threshold: int = int(
            cfg.get("hierarchy_threshold", PLANNER_HIERARCHY_THRESHOLD)
        )
        self.max_greedy_steps: int = int(cfg.get("max_greedy_steps", 50))
        # Cheap memo of compiled goal predicates keyed by goal string.
        self._goal_cache: dict[str, Callable[[dict], bool]] = {}
        # Transition-graph planner for fallback when symbolic model fails.
        self._transition_graph_planner = TransitionGraphPlanner(
            time_limit=float(cfg.get("tg_time_limit", 5.0))
        )

    # ── public entry point ─────────────────────────────────────────────

    def plan(
        self,
        world_model: WorldModel,
        current_state: State,
        goal_condition: Optional[str] = None,
        time_budget: Optional[float] = None,
        transition_db=None,
        states_observed: Optional[list] = None,
    ) -> list[PlanStep]:
        """Find an optimal (or best-effort) plan to the goal.

        Strategy ladder: BFS -> A* -> hierarchical -> greedy -> transition-graph.
        Returns ``[]`` if even the transition-graph fallback cannot find a path.

        ``time_budget`` (seconds) caps the *aggregate* wall clock spent across
        every search stage. When omitted the planner's own ``time_limit`` is
        used. This matters because the ladder runs up to four searches in
        sequence; without a shared deadline each stage would independently
        burn the full ``time_limit`` and the worst case would be ~4x the
        intended cap, blowing straight through the caller's PLAN phase budget.

        Parameters
        ----------
        transition_db : TransitionDB, optional
            When provided and all symbolic strategies fail, the planner falls
            back to BFS on the observed transition graph.
        states_observed : list[State], optional
            Chronologically ordered states used to identify goal states for
            the transition-graph fallback.
        """
        sim = SymbolicStateSimulator(world_model)
        start = sim.initialize(current_state)
        goal_str = goal_condition or world_model.goal_hypothesis or ""
        goal_test = self._compile_goal(goal_str, sim)

        # Already at the goal?
        if goal_test(start):
            return []

        # Single shared deadline for the whole strategy ladder.
        if time_budget is None:
            total_budget = self.time_limit
        else:
            total_budget = max(0.05, min(self.time_limit, float(time_budget)))
        deadline = time.time() + total_budget

        # Decide whether the symbolic ladder is worth running at all.
        # Empirical fallback models encode free-text change descriptions
        # (e.g. "obj_0 (3,4)→(3,5)") that the SymbolicStateSimulator cannot
        # parse. Running BFS/A* on them only triggers the default-movement
        # fallback, which explores a FAKE state space that never satisfies the
        # goal test — burning the entire PLAN budget for nothing. When the
        # model has no executable symbolic rules we skip straight to the
        # transition-graph strategy, which plans on REAL observed transitions.
        if self._has_usable_symbolic_rules(world_model):
            # 1) BFS - shortest path, but capped.
            plan = self.bfs_plan(world_model, start, goal_test, deadline)
            if plan:
                return plan

            # 2) A* with Manhattan heuristic toward the inferred target.
            if time.time() < deadline:
                target = self._infer_target_object(world_model, start)
                heuristic = self._make_heuristic(target)
                plan = self.astar_plan(world_model, start, goal_test, heuristic, deadline)
                if plan:
                    return plan

            # 3) Hierarchical decomposition into milestones.
            if time.time() < deadline:
                plan = self.hierarchical_plan(
                    world_model, current_state, goal_str, deadline
                )
                if plan:
                    return plan

            # 4) Greedy fallback - never returns more than max_greedy_steps.
            plan = self.greedy_plan(
                world_model, current_state, goal_str, self.max_greedy_steps, deadline
            )
            if plan:
                return plan

        # 5) Transition-graph planner (uses observed data directly). This is
        #    the PRIMARY path for empirical models and the fallback for
        #    symbolic ones whose searches came up empty.
        if self._transition_graph_planner and transition_db is not None:
            tg_plan = self._try_transition_graph_plan(
                transition_db, current_state, states_observed, deadline
            )
            if tg_plan:
                return tg_plan

        # 6) Final fallback: no goal is known yet, so steer toward the
        #    frontier (states with unprobed outgoing edges) to deepen the
        #    explored graph instead of returning an empty plan.
        if self._transition_graph_planner and transition_db is not None:
            tg_novel = self._try_frontier_seeking(
                transition_db, current_state, states_observed, deadline
            )
            if tg_novel:
                return tg_novel

        return []

    # ── BFS ────────────────────────────────────────────────────────────

    def bfs_plan(
        self,
        world_model: WorldModel,
        start_state: dict,
        goal_test: Callable[[dict], bool],
        deadline: Optional[float] = None,
    ) -> list[PlanStep]:
        """Breadth-first search over symbolic states; returns shortest plan."""
        sim = SymbolicStateSimulator(world_model)
        if deadline is None:
            deadline = time.time() + self.time_limit
        start_hash = sim.state_hash(start_state)
        visited: set[str] = {start_hash}
        # Each queue item: (state, path-of-(action,coords))
        queue: deque[tuple[dict, list[tuple[int, Optional[tuple]]]]] = deque()
        queue.append((start_state, []))

        while queue:
            if len(visited) > self.max_states:
                return []  # state space too large - escalate to A*
            if time.time() > deadline:
                return []
            state, path = queue.popleft()
            for action_int, coords in sim.get_applicable_actions(state):
                nxt = sim.step(state, Action(action_int), coords)
                h = sim.state_hash(nxt)
                if h in visited:
                    continue
                new_path = path + [(action_int, coords)]
                if goal_test(nxt):
                    return self._path_to_plan(new_path)
                visited.add(h)
                queue.append((nxt, new_path))
        return []

    # ── A* ─────────────────────────────────────────────────────────────

    def astar_plan(
        self,
        world_model: WorldModel,
        start_state: dict,
        goal_test: Callable[[dict], bool],
        heuristic: Callable[[dict], float],
        deadline: Optional[float] = None,
    ) -> list[PlanStep]:
        """A* search using ``heuristic`` for larger state spaces."""
        sim = SymbolicStateSimulator(world_model)
        if deadline is None:
            deadline = time.time() + self.time_limit
        start_hash = sim.state_hash(start_state)
        g_score: dict[str, float] = {start_hash: 0.0}
        came_from: dict[str, tuple[str, int, Optional[tuple]]] = {}
        # priority queue items: (f, tie_breaker, state_hash, state_dict)
        counter = 0
        open_heap: list[tuple[float, int, str, dict]] = [
            (heuristic(start_state), counter, start_hash, start_state)
        ]
        closed: set[str] = set()
        expanded = 0

        while open_heap:
            if expanded > self.max_states:
                return []
            if time.time() > deadline:
                return []
            _f, _tb, h, state = heapq.heappop(open_heap)
            if h in closed:
                continue
            closed.add(h)
            expanded += 1
            if goal_test(state):
                return self._reconstruct_plan(h, came_from)
            base_g = g_score[h]
            for action_int, coords in sim.get_applicable_actions(state):
                nxt = sim.step(state, Action(action_int), coords)
                nh = sim.state_hash(nxt)
                if nh in closed:
                    continue
                tentative_g = base_g + 1.0
                if tentative_g < g_score.get(nh, float("inf")):
                    g_score[nh] = tentative_g
                    came_from[nh] = (h, action_int, coords)
                    counter += 1
                    heapq.heappush(
                        open_heap,
                        (tentative_g + heuristic(nxt), counter, nh, nxt),
                    )
        return []

    def _reconstruct_plan(
        self, goal_hash: str, came_from: dict[str, tuple[str, int, Optional[tuple]]]
    ) -> list[PlanStep]:
        path: list[tuple[int, Optional[tuple]]] = []
        cur = goal_hash
        while cur in came_from:
            parent, action_int, coords = came_from[cur]
            path.append((action_int, coords))
            cur = parent
        path.reverse()
        return self._path_to_plan(path)

    @staticmethod
    def _path_to_plan(path: list[tuple[int, Optional[tuple]]]) -> list[PlanStep]:
        return [
            PlanStep(action=Action(a), coords=c, milestone=None)
            for (a, c) in path
        ]

    # ── Hierarchical ───────────────────────────────────────────────────

    def hierarchical_plan(
        self,
        world_model: WorldModel,
        current_state: State,
        goal_condition: str,
        deadline: Optional[float] = None,
    ) -> list[PlanStep]:
        """Decompose a complex goal into milestones and plan to each.

        Milestones are derived from the goal string and the world model's
        object inventory: e.g. ``"reach exit with key"`` becomes
        ``[reach key, pick up key, reach exit]``.
        """
        sim = SymbolicStateSimulator(world_model)
        if deadline is None:
            deadline = time.time() + self.time_limit
        milestones = self._extract_milestones(goal_condition, world_model)
        if not milestones:
            return []

        plan: list[PlanStep] = []
        state_obj = current_state
        sim_state = sim.initialize(current_state)

        for ms_name, ms_test in milestones:
            # BFS to this milestone with a tighter cap.
            sub_plan = self._bfs_to_predicate(
                sim, sim_state, ms_test, self.max_states // 2, deadline
            )
            if sub_plan is None:
                # Could not reach milestone -> bail out, let greedy take over.
                return plan
            for step in sub_plan:
                step.milestone = ms_name
            plan.extend(sub_plan)
            # Roll the simulated state forward.
            for step in sub_plan:
                sim_state = sim.step(sim_state, step.action, step.coords)
            # ``state_obj`` is no longer accurate w.r.t. real perception, but
            # we only need it as a typing placeholder for downstream callers.
            state_obj = state_obj
        return plan

    def _bfs_to_predicate(
        self,
        sim: SymbolicStateSimulator,
        start_state: dict,
        predicate: Callable[[dict], bool],
        cap: int,
        deadline: Optional[float] = None,
    ) -> Optional[list[PlanStep]]:
        """Helper: bounded BFS to a custom predicate. Returns None on failure."""
        if deadline is None:
            deadline = time.time() + self.time_limit
        start_hash = sim.state_hash(start_state)
        visited: set[str] = {start_hash}
        queue: deque[tuple[dict, list[tuple[int, Optional[tuple]]]]] = deque()
        queue.append((start_state, []))
        while queue:
            if len(visited) > cap or time.time() > deadline:
                return None
            state, path = queue.popleft()
            for action_int, coords in sim.get_applicable_actions(state):
                nxt = sim.step(state, Action(action_int), coords)
                h = sim.state_hash(nxt)
                if h in visited:
                    continue
                new_path = path + [(action_int, coords)]
                if predicate(nxt):
                    return self._path_to_plan(new_path)
                visited.add(h)
                queue.append((nxt, new_path))
        return None

    def _extract_milestones(
        self, goal_condition: str, world_model: WorldModel
    ) -> list[tuple[str, Callable[[dict], bool]]]:
        """Build (name, predicate) pairs from the goal string + model."""
        text = (goal_condition or "").lower()
        milestones: list[tuple[str, Callable[[dict], bool]]] = []
        kinds = {obj.get("kind", "").lower() for obj in self._model_objects(world_model)}

        # Detect "pick up X" / "collect X" mentions.
        for pickup in ("key", "coin", "treasure", "pickup"):
            if pickup in kinds or pickup in text:
                milestones.append(
                    (f"reach_{pickup}", self._make_reach_predicate(pickup))
                )
                if pickup in text and ("collect" in text or "pick" in text or "grab" in text or "with" in text):
                    milestones.append(
                        (f"collect_{pickup}", self._make_collected_predicate(pickup))
                    )
        # Final destination is usually "exit" or "goal".
        for dest in ("exit", "goal", "target", "door"):
            if dest in kinds or dest in text:
                milestones.append((f"reach_{dest}", self._make_reach_predicate(dest)))
                break

        # If we extracted only "reach" milestones, also append the level
        # complete predicate so the plan ends with a verified win state.
        if milestones:
            milestones.append(("level_complete", lambda s: bool(s.get("level_complete"))))
        return milestones

    @staticmethod
    def _model_objects(world_model: WorldModel) -> list[dict]:
        return world_model.objects or []

    @staticmethod
    def _make_reach_predicate(kind: str) -> Callable[[dict], bool]:
        def pred(state: dict) -> bool:
            player_pos = None
            target_pos = None
            for obj in state["objects"].values():
                if obj.get("kind") == "player":
                    player_pos = obj.get("pos")
                elif obj.get("kind") == kind:
                    target_pos = obj.get("pos")
            if player_pos is None or target_pos is None:
                return False
            return abs(player_pos[0] - target_pos[0]) + abs(player_pos[1] - target_pos[1]) <= 1
        return pred

    @staticmethod
    def _make_collected_predicate(kind: str) -> Callable[[dict], bool]:
        def pred(state: dict) -> bool:
            return any(
                obj.get("kind") == kind and obj.get("collected")
                for obj in state["objects"].values()
            )
        return pred

    # ── Greedy ─────────────────────────────────────────────────────────

    def greedy_plan(
        self,
        world_model: WorldModel,
        current_state: State,
        goal_condition: str,
        max_steps: int = 50,
        deadline: Optional[float] = None,
    ) -> list[PlanStep]:
        """Fallback: descend the heuristic gradient one step at a time."""
        sim = SymbolicStateSimulator(world_model)
        sim_state = sim.initialize(current_state)
        goal_test = self._compile_goal(goal_condition, sim)
        target = self._infer_target_object(world_model, sim_state)
        heuristic = self._make_heuristic(target)

        plan: list[PlanStep] = []
        seen: set[str] = {sim.state_hash(sim_state)}
        for _ in range(max_steps):
            if deadline is not None and time.time() >= deadline:
                break
            if goal_test(sim_state):
                break
            best_score = heuristic(sim_state)
            best_action: Optional[tuple[int, Optional[tuple]]] = None
            best_next: Optional[dict] = None
            for action_int, coords in sim.get_applicable_actions(sim_state):
                nxt = sim.step(sim_state, Action(action_int), coords)
                h = sim.state_hash(nxt)
                if h in seen:
                    continue
                score = heuristic(nxt)
                if score < best_score:
                    best_score = score
                    best_action = (action_int, coords)
                    best_next = nxt
            if best_action is None or best_next is None:
                break
            plan.append(PlanStep(action=Action(best_action[0]), coords=best_action[1]))
            seen.add(sim.state_hash(best_next))
            sim_state = best_next
        return plan

    # ── Transition-graph fallback ────────────────────────────────────────

    def _try_transition_graph_plan(
        self,
        transition_db,
        current_state: State,
        states_observed: Optional[list],
        deadline: float,
    ) -> list[PlanStep]:
        """Attempt a plan using only observed transitions (no world model).

        Used as the final fallback when BFS/A*/hierarchical/greedy all fail
        (typically because the empirical model has free-text rules that the
        SymbolicStateSimulator cannot parse).
        """
        remaining = deadline - time.time()
        if remaining <= 0:
            return []

        tgp = self._transition_graph_planner
        # Temporarily reduce TGP time limit to respect our deadline.
        old_limit = tgp.time_limit
        tgp.time_limit = min(old_limit, remaining)
        try:
            state_graph = transition_db.get_state_graph()
            if not state_graph:
                return []

            # Identify goal states. Priority order:
            #   1. TransitionDB._goal_states — explicitly tracked on every
            #      level-up / WIN transition (and seeded by Occam solves), so
            #      it is the most reliable and complete source.
            #   2. states_observed — compare levels_completed across the
            #      chronological State history (covers goals seen this level).
            #   3. change_description parsing — fragile last resort.
            goal_states: set[str] = set()
            get_goals = getattr(transition_db, "get_goal_states", None)
            if callable(get_goals):
                goal_states = set(get_goals())
            if not goal_states and states_observed:
                goal_states = tgp.find_goal_states_from_states(states_observed)
            if not goal_states:
                # Fall back to parsing transition descriptions.
                goal_states = tgp.find_goal_states(
                    transition_db.get_all_transitions()
                )
            if not goal_states:
                return []

            current_sig = current_state.state_signature
            plan = tgp.plan(state_graph, current_sig, goal_states)
            return plan
        finally:
            tgp.time_limit = old_limit

    def _try_frontier_seeking(
        self,
        transition_db,
        current_state: State,
        states_observed: Optional[list],
        deadline: float,
    ) -> list[PlanStep]:
        """Steer toward the frontier when no goal state is known yet.

        Final fallback for :meth:`plan`: if exploration has not discovered a
        level completion, there is no goal to BFS toward. Rather than return
        an empty plan (which drops the agent into uninformed random play),
        navigate to the nearest *frontier* state — one that still has an
        outgoing edge to a state we have reached but never probed. Deepening
        the explored graph this way makes it far more likely that the next
        exploration round stumbles onto a win, which then seeds
        ``TransitionDB._goal_states`` for future planning.
        """
        remaining = deadline - time.time()
        if remaining <= 0:
            return []

        tgp = self._transition_graph_planner
        old_limit = tgp.time_limit
        tgp.time_limit = min(old_limit, remaining)
        try:
            state_graph = transition_db.get_state_graph()
            if not state_graph:
                return []

            # "Visited" = states that have been probed (have ≥1 outgoing edge
            # recorded). A frontier is therefore a state that leads to a node
            # we reached but never expanded — exactly the edge of known space.
            visited = set(state_graph.keys())
            if states_observed:
                for s in states_observed:
                    sig = getattr(s, "state_signature", None)
                    if sig:
                        visited.add(sig)

            current_sig = current_state.state_signature
            return tgp.plan_to_novel(state_graph, current_sig, visited)
        finally:
            tgp.time_limit = old_limit

    @staticmethod
    def _has_usable_symbolic_rules(world_model: WorldModel) -> bool:
        """True when *world_model* has ≥1 rule the simulator can execute.

        The :class:`SymbolicStateSimulator` only understands effects that
        match its grammar (``pos += (dr, dc)``, ``level_complete = True``,
        ``flags.x = bool``, ``obj.collected = True``, ...). Empirical fallback
        models instead store free-text change descriptions (``"obj_0
        (3,4)→(3,5)"``, ``"none"``), which match none of those patterns. On
        such a model BFS/A* degrade to the default-movement fallback and
        explore a fictitious state space that never reaches the goal, wasting
        the whole PLAN budget. Detecting this up front lets :meth:`plan` skip
        directly to the (reliable) transition-graph strategy.
        """
        if not world_model or not world_model.rules:
            return False
        symbolic_patterns = (
            _RE_LEVEL_DONE, _RE_FLAG, _RE_POS_DELTA, _RE_POS_DIR,
            _RE_POS_SET, _RE_BOOL_PROP, _RE_STR_PROP,
        )
        placeholder_effects = {"none", "no_change", "state_change", ""}
        for rule in world_model.rules:
            eff = (rule.effect or "").strip()
            if eff.lower() in placeholder_effects:
                continue
            for pat in symbolic_patterns:
                if pat.search(eff):
                    return True
        return False

    # ── Rule application (public API for the executor) ─────────────────

    def apply_rules(
        self,
        world_model: WorldModel,
        state: dict,
        action: Action,
        coords: Optional[tuple] = None,
    ) -> dict:
        """Public helper: simulate one transition under ``world_model``."""
        sim = SymbolicStateSimulator(world_model)
        return sim.step(state, action, coords)

    # ── Goal handling ──────────────────────────────────────────────────

    def extract_goal_from_model(
        self, world_model: WorldModel
    ) -> Callable[[dict], bool]:
        """Compile ``world_model.goal_hypothesis`` into a callable predicate."""
        sim = SymbolicStateSimulator(world_model)
        return self._compile_goal(world_model.goal_hypothesis, sim)

    def _compile_goal(
        self, goal_str: str, sim: SymbolicStateSimulator
    ) -> Callable[[dict], bool]:
        if goal_str in self._goal_cache:
            return self._goal_cache[goal_str]
        predicate = self._build_goal_predicate(goal_str, sim)
        self._goal_cache[goal_str] = predicate
        return predicate

    def _build_goal_predicate(
        self, goal_str: str, sim: SymbolicStateSimulator
    ) -> Callable[[dict], bool]:
        text = (goal_str or "").strip().lower()
        if not text:
            return sim.is_goal

        # Direct symbolic forms.
        if "level_complete" in text and "=" not in text:
            return lambda s: bool(s.get("level_complete")) or sim.is_goal(s)
        if re.search(r"level_complete\s*=\s*true", text):
            return lambda s: bool(s.get("level_complete"))

        # "reach <kind>" / "touch <kind>" / "arrive at <kind>"
        # Skip a leading article so "reach the door" binds "door", not "the".
        m = re.search(r"(reach|touch|arrive|get to|move to)\s+(?:the\s+|a\s+|an\s+)?(\w+)", text)
        if m:
            return self._make_reach_predicate(m.group(2))
        # "collect <kind>" / "pick up <kind>" / "grab <kind>"
        m = re.search(r"(collect|pick up|grab|take)\s+(?:the\s+|a\s+|an\s+)?(\w+)", text)
        if m:
            return self._make_collected_predicate(m.group(2))
        # "open <kind>"
        m = re.search(r"open\s+(\w+)", text)
        if m:
            kind = m.group(1)
            return lambda s: any(
                o.get("kind") == kind and (o.get("state") == "open" or o.get("open"))
                for o in s["objects"].values()
            )

        # Default: any flag set, or level_complete.
        def loose(s: dict) -> bool:
            if s.get("level_complete"):
                return True
            return any(_truthy(v) for k, v in s.get("flags", {}).items() if k != "levels_completed")
        return loose

    # ── Heuristics ─────────────────────────────────────────────────────

    def _infer_target_object(self, world_model: WorldModel, sim_state: dict) -> Optional[str]:
        """Pick the most plausible goal object id from the current state."""
        priority = ("exit", "goal", "target", "door", "treasure", "key", "coin", "pickup")
        for kind in priority:
            for oid, obj in sim_state["objects"].items():
                if obj.get("kind") == kind and not obj.get("collected"):
                    return oid
        return None

    def _make_heuristic(self, target_id: Optional[str]) -> Callable[[dict], float]:
        """Manhattan distance from the player to ``target_id``."""
        if target_id is None:
            return lambda s: 0.0

        def h(state: dict) -> float:
            objs = state["objects"]
            target = objs.get(target_id)
            player = None
            for o in objs.values():
                if o.get("kind") == "player":
                    player = o
                    break
            if target is None or player is None:
                return 0.0
            if target.get("collected"):
                return 0.0
            tr, tc = target["pos"]
            pr, pc = player["pos"]
            return float(abs(tr - pr) + abs(tc - pc))
        return h

    # ── Score / replanning helpers ────────────────────────────────────

    def estimate_plan_length(self, plan: list[PlanStep]) -> int:
        """Number of actions in ``plan`` (used for score estimation)."""
        return len(plan)

    def replan_from_state(
        self,
        world_model: WorldModel,
        current_state: State,
        remaining_plan: list[PlanStep],
        time_budget: Optional[float] = None,
        transition_db=None,
    ) -> list[PlanStep]:
        """After a deviation, decide whether to keep or rebuild the plan.

        Fast path: simulate ``remaining_plan`` from ``current_state`` and
        check whether the model still expects to reach the goal.  If yes,
        the existing plan is reused (no extra search).  Otherwise a fresh
        plan is generated via :meth:`plan`.
        """
        if not remaining_plan:
            return self.plan(world_model, current_state, time_budget=time_budget,
                             transition_db=transition_db)

        sim = SymbolicStateSimulator(world_model)
        goal_test = self._compile_goal(world_model.goal_hypothesis, sim)
        sim_state = sim.initialize(current_state)
        for step in remaining_plan:
            sim_state = sim.step(sim_state, step.action, step.coords)
        if goal_test(sim_state):
            return list(remaining_plan)
        return self.plan(world_model, current_state, time_budget=time_budget,
                         transition_db=transition_db)


# ──────────────────────────────────────────────────────────────────────────
# TransitionGraphPlanner
# ──────────────────────────────────────────────────────────────────────────

class TransitionGraphPlanner:
    """Plans using ONLY observed state transitions (no world model needed).

    Builds a graph from TransitionDB where:
    - Nodes = state_signatures
    - Edges = (action, coords) that were OBSERVED to transition between states

    Then does BFS from current state to any "goal state" (a state where
    levels_completed increased, or game_state == WIN).

    Limitations:
    - Can only find paths through PREVIOUSLY VISITED states
    - If exploration didn't reach the goal, no plan exists

    Advantages:
    - GUARANTEED correct (transitions were actually observed)
    - Works without LLM
    - Fast (simple graph BFS)
    - Provides a baseline plan that can be improved by symbolic planner
    """

    def __init__(self, time_limit: float = 5.0):
        self.time_limit = time_limit

    def plan(
        self,
        state_graph: dict[str, list[tuple[Action, Optional[tuple], str]]],
        current_state_sig: str,
        goal_states: set[str],
    ) -> list[PlanStep]:
        """BFS from current_state_sig to any state in goal_states.

        Args:
            state_graph: dict mapping state_sig → [(action, coords, next_state_sig), ...]
                        (from TransitionDB.get_state_graph())
            current_state_sig: current state signature
            goal_states: set of state signatures where level was completed

        Returns:
            list of PlanStep, or empty list if no path found.
        """
        if not state_graph or not goal_states:
            return []
        if current_state_sig in goal_states:
            return []

        deadline = time.time() + self.time_limit
        # BFS
        visited: set[str] = {current_state_sig}
        queue: deque[tuple[str, list[tuple[Action, Optional[tuple], str]]]] = deque()
        queue.append((current_state_sig, []))

        while queue:
            if time.time() > deadline:
                return []
            node, path = queue.popleft()
            for edge in state_graph.get(node, []):
                action, coords, next_sig = edge
                if next_sig in visited:
                    continue
                new_path = path + [(action, coords, next_sig)]
                if next_sig in goal_states:
                    return self._path_to_plan(new_path)
                visited.add(next_sig)
                queue.append((next_sig, new_path))

        return []

    def plan_to_novel(
        self,
        state_graph: dict[str, list[tuple[Action, Optional[tuple], str]]],
        current_state_sig: str,
        visited_states: set[str],
    ) -> list[PlanStep]:
        """Plan to the nearest state with unexplored outgoing edges.

        Used when no goal state is known yet — guides exploration toward
        frontier states (states that have edges leading to unvisited nodes).

        Args:
            state_graph: from TransitionDB.get_state_graph()
            current_state_sig: where we are now
            visited_states: set of state sigs already fully explored

        Returns:
            list of PlanStep leading to the nearest frontier, or empty.
        """
        if not state_graph:
            return []

        deadline = time.time() + self.time_limit
        # A frontier state is one that has at least one edge to an unvisited node.
        def is_frontier(sig: str) -> bool:
            for _action, _coords, next_sig in state_graph.get(sig, []):
                if next_sig not in visited_states:
                    return True
            return False

        # Also consider states NOT in the graph at all as frontier targets
        # (they have no outgoing edges recorded → all actions are novel).
        # But we can only BFS through known edges.

        if is_frontier(current_state_sig):
            return []  # Already at a frontier state

        # BFS to find nearest frontier state
        visited: set[str] = {current_state_sig}
        queue: deque[tuple[str, list[tuple[Action, Optional[tuple], str]]]] = deque()
        queue.append((current_state_sig, []))

        while queue:
            if time.time() > deadline:
                return []
            node, path = queue.popleft()
            for edge in state_graph.get(node, []):
                action, coords, next_sig = edge
                if next_sig in visited:
                    continue
                new_path = path + [(action, coords, next_sig)]
                if is_frontier(next_sig):
                    return self._path_to_plan(new_path)
                visited.add(next_sig)
                queue.append((next_sig, new_path))

        return []

    def find_goal_states(self, transitions: list[Transition]) -> set[str]:
        """Identify goal states from transition history.

        A goal state is one where ``levels_completed`` increased after reaching
        it, or where the game_state became WIN.  We detect this by looking at
        transitions whose ``next_state_hash`` corresponds to a level-up event.

        Since Transition objects don't directly store levels_completed, we
        rely on the ``change_description`` field which records level changes
        (e.g. "level 0→1").

        Args:
            transitions: list of Transition objects from TransitionDB.

        Returns:
            Set of state_signatures that represent goal/completion states.
        """
        goals: set[str] = set()
        for t in transitions:
            desc = (t.change_description or "").lower()
            # Detect level advancement in the change description
            if "level" in desc and "\u2192" in desc:
                # Format: "level X→Y" where Y > X
                goals.add(t.next_state_hash)
            elif "level" in desc and "->" in desc:
                goals.add(t.next_state_hash)
            # Also check for WIN state markers
            if "__win__" in t.next_state_hash.lower():
                goals.add(t.next_state_hash)
        return goals

    def find_goal_states_from_states(
        self, states: list[State]
    ) -> set[str]:
        """Identify goal states by comparing levels_completed across states.

        More reliable than parsing change_description when full State objects
        are available.

        Args:
            states: chronologically ordered list of observed States.

        Returns:
            Set of state_signatures where levels_completed increased.
        """
        goals: set[str] = set()
        for i in range(1, len(states)):
            if states[i].levels_completed > states[i - 1].levels_completed:
                goals.add(states[i].state_signature)
            if states[i].game_state == GameState.WIN:
                goals.add(states[i].state_signature)
        return goals

    @staticmethod
    def _path_to_plan(
        path: list[tuple[Action, Optional[tuple], str]]
    ) -> list[PlanStep]:
        """Convert a graph path to a list of PlanStep with expected states."""
        return [
            PlanStep(
                action=action,
                coords=coords,
                expected_next_state=next_sig,
                milestone="transition_graph",
            )
            for (action, coords, next_sig) in path
        ]

"""EME Shared Data Types.

Defines the core data structures used across all EME phases:
Perceive → Explore → Model → Plan → Execute → Adapt.

ARC-AGI-3 games use 64x64 grids with 16 colors (cell values 0-15).
Agents have 8 possible actions: RESET, ACTION1-ACTION7, where ACTION6
takes (x, y) coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


class Action(IntEnum):
    """The 8 available actions in ARC-AGI-3 games."""
    RESET = 0
    ACTION1 = 1
    ACTION2 = 2
    ACTION3 = 3
    ACTION4 = 4
    ACTION5 = 5
    ACTION6 = 6  # Takes (x, y) coordinates
    ACTION7 = 7


class GameState(IntEnum):
    """Game-level state reported by the ARC engine."""
    NOT_PLAYED = 0
    NOT_FINISHED = 1
    WIN = 2
    GAME_OVER = 3


class Phase(IntEnum):
    """EME architecture phases."""
    PERCEIVE = 0
    EXPLORE = 1
    MODEL = 2
    PLAN = 3
    EXECUTE = 4
    ADAPT = 5
    DONE = 6


@dataclass
class GameObject:
    """A detected object in the game grid.

    An object is a connected component of non-background cells
    (4-connectivity: up/down/left/right).
    """
    obj_id: str                              # Unique identifier (e.g., "obj_0", "player")
    color: int                               # Cell value 0-15
    position: tuple[int, int]                # (row, col) of centroid or top-left
    size: int                                # Number of cells
    shape_signature: str                     # Compact shape descriptor (rotation-invariant)
    bbox: tuple[int, int, int, int]          # (min_row, min_col, max_row, max_col)
    cells: list[tuple[int, int]] = field(default_factory=list)  # All cell positions


@dataclass
class State:
    """Abstract game state representation.

    Produced by the Perceiver from raw 64x64 grids. Used by Explorer,
    Modeler, and Planner for reasoning about game dynamics.
    """
    grid_hash: str                           # Hash of raw 64x64 grid
    objects: list[GameObject]                # Detected objects
    state_signature: str                     # Canonical compact signature (for transition DB)
    levels_completed: int                    # Current level progress
    game_state: GameState                    # NOT_FINISHED, WIN, GAME_OVER
    available_actions: list[Action]          # Valid actions in this state
    raw_grid: list[list[int]]                # 64x64 grid (optional, for detailed analysis)
    timestamp: float                         # Wall clock time when observed


@dataclass
class Transition:
    """A single state transition observation: (state, action) → next_state."""
    state_hash: str                          # Source state signature
    action: Action                           # Action taken
    action_coords: Optional[tuple[int, int]]  # For ACTION6
    next_state_hash: str                     # Resulting state signature
    objects_changed: list[str] = field(default_factory=list)  # IDs of objects that changed
    change_description: str = ""             # Human-readable diff
    timestamp: float = 0.0


@dataclass
class WorldModelRule:
    """A single rule in the symbolic world model.

    Rules are of the form: trigger ∧ condition → effect
    Example: ACTION1 ∧ target.walkable → player.pos += (0, -1)
    """
    rule_id: str
    trigger: str                             # What causes this rule (e.g., "ACTION1")
    condition: str                           # Precondition (e.g., "target.walkable")
    effect: str                              # What happens (e.g., "player.pos += (0,-1)")
    confidence: float = 0.0                  # 0.0-1.0
    verified_count: int = 0                  # How many times verified
    failed_count: int = 0                    # How many times contradicted


@dataclass
class WorldModel:
    """Complete symbolic world model for a game/level.

    Built by the Modeler phase from exploration data. Used by the Planner
    to generate optimal action sequences.
    """
    objects: list[dict] = field(default_factory=list)        # Object inventory
    rules: list[WorldModelRule] = field(default_factory=list)
    goal_hypothesis: str = ""                                # What we think winning means
    confidence: float = 0.0                                  # Overall verification pass rate
    unexplained: list[Transition] = field(default_factory=list)  # Transitions the model can't explain
    level_index: int = 0                                     # Which level this model is for
    is_verified: bool = False                                # Passed formal verification


@dataclass
class PlanStep:
    """A single step in an action plan."""
    action: Action
    coords: Optional[tuple[int, int]] = None  # For ACTION6
    expected_next_state: str = ""             # Predicted state signature after this action
    milestone: Optional[str] = None           # Which milestone this belongs to


@dataclass
class GameResult:
    """Result of playing one game (all levels)."""
    game_id: str
    levels_completed: int = 0
    total_levels: int = 0
    actions_per_level: dict[int, int] = field(default_factory=dict)  # level_idx → action_count
    time_spent: float = 0.0                                          # seconds
    model_confidence: float = 0.0
    phase_timings: dict[str, float] = field(default_factory=dict)    # phase_name → seconds
    score_estimate: float = 0.0                                      # Estimated RHAE score

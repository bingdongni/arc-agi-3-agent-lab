"""EME (Explore-Model-Execute) agent for the ARC Prize 2026 competition.

This package implements a phase-based architecture for solving unseen
ARC-AGI-3 grid games:

    Perceive -> Explore -> Model -> Plan -> Execute -> Adapt

The key insight is that exploration actions on incomplete levels carry no
score penalty, so the agent can explore aggressively, build a verified
symbolic world model, and then execute an optimal plan.
"""

from .config import (
    GRID_SIZE,
    NUM_COLORS,
    ALL_ACTIONS,
    COORDINATE_ACTION,
    TOTAL_WALL_CLOCK,
    NUM_GAMES,
    PHASE_BUDGET,
)
from .types import (
    Action,
    GameState,
    Phase,
    GameObject,
    State,
    Transition,
    WorldModelRule,
    WorldModel,
    PlanStep,
    GameResult,
)
from .perceiver import Perceiver
from .explorer import InformationGainExplorer, TransitionDB
from .modeler import LLMInterface, SymbolicModeler
from .planner import SymbolicPlanner, SymbolicStateSimulator
from .occam_strategies import (
    ActionPruner,
    ComboSearch,
    CrossLevelCache,
    NavigationDetector,
    OccamSolver,
    ReplayBFS,
)
from .scheduler import BudgetAllocator, PhaseTimer, level_score, game_score
from .executor import PlanExecutor, parse_frame_response
from .eme_agent import EMEAgent
from .kaggle_adapter import (
    GameEnvironment,
    LocalGameEnvironment,
    OnlineGameEnvironment,
    CompetitionRunner,
)
from .vllm_server import VLLMServer

__all__ = [
    # config
    "GRID_SIZE",
    "NUM_COLORS",
    "ALL_ACTIONS",
    "COORDINATE_ACTION",
    "TOTAL_WALL_CLOCK",
    "NUM_GAMES",
    "PHASE_BUDGET",
    # types
    "Action",
    "GameState",
    "Phase",
    "GameObject",
    "State",
    "Transition",
    "WorldModelRule",
    "WorldModel",
    "PlanStep",
    "GameResult",
    # modules
    "Perceiver",
    "InformationGainExplorer",
    "TransitionDB",
    "LLMInterface",
    "SymbolicModeler",
    "SymbolicPlanner",
    "SymbolicStateSimulator",
    # Occam deterministic fast path
    "OccamSolver",
    "ActionPruner",
    "ReplayBFS",
    "NavigationDetector",
    "ComboSearch",
    "CrossLevelCache",
    "BudgetAllocator",
    "PhaseTimer",
    "level_score",
    "game_score",
    "PlanExecutor",
    "parse_frame_response",
    "EMEAgent",
    # kaggle integration layer
    "GameEnvironment",
    "LocalGameEnvironment",
    "OnlineGameEnvironment",
    "CompetitionRunner",
    "VLLMServer",
]

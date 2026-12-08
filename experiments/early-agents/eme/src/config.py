"""EME Architecture Configuration.

Centralized configuration constants for all EME phases.
Tuning these values controls the behavior of the entire agent.

ARC-AGI-3 constraints:
- 110 unseen games, 9 hours wall-clock total.
- 64x64 grids, 16 colors (cell values 0-15).
- 8 actions: RESET, ACTION1-ACTION7 (ACTION6 takes x,y coordinates).
"""

# ──────────────────────────────────────────────────────────────────────
# Grid constants
# ──────────────────────────────────────────────────────────────────────
GRID_SIZE = 64
NUM_COLORS = 16

# ──────────────────────────────────────────────────────────────────────
# Action space
# ──────────────────────────────────────────────────────────────────────
ALL_ACTIONS = [0, 1, 2, 3, 4, 5, 6, 7]  # RESET through ACTION7
COORDINATE_ACTION = 6                     # ACTION6 takes (x,y)

# ──────────────────────────────────────────────────────────────────────
# Time budget (seconds)
# ──────────────────────────────────────────────────────────────────────
TOTAL_WALL_CLOCK = 9 * 3600           # 9 hours
SAFETY_MARGIN = 30 * 60               # 30 minutes reserve
SOFT_TIMEOUT = 8 * 3600 + 30 * 60     # 8h30m hard cutoff
NUM_GAMES = 110

# ──────────────────────────────────────────────────────────────────────
# Per-game phase budget ratios (must sum to ~1.0)
# ──────────────────────────────────────────────────────────────────────
PHASE_BUDGET = {
    "PERCEIVE": 0.05,
    "EXPLORE": 0.40,
    "MODEL": 0.15,
    "PLAN": 0.05,
    "EXECUTE": 0.30,
    "ADAPT": 0.05,
}

# ──────────────────────────────────────────────────────────────────────
# Explorer parameters
# ──────────────────────────────────────────────────────────────────────
EXPLORER_ALPHA = 0.4                  # Information gain weight
EXPLORER_BETA = 0.35                  # Novelty weight
EXPLORER_GAMMA = 0.25                 # Coverage weight
EXPLORER_MAX_ACTIONS = 1000           # Max exploration actions per level (competition: ~294s/game)
EXPLORER_STABILITY_WINDOW = 40        # Actions without new info → stop
EXPLORER_COVERAGE_THRESHOLD = 0.85    # Stop if 85% of state-action pairs explored

# ──────────────────────────────────────────────────────────────────────
# Death-avoidance tuning
# ──────────────────────────────────────────────────────────────────────
# Death avoidance marks (state, action, coords) triples that lead to GAME_OVER
# and steers exploration away from them. Marking after a SINGLE death is too
# aggressive for games where death is part of the normal trial-and-error loop
# (e.g. ls20) or where the environment is non-deterministic. The knobs below
# soften avoidance into a *tunable* behaviour instead of a hard, permanent ban.
LETHAL_CONFIRM_THRESHOLD = 2          # Deaths from the same triple before it is
                                      # treated as confirmed-lethal (Fix 1/3).
LETHAL_EXPLORATION_BUDGET = 40        # Per-level actions taken with NO death
                                      # avoidance, so the agent can freely learn
                                      # the environment first (Fix 4).
LETHAL_PENALTY_FACTOR = 0.1           # Score multiplier for confirmed-lethal
                                      # actions: a strong penalty, not an
                                      # exclusion — they remain selectable when
                                      # no safe alternative exists (Fix 2).
LETHAL_PROVISIONAL_FACTOR = 0.5       # Milder score multiplier applied after a
                                      # SINGLE (unconfirmed) death. This steers
                                      # the agent away from a just-fatal move so
                                      # deterministic traps (cd82) are not
                                      # re-triggered, while never hard-blocking
                                      # it — single-death actions stay usable for
                                      # games where death is part of the loop
                                      # (ls20).
LETHAL_PROVISIONAL_GOALSEEK = 1.5     # Flat goal-seeking penalty after a single
                                      # (unconfirmed) death; much smaller than
                                      # LETHAL_GOALSEEK_PENALTY so it only breaks
                                      # ties rather than forbidding the action.
LETHAL_DEAD_END_PENALTY = 0.5         # Flat score penalty for actions predicted
                                      # to lead into a dead-end state.
LETHAL_GOALSEEK_PENALTY = 10.0        # Flat penalty for confirmed-lethal actions
                                      # in goal-seeking scoring (whose scores can
                                      # be negative, so a multiplier is unsafe).

# ──────────────────────────────────────────────────────────────────────
# Modeler parameters
# ──────────────────────────────────────────────────────────────────────
MODELER_MAX_REVISIONS = 3
MODELER_VERIFICATION_THRESHOLD = 0.95
MODELER_MAX_TOKENS_PER_CALL = 5000
MODELER_TEMPERATURE = 0.3             # Low temperature for consistent rule generation

# ──────────────────────────────────────────────────────────────────────
# Planner parameters
# ──────────────────────────────────────────────────────────────────────
PLANNER_MAX_STATES = 100000           # BFS state limit
PLANNER_TIME_LIMIT = 10.0             # Seconds per planning attempt
PLANNER_HIERARCHY_THRESHOLD = 1000    # Switch to hierarchical above this

# ──────────────────────────────────────────────────────────────────────
# Executor parameters
# ──────────────────────────────────────────────────────────────────────
EXECUTOR_MAX_DEVIATIONS = 3           # Re-plan attempts before giving up
EXECUTOR_REEXPLORE_ACTIONS = 10       # Actions for re-exploration after deviation

# ──────────────────────────────────────────────────────────────────────
# Scheduler parameters
# ──────────────────────────────────────────────────────────────────────
SCHEDULER_ABANDON_STALL_ACTIONS = 50  # Abandon game if no progress in X actions
SCHEDULER_MIN_GAME_BUDGET = 60.0      # Minimum 60 seconds per game
SCHEDULER_MAX_GAME_BUDGET = 600.0     # Maximum 10 minutes per game

# ──────────────────────────────────────────────────────────────────────
# Perceiver parameters
# ──────────────────────────────────────────────────────────────────────
PERCEIVER_MIN_OBJECT_SIZE = 1         # Minimum cells for an object
PERCEIVER_MAX_OBJECTS = 200           # Maximum objects to track
PERCEIVER_BACKGROUND_COLOR = 0        # Most common color = background

# ──────────────────────────────────────────────────────────────────────
# State hashing
# ──────────────────────────────────────────────────────────────────────
STATE_HASH_PRECISION = "object"       # "raw" for pixel-perfect, "object" for abstract

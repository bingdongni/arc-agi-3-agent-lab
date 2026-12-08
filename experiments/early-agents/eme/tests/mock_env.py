"""Mock game environment simulating ARC-AGI-3 gateway API for EME testing.

Three game types with KNOWN dynamics:
  MAZE      – navigate corridors to reach exit (cell 4)
  KEY_DOOR  – click key (ACTION6) then walk to door (cell 2)
  PATTERN   – step on coloured cells 5→6→7 in order

All grids are 64×64; the play area occupies a 10×10 region at rows/cols 1-8.
"""
from __future__ import annotations
from typing import Optional

# ── cell values ──
EMPTY, PLAYER, DOOR, WALL, EXIT = 0, 1, 2, 3, 4
COLOR_5, COLOR_6, COLOR_7 = 5, 6, 7

# ── actions ──
RESET, A1, A2, A3, A4, A5, A6, A7 = 0, 1, 2, 3, 4, 5, 6, 7
ALL_ACTIONS = [RESET, A1, A2, A3, A4, A5, A6, A7]
MOVE_DELTAS = {A1: (-1, 0), A2: (1, 0), A3: (0, -1), A4: (0, 1)}  # U D L R

GRID_SIZE = 64


class MockFrameData:
    """Simulates FrameDataRaw response from game engine."""
    __slots__ = ("frame", "game_state", "levels_completed",
                 "available_actions", "win_levels")

    def __init__(self, grid, game_state, levels_completed,
                 available_actions, win_levels=1):
        self.frame = grid
        self.game_state = game_state       # 0=NOT_PLAYED 1=NOT_FINISHED 2=WIN 3=GAME_OVER
        self.levels_completed = levels_completed
        self.available_actions = available_actions
        self.win_levels = win_levels


class MockGame:
    """Simple grid game simulator with KNOWN dynamics for testing."""

    def __init__(self, game_type: str = "maze", num_levels: int = 3,
                 grid_size: int = GRID_SIZE):
        self.game_type = game_type
        self.num_levels = num_levels
        self.grid_size = grid_size
        self.total_levels = num_levels
        self.game_id = f"mock_{game_type}"

        self.current_level = 0
        self.player_pos: tuple[int, int] = (0, 0)
        self.has_key = False
        self.pattern_progress = 0
        self.game_state = 1          # NOT_FINISHED
        self.levels_completed = 0

        self.levels = self._define_levels()
        self.base_grid: list[list[int]] = []
        self._load_level(0)

    # ───────────────────── level definitions ─────────────────────

    def _define_levels(self) -> list[dict]:
        builders = {"maze": self._maze_levels,
                    "key_door": self._key_door_levels,
                    "pattern": self._pattern_levels}
        if self.game_type not in builders:
            raise ValueError(f"Unknown game_type: {self.game_type}")
        return builders[self.game_type]()[:self.num_levels]

    def _maze_levels(self):
        return [
            # L0: straight right ×3
            {"player": (2, 2), "exit": (2, 5), "walls": []},
            # L1: down then right (wall blocks direct right)
            {"player": (2, 2), "exit": (5, 5),
             "walls": [(2, 3), (3, 3), (4, 3)]},
            # L2: detour under a long wall
            {"player": (2, 2), "exit": (2, 7),
             "walls": [(2, 3), (2, 4), (2, 5), (2, 6)]},
        ]

    def _key_door_levels(self):
        return [
            # L0: click key then walk right to door
            {"player": (2, 2), "key": (2, 4), "door": (2, 6), "walls": []},
            # L1: key below, door right, wall row between
            {"player": (2, 2), "key": (4, 2), "door": (2, 6),
             "walls": [(3, 3), (3, 4), (3, 5), (3, 6)]},
            # L2: key far corner, door opposite
            {"player": (2, 2), "key": (5, 2), "door": (2, 7),
             "walls": [(3, 3), (3, 4), (3, 5), (3, 6)]},
        ]

    def _pattern_levels(self):
        return [
            # L0: straight line 5→6→7
            {"player": (2, 2),
             "colors": [(2, 4, COLOR_5), (2, 6, COLOR_6), (2, 8, COLOR_7)],
             "walls": []},
            # L1: diagonal staircase
            {"player": (2, 2),
             "colors": [(3, 4, COLOR_5), (4, 6, COLOR_6), (5, 8, COLOR_7)],
             "walls": []},
            # L2: with wall detour
            {"player": (2, 2),
             "colors": [(4, 2, COLOR_5), (4, 5, COLOR_6), (4, 8, COLOR_7)],
             "walls": [(3, 3), (3, 4)]},
        ]

    # ───────────────────── level loading ─────────────────────

    def _load_level(self, idx: int):
        self.current_level = idx
        self.has_key = False
        self.pattern_progress = 0
        lv = self.levels[idx]
        self.player_pos = lv["player"]

        self.base_grid = [[EMPTY] * self.grid_size for _ in range(self.grid_size)]
        for r, c in lv.get("walls", []):
            self.base_grid[r][c] = WALL

        if self.game_type == "maze":
            r, c = lv["exit"]; self.base_grid[r][c] = EXIT
        elif self.game_type == "key_door":
            kr, kc = lv["key"]; self.base_grid[kr][kc] = EXIT
            dr, dc = lv["door"]; self.base_grid[dr][dc] = DOOR
        elif self.game_type == "pattern":
            for r, c, col in lv["colors"]:
                self.base_grid[r][c] = col

    # ───────────────────── public API ─────────────────────

    def reset(self) -> MockFrameData:
        self.levels_completed = 0
        self.game_state = 1
        self._load_level(0)
        return self._make_frame()

    def step(self, action: int, x: Optional[int] = None,
             y: Optional[int] = None) -> MockFrameData:
        if self.game_state in (2, 3):
            return self._make_frame()
        if action == RESET:
            return self.reset()
        if action in MOVE_DELTAS:
            self._handle_move(action)
        elif action == A6 and x is not None and y is not None:
            self._handle_click(int(x), int(y))
        return self._make_frame()

    def get_true_rules(self) -> dict:
        """Return ACTUAL game rules for verifying modeler output."""
        base = {
            "actions": {A1: "up", A2: "down", A3: "left", A4: "right"},
            "movement": "player moves 1 cell in direction if target != WALL",
        }
        if self.game_type == "maze":
            return {**base, "goal": "reach_exit",
                    "win": "player steps on cell value 4"}
        if self.game_type == "key_door":
            return {**base,
                    "actions": {**base["actions"], A6: "click(x,y)"},
                    "goal": "collect_key_then_reach_door",
                    "win": "ACTION6 on key → has_key; step on door(2) with key"}
        if self.game_type == "pattern":
            return {**base, "goal": "step_on_colors_in_order",
                    "win": "step on 5 then 6 then 7"}
        return base

    # ───────────────────── internals ─────────────────────

    def _handle_move(self, action: int):
        dr, dc = MOVE_DELTAS[action]
        nr, nc = self.player_pos[0] + dr, self.player_pos[1] + dc
        if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
            return
        if self.base_grid[nr][nc] == WALL:
            return
        self.player_pos = (nr, nc)
        self._check_conditions()

    def _handle_click(self, x: int, y: int):
        if self.game_type != "key_door":
            return
        row, col = y, x
        if not (0 <= row < self.grid_size and 0 <= col < self.grid_size):
            return
        lv = self.levels[self.current_level]
        kr, kc = lv["key"]
        if (row, col) == (kr, kc) and self.base_grid[row][col] == EXIT:
            self.has_key = True
            self.base_grid[row][col] = EMPTY   # key removed from grid

    def _check_conditions(self):
        pr, pc = self.player_pos
        cell = self.base_grid[pr][pc]

        if self.game_type == "maze":
            if cell == EXIT:
                self._complete_level()
        elif self.game_type == "key_door":
            if cell == DOOR and self.has_key:
                self._complete_level()
        elif self.game_type == "pattern":
            lv = self.levels[self.current_level]
            colors = lv["colors"]
            if self.pattern_progress < len(colors):
                er, ec, _ = colors[self.pattern_progress]
                if (pr, pc) == (er, ec):
                    self.pattern_progress += 1
                    if self.pattern_progress >= len(colors):
                        self._complete_level()

    def _complete_level(self):
        self.levels_completed += 1
        if self.levels_completed >= self.num_levels:
            self.game_state = 2       # WIN
        else:
            self._load_level(self.current_level + 1)

    def _make_frame(self) -> MockFrameData:
        grid = [row[:] for row in self.base_grid]
        pr, pc = self.player_pos
        grid[pr][pc] = PLAYER
        return MockFrameData(
            grid=grid,
            game_state=self.game_state,
            levels_completed=self.levels_completed,
            available_actions=list(ALL_ACTIONS),
            win_levels=self.num_levels,
        )

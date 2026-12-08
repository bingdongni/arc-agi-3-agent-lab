"""Shared pytest fixtures for EME test suite.

Adds ``E:/Kaggle/eme`` to ``sys.path`` so that ``from src.xxx import Yyy``
works regardless of the working directory from which pytest is invoked.
"""
from __future__ import annotations

import sys
import os

# ── path setup ──────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pytest  # noqa: E402

from src.perceiver import Perceiver  # noqa: E402
from src.explorer import InformationGainExplorer  # noqa: E402
from src.types import (  # noqa: E402
    Action, GameState, WorldModel, WorldModelRule, GameObject, State,
)

# Import mock env from the tests package
from tests.mock_env import MockGame, MockFrameData  # noqa: E402


# ── grid helpers ────────────────────────────────────────────────────────

def _blank_grid(size: int = 64) -> list[list[int]]:
    return [[0] * size for _ in range(size)]


def _stamp(grid, row, col, shape, color):
    """Stamp a small shape (list of (dr,dc)) onto *grid* at (row,col)."""
    for dr, dc in shape:
        grid[row + dr][col + dc] = color


# ── fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def sample_grid():
    """64×64 grid with three distinct coloured objects on background 0.

    Object A – colour 1, single cell at (5, 5)
    Object B – colour 2, L-shape at rows 10-12, cols 10-11
    Object C – colour 3, horizontal bar at row 20, cols 20-23
    """
    g = _blank_grid()
    g[5][5] = 1                                    # obj A: 1 cell
    for dr, dc in [(0, 0), (1, 0), (2, 0), (2, 1)]:  # obj B: L-shape
        g[10 + dr][10 + dc] = 2
    for dc in range(4):                            # obj C: bar
        g[20][20 + dc] = 3
    return g


@pytest.fixture
def mock_maze():
    """MockGame('maze') with 3 levels."""
    return MockGame("maze", num_levels=3)


@pytest.fixture
def mock_key_door():
    """MockGame('key_door') with 3 levels."""
    return MockGame("key_door", num_levels=3)


@pytest.fixture
def mock_pattern():
    """MockGame('pattern') with 3 levels."""
    return MockGame("pattern", num_levels=3)


@pytest.fixture
def perceiver():
    return Perceiver()


@pytest.fixture
def explorer():
    return InformationGainExplorer({"random_seed": 42})


@pytest.fixture
def simple_world_model():
    """WorldModel with 3 deterministic movement rules + a level-complete rule.

    Rules mirror the MAZE game:
      ACTION1 → player.pos += (-1, 0)   (up)
      ACTION2 → player.pos += ( 1, 0)   (down)
      ACTION4 → player.pos += ( 0, 1)   (right)  +  level_complete when at exit
    """
    rules = [
        WorldModelRule(rule_id="R0", trigger="ACTION1", condition="always",
                       effect="player.pos += (-1, 0)", confidence=1.0),
        WorldModelRule(rule_id="R1", trigger="ACTION2", condition="always",
                       effect="player.pos += (1, 0)", confidence=1.0),
        WorldModelRule(rule_id="R2", trigger="ACTION4", condition="always",
                       effect="player.pos += (0, 1)", confidence=1.0),
    ]
    return WorldModel(
        objects=[{"id": "player", "type": "agent", "color": 1, "pos": [2, 2]}],
        rules=rules,
        goal_hypothesis="level_complete = true",
        confidence=1.0,
        is_verified=True,
        level_index=0,
    )

"""CPU tests: goal-as-procedure operators + certified archive planner.

Synthetic grids only.  No public-game templates, no game_id, no color names
from a dictionary.  A pass is evidence of mechanism, not of overfitting a
public engine.
"""
from __future__ import annotations

from pathlib import Path

from inference.agent.epistemic_core import ResidualTracker, controllable_signature
from inference.agent.goal_procedure import (
    CertifiedArchive,
    GoalMemory,
    atoms_from_grid,
)
from inference.agent.governor import Governor, GovernorConfig
from inference.agent.runtime_state import Frame, HistoryEntry


ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "src" / "ARC3-Inference" / "inference" / "agent"


def _line(col: int) -> list[list[int]]:
    grid = [[0, 0, 0] for _ in range(3)]
    grid[1][col] = 3
    return grid


def _key_board(color: int, *, present: bool) -> list[list[int]]:
    grid = [[0] * 5 for _ in range(5)]
    grid[2][1] = 2
    if present:
        grid[2][3] = color
    return grid


def _maze(pr: int, pc: int, size: int = 8) -> list[list[int]]:
    grid = [[0] * size for _ in range(size)]
    grid[pr][pc] = 3
    return grid


def _history(pairs: list[tuple[str, list[list[int]]]], levels: list[int] | None = None) -> list[HistoryEntry]:
    entries: list[HistoryEntry] = []
    for step, (action, grid) in enumerate(pairs):
        level = 1 if levels is None else int(levels[step])
        entries.append(
            HistoryEntry(
                action=action,
                frame=Frame(grid=tuple(tuple(row) for row in grid), step=step, level=level),
            )
        )
    return entries


def _exec(name: str, *, level: int = 1, changed: bool = True, completed: bool = False) -> dict:
    return {
        "executed": True,
        "executed_actions": [name],
        "executed_count": 1,
        "board_changed": changed,
        "frame_count": 1,
        "level": level,
        "level_completed": completed,
    }


def _feed(gov: Governor, pairs: list[tuple[str, list[list[int]]]], levels: list[int] | None = None) -> None:
    executed = []
    for step, (action, _grid) in enumerate(pairs):
        if not action:
            continue
        lvl = 1 if levels is None else int(levels[step])
        prev = pairs[step - 1][1] if step else pairs[0][1]
        executed.append(
            _exec(
                action,
                level=lvl,
                changed=prev != _grid,
                completed=bool(levels and lvl > (1 if step == 0 else levels[step - 1])),
            )
        )
    gov.observe_executed_actions(
        executed,
        grid_before=pairs[0][1],
        grid_after=pairs[-1][1],
        history=_history(pairs, levels),
    )


def _walk_to_exhausted_right() -> list[tuple[str, list[list[int]]]]:
    """A --RIGHT--> B --RIGHT--> C, with B and C stem-exhausted, A has unused LEFT.

    Sequence (see module comments in goal_procedure.CertifiedArchive):
    A RIGHT B, B LEFT A, A RIGHT B, B RIGHT C, C LEFT B, B RIGHT C, C RIGHT C(wall).
    """
    return [
        ("", _line(0)),
        ("RIGHT", _line(1)),
        ("LEFT", _line(0)),
        ("RIGHT", _line(1)),
        ("RIGHT", _line(2)),
        ("LEFT", _line(1)),
        ("RIGHT", _line(2)),
        ("RIGHT", _line(2)),
    ]


def test_module_sources_have_no_game_id_or_color_lexicon():
    for name in ("goal_procedure.py", "world_model_host.py"):
        src = (AGENT_DIR / name).read_text(encoding="utf-8")
        body = src.split("from __future__", 1)[-1]
        assert "game_id" not in body, name
        assert "GAME_ID" not in body, name
        for banned in ("tn36", "ft09", "sp80", "cd82", "ls20"):
            assert banned not in body, (name, banned)


def test_singleton_vanish_is_color_agnostic():
    before_a = atoms_from_grid(_key_board(7, present=True))
    after_a = atoms_from_grid(_key_board(7, present=False))
    before_b = atoms_from_grid(_key_board(9, present=True))
    after_b = atoms_from_grid(_key_board(9, present=False))
    ops_a = after_a.progress_against(before_a)
    ops_b = after_b.progress_against(before_b)
    assert "singleton_vanished" in ops_a
    assert ops_a == ops_b
    mem = GoalMemory()
    e1 = mem.record_levelup(
        before_grid=_key_board(7, present=True),
        after_grid=_key_board(7, present=False),
        action="RIGHT",
        residual=(),
        from_level=1,
        to_level=2,
    )
    e2 = mem.record_levelup(
        before_grid=_key_board(9, present=True),
        after_grid=_key_board(9, present=False),
        action="LEFT",
        residual=(),
        from_level=2,
        to_level=3,
    )
    assert e1.operators == e2.operators
    text = "\n".join(mem.prompt_lines())
    assert "GOAL-PROCEDURE" in text
    assert "singleton_vanished" in text
    assert "color 7" not in text.lower()
    assert "color 9" not in text.lower()


def test_certified_archive_two_step_return_to_unused_stem():
    tracker = ResidualTracker()
    pairs = _walk_to_exhausted_right()
    before = pairs[0][1]
    for action, after in pairs[1:]:
        tracker.observe(before, after, action)
        before = after
    archive = CertifiedArchive.from_trace(tracker.steps())
    src = controllable_signature(pairs[-1][1], ())
    node, path = archive.nearest_frontier(src, ["LEFT", "RIGHT"])
    assert path == ["LEFT", "LEFT"], path
    assert node is not None
    assert archive.unused_stems(node, ["LEFT", "RIGHT"]) == ["LEFT"]
    plan = archive.return_then_explore(src, ["LEFT", "RIGHT"])
    assert [p["action"] for p in plan] == ["LEFT", "LEFT"]
    # still at a frontier: do not yank the agent away
    start = controllable_signature(pairs[0][1], ())
    assert archive.return_then_explore(start, ["LEFT", "RIGHT"]) == []


def test_governor_certified_return_probe_and_prompt_tags():
    gov = Governor(GovernorConfig(progress_min_actions=40, consolidation=False))
    pairs = _walk_to_exhausted_right()
    _feed(gov, pairs)
    assert not gov.progress_stalled()
    probe = gov.choose_probe(["LEFT", "RIGHT"], pairs[-1][1])
    assert probe is not None
    assert probe["_reason"] == "certified_return"
    assert probe["action"] == "LEFT"
    text = "\n".join(gov.prompt_lines(valid_actions=["LEFT", "RIGHT"]))
    assert "CERTIFIED RETURN PATH" in text
    assert "LEFT" in text


def test_governor_levelup_records_goal_procedure_not_colors():
    gov = Governor(GovernorConfig(progress_min_actions=40, consolidation=False))
    pairs = [
        ("", _key_board(7, present=True)),
        ("RIGHT", _key_board(7, present=False)),
    ]
    _feed(gov, pairs, levels=[1, 2])
    assert gov.summary()["goal_events"]
    text = "\n".join(gov.prompt_lines(valid_actions=["LEFT", "RIGHT"]))
    assert "GOAL-PROCEDURE" in text
    assert "singleton_vanished" in text
    assert "color 7" not in text.lower()
    assert "game_id" not in text


def test_maze_walk_does_not_stall_or_force_return():
    gov = Governor(GovernorConfig(progress_min_actions=40, progress_ctrl_ratio=0.25, progress_full_ratio=0.55))
    r, c = 0, 0
    pairs: list[tuple[str, list[list[int]]]] = [("", _maze(r, c))]
    for _ in range(40):
        c = (c + 1) % 8
        if c == 0:
            r = (r + 1) % 8
        pairs.append(("RIGHT", _maze(r, c)))
    _feed(gov, pairs)
    assert not gov.progress_stalled()
    # current node still has unused LEFT/UP/DOWN, so archive must not hijack
    plan = gov.certified_return_plan(["LEFT", "RIGHT", "UP", "DOWN"], pairs[-1][1])
    assert plan == []
    probe = gov.choose_probe(["LEFT", "RIGHT", "UP", "DOWN"], pairs[-1][1])
    assert probe is not None
    assert probe["_reason"] == "untried_action"
    assert probe["action"] in {"LEFT", "UP", "DOWN"}


STEP_FN_COLLECT = """
def step_fn(grid, action):
    g = [list(row) for row in grid]
    height, width = len(g), len(g[0])
    pos = None
    for r in range(height):
        for c in range(width):
            if g[r][c] == 2:
                pos = (r, c)
    if pos is None:
        return g
    r, c = pos
    dc = 1 if action == "RIGHT" else -1 if action == "LEFT" else 0
    nc = c + dc
    if 0 <= nc < width:
        g[r][c] = 0
        g[r][nc] = 2
    return g
"""


def test_residual_aware_phi1_ignores_clock_but_rejects_agent_leaks():
    from inference.agent.world_model_host import replay_step_fn, load_step_fn

    hud_fn_src = """
def step_fn(grid, action):
    g = [list(row) for row in grid]
    pos = None
    for r in range(1, len(g)):
        for c, v in enumerate(g[r]):
            if v == 2:
                pos = (r, c)
    if pos is None:
        return g
    r, c = pos
    dc = 1 if action == "RIGHT" else -1 if action == "LEFT" else 0
    nc = c + dc
    if 0 <= nc < len(g[r]):
        g[r][c] = 0
        g[r][nc] = 2
    return g
"""

    def hud(timer: int, player_c: int) -> list[list[int]]:
        grid = [[0] * 6 for _ in range(5)]
        for col in range(6):
            grid[0][col] = (timer + col) % 16
        grid[3][player_c] = 2
        return grid

    tracker = ResidualTracker(clock_min_n=8, clock_min_rate=0.8)
    player = 1
    before = hud(0, player)
    for t in range(12):
        action = "RIGHT" if t % 2 == 0 else "LEFT"
        player = 2 if action == "RIGHT" else 1
        after = hud(t + 1, player)
        tracker.observe(before, after, action)
        before = after
    residual = tracker.residual_cells()
    assert residual
    fn = load_step_fn(hud_fn_src)
    assert fn is not None
    ok = replay_step_fn(fn, tracker.steps(), residual)
    assert ok.phi1
    assert ok.ctrl_match == ok.n
    assert ok.full_match < ok.n  # clock ticks, full grid never matches

    def identity(grid, action):
        return grid

    bad = replay_step_fn(identity, tracker.steps(), residual)
    assert not bad.phi1
    assert bad.leak_steps > 0


def test_in_model_bfs_uses_operators_not_colors():
    from inference.agent.world_model_host import load_step_fn, plan_in_model

    mem = GoalMemory()
    mem.record_levelup(
        before_grid=_key_board(7, present=True),
        after_grid=_key_board(7, present=False),
        action="RIGHT",
        residual=(),
        from_level=1,
        to_level=2,
    )
    fn = load_step_fn(STEP_FN_COLLECT)
    start = _key_board(9, present=True)  # agent at (2,1), key at (2,3)
    plan = plan_in_model(fn, start, ["LEFT", "RIGHT"], goal=mem, max_depth=4)
    assert [p["action"] for p in plan] == ["RIGHT", "RIGHT"]


def test_l1_progress_return_without_prior_levelup():
    """No GoalMemory: path toward a visited node that already realised vanish."""
    tracker = ResidualTracker()
    start = _key_board(4, present=True)
    onto = [row[:] for row in start]
    onto[2][1] = 0
    onto[2][3] = 2  # walked onto the singleton
    away = [row[:] for row in onto]
    away[2][3] = 0
    away[2][4] = 2
    wall = [row[:] for row in away]
    pairs = [
        ("", start),
        ("RIGHT", onto),
        ("RIGHT", away),
        ("RIGHT", wall),  # wall bump: exhausted RIGHT at the end
        ("LEFT", onto),
        ("RIGHT", away),
        ("RIGHT", wall),
    ]
    before = pairs[0][1]
    for action, after in pairs[1:]:
        tracker.observe(before, after, action)
        before = after
    archive = CertifiedArchive.from_trace(tracker.steps())
    src = controllable_signature(wall, ())
    plan = archive.return_then_explore(src, ["LEFT", "RIGHT"], goal=None)
    assert plan, plan
    assert plan[0]["action"] == "LEFT"


def test_governor_certified_model_probe_after_phi1():
    gov = Governor(GovernorConfig(progress_min_actions=40, consolidation=False))
    gov.absorb_snippet(STEP_FN_COLLECT)
    gov._goal_memory.record_levelup(
        before_grid=_key_board(7, present=True),
        after_grid=_key_board(7, present=False),
        action="RIGHT",
        residual=(),
        from_level=1,
        to_level=2,
    )
    start = _key_board(9, present=True)
    mid = [row[:] for row in start]
    mid[2][1] = 0
    mid[2][2] = 2
    _feed(gov, [("", start), ("RIGHT", mid), ("LEFT", start)])
    probe = gov.choose_probe(["LEFT", "RIGHT"], start)
    assert probe is not None
    assert probe["_reason"] == "certified_model"
    assert probe["action"] == "RIGHT"
    text = "\n".join(gov.prompt_lines(valid_actions=["LEFT", "RIGHT"]))
    assert "WORLD-MODEL" in text
    assert "CERTIFIED MODEL PATH" in text
    assert "GOAL-PROCEDURE" in text


ASCII_STEP_FN_COLLECT = """
from itertools import product

def step_fn(before, action):
    rows = [list(line) for line in before.ascii.splitlines()]
    if not rows:
        return before.ascii
    pos = None
    for r, c in product(range(len(rows)), range(len(rows[0]))):
        if rows[r][c] == "g":
            pos = (r, c)
    if pos is None:
        return "\\n".join("".join(row) for row in rows)
    r, c = pos
    dc = 1 if action == "RIGHT" else -1 if action == "LEFT" else 0
    nc = c + dc
    if 0 <= nc < len(rows[r]):
        rows[r][c] = "W"
        rows[r][nc] = "g"
    return "\\n".join("".join(row) for row in rows)
"""


def test_ascii_frame_step_fn_certifies_and_imports_itertools():
    from inference.agent.prompts import WORKSPACE_ADDENDUM
    from inference.agent.world_model_host import call_step, load_step_fn, replay_step_fn

    assert "def step_fn(before, action)" in WORKSPACE_ADDENDUM
    assert "world_model_mismatch" in WORKSPACE_ADDENDUM
    fn = load_step_fn(ASCII_STEP_FN_COLLECT)
    assert fn is not None
    start = _key_board(9, present=True)
    right = [row[:] for row in start]
    right[2][1] = 0
    right[2][2] = 2
    pred = call_step(fn, start, "RIGHT")
    assert pred == tuple(tuple(r) for r in right)

    hud_src = '''
def step_fn(before, action):
    rows = [list(line) for line in before.ascii.splitlines()]
    pos = None
    for r in range(1, len(rows)):
        for c, ch in enumerate(rows[r]):
            if ch == "g":
                pos = (r, c)
    if pos is None:
        return "\\n".join("".join(row) for row in rows)
    r, c = pos
    dc = 1 if action == "RIGHT" else -1 if action == "LEFT" else 0
    nc = c + dc
    if 0 <= nc < len(rows[r]):
        rows[r][c] = "W"
        rows[r][nc] = "g"
    return "\\n".join("".join(row) for row in rows)
'''

    def hud(timer: int, player_c: int) -> list[list[int]]:
        grid = [[0] * 6 for _ in range(5)]
        for col in range(6):
            grid[0][col] = (timer + col) % 16
        grid[3][player_c] = 2
        return grid

    tracker = ResidualTracker(clock_min_n=8, clock_min_rate=0.8)
    player = 1
    before = hud(0, player)
    for t in range(12):
        action = "RIGHT" if t % 2 == 0 else "LEFT"
        player = 2 if action == "RIGHT" else 1
        after = hud(t + 1, player)
        tracker.observe(before, after, action)
        before = after
    residual = tracker.residual_cells()
    ascii_fn = load_step_fn(hud_src)
    assert ascii_fn is not None
    ok = replay_step_fn(ascii_fn, tracker.steps(), residual)
    assert ok.phi1
    assert ok.full_match < ok.n


def test_step_fn_rejects_disallowed_import_and_runtime_os():
    from inference.agent.world_model_host import call_step, load_step_fn

    assert load_step_fn("import os\ndef step_fn(b, a):\n    return b\n") is None
    fn = load_step_fn("def step_fn(b, a):\n    import os\n    return b\n")
    assert fn is not None
    assert call_step(fn, ((0, 0),), "LEFT") is None


def test_execute_checked_blocks_after_online_leak():
    gov = Governor(GovernorConfig(progress_min_actions=40, consolidation=False))
    gov.absorb_snippet(STEP_FN_COLLECT)
    start = _key_board(9, present=True)
    mid = [row[:] for row in start]
    mid[2][1] = 0
    mid[2][2] = 2
    _feed(gov, [("", start), ("RIGHT", mid)])
    fn, report = gov._ensure_world_model_fit()
    assert fn is not None and report is not None and report.phi1
    leaked = [row[:] for row in mid]
    leaked[0][0] = 7
    assert gov.note_if_world_model_mismatch(mid, "RIGHT", leaked)
    assert gov.world_model_blocks_action()
    assert gov.counters.get("world_model_mismatch") == 1
    text = "\n".join(gov.prompt_lines(valid_actions=["LEFT", "RIGHT"]))
    assert "REJECTED" in text
    assert "online mismatch" in text


def test_governor_certified_model_probe_with_ascii_step_fn():
    gov = Governor(GovernorConfig(progress_min_actions=40, consolidation=False))
    gov.absorb_snippet(ASCII_STEP_FN_COLLECT)
    gov._goal_memory.record_levelup(
        before_grid=_key_board(7, present=True),
        after_grid=_key_board(7, present=False),
        action="RIGHT",
        residual=(),
        from_level=1,
        to_level=2,
    )
    start = _key_board(9, present=True)
    mid = [row[:] for row in start]
    mid[2][1] = 0
    mid[2][2] = 2
    _feed(gov, [("", start), ("RIGHT", mid), ("LEFT", start)])
    probe = gov.choose_probe(["LEFT", "RIGHT"], start)
    assert probe is not None
    assert probe["_reason"] == "certified_model"
    assert probe["action"] == "RIGHT"
    text = "\n".join(gov.prompt_lines(valid_actions=["LEFT", "RIGHT"]))
    assert "WORLD-MODEL" in text
    assert "CERTIFIED MODEL PATH" in text



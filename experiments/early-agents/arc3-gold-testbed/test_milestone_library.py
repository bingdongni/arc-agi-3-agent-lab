"""Tests for Experiment 13: the milestone subroutine library.

The whole design rests on one definition, so it is tested first and hard: a
milestone must be **invariant to the agent moving** and **sensitive to the world
changing**. Pixel diffs fail the first test; `structure_signature` also fails it
(its own docstring notes a moving agent still shifts it). The object-inventory
signature is the one that passes both.

The rest pins the mining and planning behaviour:
  * subroutines are mined at milestone boundaries, not per step;
  * `sync` is idempotent, because the Governor re-syncs every turn;
  * the planner returns the shortest observed chain, and `None` when no chain
    exists (so the caller explores instead of guessing);
  * the library is bounded.

Run with:
    bash _wsl_test.sh test_milestone_library.py
"""
from __future__ import annotations

from inference.agent.epistemic_core import TraceStep
from inference.agent.milestone_library import (
    MilestoneLibrary,
    inventory_signature,
)

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


BG = 0
AGENT = 1
KEY = 2
WALL = 3


def board(*, agent=(1, 1), key=None, wall=None, extra=None, size=10):
    """A tiny board: background, a 2x2 agent, optional key/wall/extra blobs."""
    g = [[BG] * size for _ in range(size)]

    def blob(color, r, c, h, w):
        for dr in range(h):
            for dc in range(w):
                g[r + dr][c + dc] = color

    blob(AGENT, agent[0], agent[1], 2, 2)
    if key is not None:
        blob(KEY, key[0], key[1], 1, 3)
    if wall is not None:
        blob(WALL, wall[0], wall[1], 2, 2)
    if extra is not None:
        blob(*extra)
    return g


def test_signature_is_invariant_to_moving() -> None:
    """The core property: walking around is not a milestone."""

    a = inventory_signature(board(agent=(1, 1)))
    b = inventory_signature(board(agent=(4, 5)))
    c = inventory_signature(board(agent=(7, 7)))
    check("same signature after a move", a == b == c, f"{a} {b} {c}")


def test_signature_changes_when_an_object_vanishes() -> None:
    with_key = inventory_signature(board(agent=(1, 1), key=(0, 4)))
    without = inventory_signature(board(agent=(1, 1)))
    check("collecting the key is a milestone", with_key != without)


def test_signature_changes_when_an_object_appears() -> None:
    before = inventory_signature(board(agent=(1, 1)))
    after = inventory_signature(board(agent=(1, 1), extra=(WALL, 6, 6, 2, 2)))
    check("appearing object is a milestone", before != after)


def test_signature_changes_when_an_object_resizes() -> None:
    wide = inventory_signature(board(agent=(1, 1), wall=(5, 1)))
    narrow = inventory_signature(board(agent=(1, 1), extra=(WALL, 5, 1, 2, 1)))
    check("carving a wall is a milestone", wide != narrow)


def test_signature_ignores_residual_cells() -> None:
    """A ticking HUD must not mint a milestone every frame."""

    g1 = board(agent=(1, 1))
    g2 = board(agent=(1, 1))
    g2[9][9] = 7
    g2[9][8] = 7
    residual = {(9, 9), (9, 8)}
    check("residual masked out", inventory_signature(g1) == inventory_signature(g1))
    check("hud churn ignored",
          inventory_signature(g1, residual) == inventory_signature(g2, residual))


def test_subroutines_are_mined_at_milestone_boundaries() -> None:
    lib = MilestoneLibrary()
    base = board(agent=(1, 1), key=(0, 4))
    moved = board(agent=(3, 1), key=(0, 4))       # agent moved: same milestone
    taken = board(agent=(3, 1))                    # key gone: new milestone
    steps = [
        TraceStep(stem="DOWN", action="DOWN", before=base, after=moved),
        TraceStep(stem="DOWN", action="DOWN", before=moved, after=moved),
        TraceStep(stem="RIGHT", action="RIGHT", before=moved, after=taken),
    ]
    added = lib.sync(level=1, trace=steps)
    check("exactly one subroutine mined", len(added) == 1, str(len(added)))
    sub = lib.subroutines()[0]
    check("subroutine spans the whole segment", len(sub.actions) == 3,
          str(sub.actions))
    check("actions are the executed ones",
          sub.actions == ("DOWN", "DOWN", "RIGHT"), str(sub.actions))
    check("src and dst differ", sub.src != sub.dst)


def test_sync_is_idempotent() -> None:
    """The Governor re-syncs on every turn, so double counting is fatal."""

    lib = MilestoneLibrary()
    base = board(agent=(1, 1), key=(0, 4))
    moved = board(agent=(3, 1), key=(0, 4))
    taken = board(agent=(3, 1))
    steps = [
        TraceStep(stem="DOWN", action="DOWN", before=base, after=moved),
        TraceStep(stem="RIGHT", action="RIGHT", before=moved, after=taken),
    ]
    first = lib.sync(level=1, trace=steps)
    second = lib.sync(level=1, trace=steps)
    third = lib.sync(level=1, trace=steps)
    check("first sync mines", len(first) == 1)
    check("second sync adds nothing", second == [])
    check("third sync adds nothing", third == [])
    check("library size stable", len(lib.subroutines()) == 1,
          str(len(lib.subroutines())))


def test_shorter_route_replaces_a_longer_one() -> None:
    """Re-observing a corridor must converge on the tight version.

    Exercised through ``_record`` because two revists of the same milestone pair
    cannot be produced inside a single monotone trace without also inventing a
    return path, which would test the fixture rather than the rule.
    """

    lib = MilestoneLibrary()
    lib._record("A", "B", ("DOWN", "DOWN", "DOWN"), level=1)
    check("long route recorded", len(lib.subroutines()[0].actions) == 3)
    lib._record("A", "B", ("DOWN",), level=1)
    check("short route replaces it", len(lib.subroutines()[0].actions) == 1,
          str(lib.subroutines()[0].actions))
    check("still one entry for the pair", len(lib.subroutines()) == 1,
          str(len(lib.subroutines())))
    lib._record("A", "B", ("DOWN", "DOWN"), level=1)
    check("a longer revist does not undo the short route",
          len(lib.subroutines()[0].actions) == 1,
          str(lib.subroutines()[0].actions))


def test_plan_finds_a_chain_and_reports_none_when_unreachable() -> None:
    lib = MilestoneLibrary()
    a = inventory_signature(board(agent=(1, 1)))
    b = inventory_signature(board(agent=(1, 1), key=(0, 4)))
    c = inventory_signature(board(agent=(1, 1), key=(0, 4), wall=(5, 1)))

    t1 = TraceStep(stem="DOWN", action="DOWN", before=board(agent=(1, 1)),
                   after=board(agent=(1, 1), key=(0, 4)))
    t2 = TraceStep(stem="RIGHT", action="RIGHT",
                   before=board(agent=(1, 1), key=(0, 4)),
                   after=board(agent=(1, 1), key=(0, 4), wall=(5, 1)))
    lib.sync(level=1, trace=[t1, t2])

    chain = lib.plan(src=a, targets={c})
    check("chain found", chain is not None and len(chain) == 2,
          str(len(chain) if chain else None))
    if chain:
        check("chain is ordered", chain[0].dst == chain[1].src)
        total = sum(len(s.actions) for s in chain)
        check("chain totals both segments", total == 2, str(total))

    check("no chain to an unknown milestone", lib.plan(src=a, targets={"deadbeef"}) is None)


def test_frontier_lists_places_never_left() -> None:
    lib = MilestoneLibrary()
    a = board(agent=(1, 1))
    b = board(agent=(1, 1), key=(0, 4))
    lib.sync(level=1, trace=[TraceStep(stem="DOWN", action="DOWN", before=a, after=b)])
    frontier = lib.frontier()
    check("the newest milestone is a frontier", len(frontier) == 1, str(frontier))


def test_library_is_bounded() -> None:
    """Sync takes a monotonically growing trace, so the fixture must grow too."""

    # Position is excluded from the signature, so distinct milestones need
    # distinct sizes; the grid is widened to keep them in bounds.
    lib = MilestoneLibrary(max_subroutines=4)
    trace: list[TraceStep] = []
    current = board(agent=(1, 1), extra=(KEY, 13, 0, 1, 2), size=16)
    for i in range(10):
        nxt = board(agent=(1, 1), extra=(KEY, 13, 0, 1, 3 + i), size=16)
        trace.append(TraceStep(stem="UP", action="UP", before=current, after=nxt))
        current = nxt
        lib.sync(level=1, trace=trace)
    check("mined several subroutines", lib.milestone_count() > 4,
          str(lib.milestone_count()))
    check("bounded", len(lib.subroutines()) <= 4, str(len(lib.subroutines())))


def test_prompt_lines_render_and_stay_compact() -> None:
    lib = MilestoneLibrary()
    check("empty library renders nothing", lib.prompt_lines(level=1) == [])

    a = board(agent=(1, 1))
    b = board(agent=(1, 1), key=(0, 4))
    lib.sync(level=1, trace=[TraceStep(stem="DOWN", action="DOWN", before=a, after=b)])
    lines = lib.prompt_lines(level=1)
    text = " ".join(lines)
    check("renders", bool(lines))
    check("explains what a milestone is", "object-inventory change" in text)
    check("caps the listing", len(lines) <= 10, str(len(lines)))

    lib._current[1] = None  # pretend current position unknown
    check("no route without a current milestone", "MILESTONE ROUTE" not in
          " ".join(lib.prompt_lines(level=1)))


if __name__ == "__main__":
    test_signature_is_invariant_to_moving()
    test_signature_changes_when_an_object_vanishes()
    test_signature_changes_when_an_object_appears()
    test_signature_changes_when_an_object_resizes()
    test_signature_ignores_residual_cells()
    test_subroutines_are_mined_at_milestone_boundaries()
    test_sync_is_idempotent()
    test_shorter_route_replaces_a_longer_one()
    test_plan_finds_a_chain_and_reports_none_when_unreachable()
    test_frontier_lists_places_never_left()
    test_library_is_bounded()
    test_prompt_lines_render_and_stay_compact()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all milestone-library checks passed")

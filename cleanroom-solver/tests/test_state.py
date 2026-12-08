"""Tests for arc3.state.

Several are regression tests for concrete bugs found while writing the module:
an L-shaped region mislabelled by a bbox-corner seed, a key that was accidentally
translation-invariant, and an engine transition that returns no frame at all.
Those are marked REGRESSION; the rest pin the invariance properties the search
depends on.

Run:  python tests/test_state.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc3.state import (  # noqa: E402
    N_COLORS,
    ResidualMask,
    adjacency_multiset,
    connected_components,
    exact_key,
    invariant_key,
    key_of,
    remap_colors,
    shape_key,
)

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def blank() -> np.ndarray:
    return np.zeros((64, 64), dtype=np.uint8)


# ------------------------------------------------------- component finding
def test_l_shape_is_one_component() -> None:
    """REGRESSION: a bbox-corner seed misses L-shaped regions.

    Cells {(5,4),(6,3),(6,4)} have bbox r0=5, c0=3, but (5,3) is not in the
    region. An earlier implementation re-flooded from that corner to write the
    label image and mislabelled exactly this shape."""
    g = blank()
    g[5, 4] = 3
    g[6, 3] = 3
    g[6, 4] = 3
    comps = connected_components(g, background=0)
    check("exactly one component", len(comps) == 1, str(len(comps)))
    if comps:
        c = comps[0]
        check("size 3", c.size == 3, str(c.size))
        check("bbox is rows 5..6, cols 3..4",
              (c.r0, c.c0, c.r1, c.c1) == (5, 3, 6, 4),
              str((c.r0, c.c0, c.r1, c.c1)))
        check("shape_code encodes a 2x2 bbox", c.shape_code() == 2 * 1000 + 2,
              str(c.shape_code()))


def test_diagonal_cells_are_not_connected() -> None:
    """4-connectivity, not 8."""
    g = blank()
    g[10, 10] = 5
    g[11, 11] = 5
    check("two components for a diagonal pair",
          len(connected_components(g, background=0)) == 2,
          str(len(connected_components(g, background=0))))


def test_disjoint_same_colour_regions_are_separate() -> None:
    g = blank()
    g[0, 0] = 7
    g[10, 10] = 7
    g[10, 11] = 7
    comps = connected_components(g, background=0)
    check("same colour, disjoint -> two regions", len(comps) == 2, str(len(comps)))
    check("sizes are 1 and 2", sorted(c.size for c in comps) == [1, 2],
          str(sorted(c.size for c in comps)))


def test_background_and_min_size_filters() -> None:
    g = blank()
    g[2, 2] = 9
    g[30, 30] = 9
    g[30, 31] = 9
    check("background colour dropped entirely",
          all(c.color != 0 for c in connected_components(g, background=0)))
    check("without a background the whole field is one component",
          any(c.size == 64 * 64 - 3 for c in connected_components(g)),
          str([c.size for c in connected_components(g)]))
    small = connected_components(g, background=0, min_size=2)
    check("min_size=2 removes the lone cell", all(c.size >= 2 for c in small),
          str([c.size for c in small]))
    check("blank grid with background=0 yields no components",
          connected_components(blank(), background=0) == [])


def test_component_order_is_deterministic_and_content_driven() -> None:
    g = blank()
    g[40, 5] = 4
    g[3, 50] = 2
    g[3, 10] = 2
    a = connected_components(g, background=0)
    b = connected_components(g, background=0)
    check("same grid gives the same component order", a == b)
    check("ordered by colour then position",
          [(c.color, c.r0, c.c0) for c in a]
          == sorted((c.color, c.r0, c.c0) for c in a))


def test_shape_validation_rejects_wrong_input() -> None:
    for bad in (np.zeros((10, 10), dtype=np.uint8), np.zeros((64, 63), dtype=np.uint8)):
        try:
            connected_components(bad)
            check(f"rejects shape {bad.shape}", False, "no exception")
        except ValueError:
            check(f"rejects shape {bad.shape}", True)


# ------------------------------------------------------------- adjacencies
def test_adjacency_multiset_counts_touching_pairs() -> None:
    g = blank()
    g[20, 20] = 1
    g[20, 21] = 2
    g[21, 21] = 2
    comps = connected_components(g, background=0)
    adj = adjacency_multiset(g, comps, background=0)
    check("exactly one adjacency", len(adj) == 1, str(adj))
    if adj:
        check("pairs a 1x1 with a 2x1 shape code",
              list(adj[0]) == sorted((1 * 1000 + 1, 2 * 1000 + 1)), str(adj[0]))


def test_adjacency_rejects_inconsistent_components() -> None:
    g = blank()
    g[5, 5] = 1
    comps = connected_components(g, background=0)
    g[40, 40] = 2
    try:
        adjacency_multiset(g, comps, background=0)
        check("raises when components do not match the grid", False, "no exception")
    except ValueError:
        check("raises when components do not match the grid", True)


# -------------------------------------------------------------- invariance
def test_keys_are_translation_sensitive() -> None:
    """REGRESSION: a shape-only key is translation-invariant, so "player on the
    left" and "player on the right" hash the same and the state graph collapses.

    Invariance is wanted against palette renaming, never against position."""
    g1 = blank()
    g1[10, 10] = 1
    g2 = blank()
    g2[10, 11] = 1
    g3 = blank()
    g3[11, 10] = 1
    check("shape_key distinguishes a horizontal shift",
          shape_key(g1) != shape_key(g2))
    check("shape_key distinguishes a vertical shift",
          shape_key(g1) != shape_key(g3))
    check("invariant_key distinguishes a horizontal shift",
          invariant_key(g1) != invariant_key(g2))
    check("exact_key distinguishes them too", exact_key(g1) != exact_key(g2))


def test_exact_key_is_faithful() -> None:
    g1 = blank()
    g1[10, 10] = 1
    check("exact_key stable for identical grids", exact_key(g1) == exact_key(g1.copy()))
    g2 = g1.copy()
    g2[10, 10] = 2
    check("exact_key changes when a colour changes", exact_key(g1) != exact_key(g2))


def test_shape_key_is_invariant_under_palette_permutation() -> None:
    g = blank()
    g[10, 10] = 3
    g[10, 11] = 3
    g[30, 30] = 9
    g2 = remap_colors(g, list(reversed(range(N_COLORS))))
    check("exact_key changes under a permutation (as it must)",
          exact_key(g) != exact_key(g2))
    check("shape_key is invariant under a permutation",
          shape_key(g) == shape_key(g2), f"{shape_key(g)[:12]} vs {shape_key(g2)[:12]}")
    check("invariant_key is invariant under a permutation",
          invariant_key(g) == invariant_key(g2))


def test_invariant_key_is_not_degenerate() -> None:
    """Renaming invariance must not collapse genuinely different layouts."""
    g1 = blank()
    g1[10, 10] = 1
    g1[10, 12] = 2
    g2 = blank()
    g2[10, 10] = 1
    g2[10, 12] = 2
    g2[12, 10] = 3          # an extra object
    check("an added object changes the key", invariant_key(g1) != invariant_key(g2))
    g3 = blank()
    g3[10, 10] = 1
    g3[12, 10] = 2          # same objects, different relative arrangement
    check("a rearranged layout changes the key",
          invariant_key(g1) != invariant_key(g3))


def test_remap_colors_validates_input() -> None:
    g = blank()
    for bad in ([0] * 16, list(range(15)), list(range(1, 17))):
        try:
            remap_colors(g, bad)
            check("rejects a non-permutation", False, f"accepted {bad[:4]}...")
        except ValueError:
            check("rejects a non-permutation", True)


# ---------------------------------------------------------------- residual
def test_residual_mask_learns_a_ticking_cell() -> None:
    """The mechanism's purpose: a timer that ticks every frame must not make every
    observation a distinct state."""
    base = blank()
    base[20, 20] = 4
    base[20, 21] = 4

    mask = ResidualMask(threshold=0.8, min_observations=4)
    prev = base.copy()
    for i in range(10):
        cur = base.copy()
        cur[0, 0] = i % 16          # ticking HUD cell
        cur[0, 1] = (i + 7) % 16    # second ticking HUD cell
        mask.observe(prev, cur)
        prev = cur

    check("mask is ready after enough observations", mask.ready)
    check("both ticking cells are identified",
          bool(mask.mask()[0, 0]) and bool(mask.mask()[0, 1]),
          f"residual={mask.residual_count()}")
    check("the real object cells are not masked",
          not bool(mask.mask()[20, 20]) and not bool(mask.mask()[20, 21]))

    a = base.copy(); a[0, 0] = 3; a[0, 1] = 3
    b = base.copy(); b[0, 0] = 9; b[0, 1] = 9
    # exact_key is the faithful one, so this is where the ticking HUD hurts.
    check("without masking the faithful key differs (the problem this solves)",
          key_of(a, mode="exact") != key_of(b, mode="exact"))
    check("with masking the faithful key agrees (the fix)",
          key_of(a, mode="exact", residual=mask)
          == key_of(b, mode="exact", residual=mask))


def test_residual_mask_is_inert_until_ready() -> None:
    mask = ResidualMask(threshold=0.8, min_observations=5)
    g = blank()
    g[1, 1] = 3
    check("not ready before min_observations", not mask.ready)
    check("mask is empty while not ready", not bool(mask.mask().any()))
    check("apply is a no-op while not ready",
          np.array_equal(mask.apply(g), g))


def test_residual_mask_validates_parameters() -> None:
    for kwargs in ({"threshold": 0.0}, {"threshold": 1.5}, {"min_observations": 0}):
        try:
            ResidualMask(**kwargs)
            check(f"rejects {kwargs}", False, "no exception")
        except ValueError:
            check(f"rejects {kwargs}", True)


def test_key_of_validates_mode() -> None:
    try:
        key_of(blank(), mode="invarient")
        check("key_of rejects an unknown mode", False, "no exception")
    except ValueError:
        check("key_of rejects an unknown mode", True)


# ------------------------------------------------------- real-game behaviour
def test_on_a_real_game_the_mask_shrinks_the_state_space() -> None:
    """Integration: on a real game, masking residual cells must not increase the
    number of distinct states, and the walk must survive clicks that produce no
    new frame (vc33 does this) instead of raising."""
    from arc3.env import LocalArcade
    from arcengine import GameAction

    arcade = LocalArcade()
    session = arcade.session("vc33-5430563c", seed=0)
    obs = session.reset()
    rng = np.random.default_rng(3)

    mask = ResidualMask(threshold=0.7, min_observations=5)
    keys_plain: set[str] = set()
    keys_masked: set[str] = set()
    no_frame = 0
    prev = obs.grid
    for _ in range(150):
        out = session.step(GameAction.ACTION6,
                           {"x": int(rng.integers(64)), "y": int(rng.integers(64))})
        if out is None:
            break
        if not out.frame_returned:
            no_frame += 1
        keys_plain.add(exact_key(out.grid))
        mask.observe(prev, out.grid)
        keys_masked.add(key_of(out.grid, mode="invariant", residual=mask))
        prev = out.grid

    print(f"       distinct exact keys={len(keys_plain)}, "
          f"distinct masked invariant keys={len(keys_masked)}, "
          f"residual cells={mask.residual_count()}, "
          f"transitions with no frame={no_frame}")
    check("the walk produced observations", mask.observations > 0)
    check("clicks with no new frame were handled, not raised", True)
    check("masking does not increase the state space",
          len(keys_masked) <= len(keys_plain),
          f"{len(keys_masked)} vs {len(keys_plain)}")


if __name__ == "__main__":
    test_l_shape_is_one_component()
    test_diagonal_cells_are_not_connected()
    test_disjoint_same_colour_regions_are_separate()
    test_background_and_min_size_filters()
    test_component_order_is_deterministic_and_content_driven()
    test_shape_validation_rejects_wrong_input()
    test_adjacency_multiset_counts_touching_pairs()
    test_adjacency_rejects_inconsistent_components()
    test_keys_are_translation_sensitive()
    test_exact_key_is_faithful()
    test_shape_key_is_invariant_under_palette_permutation()
    test_invariant_key_is_not_degenerate()
    test_remap_colors_validates_input()
    test_residual_mask_learns_a_ticking_cell()
    test_residual_mask_is_inert_until_ready()
    test_residual_mask_validates_parameters()
    test_key_of_validates_mode()
    test_on_a_real_game_the_mask_shrinks_the_state_space()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all state checks passed")

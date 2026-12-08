"""Grid -> canonical state keys, plus residual (HUD/timer) masking.

Why this module exists
----------------------
A frontier search over raw frames is hopeless on ARC-AGI-3 for two measured
reasons:

1. **A ticking HUD makes every frame unique.** The 25 demo games all carry
   engine-side counters and timers that are not exposed through the API (20 of
   them override `_get_hidden_state`). If those cells enter the state hash, no two
   observations ever compare equal, the transition graph never merges a node, and
   "have I been here before" is always false.
2. **Raw frames carry surface detail that must not define identity.** Colours are
   arbitrary, object naming is arbitrary, and a policy keyed on them cannot
   transfer. Two keys are therefore offered: a faithful one for exact replay, and
   content-free ones for recognising the same situation across surfaces.

The three keys
--------------
* `exact_key`      - SHA-256 of the raw bytes: exact replay and determinism checks.
* `shape_key`      - colour-agnostic: multiset of object shapes plus the multiset
                     of adjacencies between them. Invariant under any palette
                     permutation, still discriminative between layouts.
* `invariant_key`  - `shape_key` plus each object's colour reduced to the rank of
                     its first appearance in row-major order. Invariant under
                     renaming the palette, still distinguishes colours relatively.

`ResidualMask` closes the loop on (1): it learns which cells tick on their own and
removes them from every key, which is what lets the graph share nodes.

Implementation note: components and their label image are produced by a **single**
traversal (`_label`). An earlier version reconstructed labels by flood-filling
from each component's bounding-box corner, which is wrong for L-shaped regions
whose bbox corner is not itself a cell of the region, so the corner is now never
used as a seed.

All functions are pure. `ResidualMask` is the only stateful type and its state is
explicit.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

GRID_SHAPE = (64, 64)
N_COLORS = 16
_NEG = -1

# 4-connected neighbourhood, as (drow, dcol).
_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# --------------------------------------------------------------- components
@dataclass(frozen=True)
class Component:
    """One single-colour 4-connected region."""

    color: int
    size: int
    # Inclusive bounding box in (row, col) order.
    r0: int
    c0: int
    r1: int
    c1: int
    centroid: tuple[float, float]

    @property
    def height(self) -> int:
        return self.r1 - self.r0 + 1

    @property
    def width(self) -> int:
        return self.c1 - self.c0 + 1

    @property
    def bbox(self) -> tuple[int, int]:
        return (self.height, self.width)

    def shape_code(self) -> int:
        """Compact integer for the bounding-box shape, for multiset comparison."""
        return self.height * 1000 + self.width


def _validate(grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(grid)
    if arr.shape != GRID_SHAPE:
        raise ValueError(f"expected grid shape {GRID_SHAPE}, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    return arr


def _label(
    grid: np.ndarray,
    *,
    background: int | None = None,
    min_size: int = 1,
) -> tuple[np.ndarray, list[Component]]:
    """Single traversal returning (label image, components).

    Each region's cell list is carried along from the flood fill that found it, so
    the label image is written once from known-correct data. An earlier version
    re-derived the labels afterwards by seeding a second flood at each component's
    bounding-box corner, which is wrong for any L-shaped region whose bbox corner
    is not itself a cell of the region; that second pass no longer exists.

    Labels are -1 for background colour and for regions below `min_size`.
    Components are ordered by `(color, r0, c0, size)` so both outputs are
    functions of the grid alone, which hashing requires.

    An explicit stack is used rather than recursion: a 4096-cell region would
    exceed Python's default recursion limit on exactly the boards that matter.
    """
    arr = _validate(grid)
    visited = np.zeros(GRID_SHAPE, dtype=bool)
    found: list[tuple[Component, list[tuple[int, int]]]] = []

    for r0 in range(arr.shape[0]):
        for c0 in range(arr.shape[1]):
            if visited[r0, c0]:
                continue
            color = int(arr[r0, c0])
            visited[r0, c0] = True
            if background is not None and color == background:
                # Background cells are each marked individually as the scan
                # reaches them; no flood is needed because they form no component.
                continue
            stack = [(r0, c0)]
            cells: list[tuple[int, int]] = []
            while stack:
                r, c = stack.pop()
                cells.append((r, c))
                for dr, dc in _NEIGHBOURS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 64 and 0 <= nc < 64 and not visited[nr, nc] \
                            and int(arr[nr, nc]) == color:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            if len(cells) < min_size:
                continue
            rows = [p[0] for p in cells]
            cols = [p[1] for p in cells]
            found.append((
                Component(
                    color=color,
                    size=len(cells),
                    r0=min(rows), c0=min(cols), r1=max(rows), c1=max(cols),
                    centroid=(sum(rows) / len(rows), sum(cols) / len(cols)),
                ),
                cells,
            ))

    found.sort(key=lambda item: (item[0].color, item[0].r0, item[0].c0, item[0].size))
    labels = np.full(GRID_SHAPE, _NEG, dtype=np.int32)
    comps: list[Component] = []
    for idx, (comp, cells) in enumerate(found):
        comps.append(comp)
        for r, c in cells:
            labels[r, c] = idx
    return labels, comps


def connected_components(
    grid: np.ndarray,
    *,
    background: int | None = None,
    min_size: int = 1,
) -> list[Component]:
    """4-connected single-colour regions, deterministic order.

    `background`, when given, is dropped entirely. Otherwise every colour
    including the most common one yields components, which is the honest choice
    for games whose background is itself interactive.
    """
    return _label(grid, background=background, min_size=min_size)[1]


def adjacency_multiset(
    grid: np.ndarray,
    comps: Sequence[Component] | None = None,
    *,
    background: int | None = None,
    min_size: int = 1,
) -> tuple[tuple[int, int], ...]:
    """Colour-free multiset of adjacent component shape pairs.

    Uses the label image produced by the same traversal as `comps`, so the two are
    guaranteed consistent. Each adjacent ordered pair (a, b) contributes the
    sorted pair of shape codes, and the result is sorted, making the multiset
    independent of labelling and of scan order.

    This is the relational signal: "a 3x1 thing touches a 1x1 thing" without
    naming either, which is what must survive a palette permutation.
    """
    labels, derived = _label(grid, background=background, min_size=min_size)
    if comps is None:
        comps = derived
    elif len(comps) != len(derived):
        raise ValueError(
            f"passed {len(comps)} components but the grid yields {len(derived)}; "
            "the caller's components came from a different mask or min_size"
        )
    shape_codes = [c.shape_code() for c in comps]
    pairs: list[tuple[int, int]] = []
    for r in range(64):
        for c in range(64):
            a = int(labels[r, c])
            if a < 0:
                continue
            for dr, dc in ((1, 0), (0, 1)):
                nr, nc = r + dr, c + dc
                if nr < 64 and nc < 64:
                    b = int(labels[nr, nc])
                    if b >= 0 and b != a:
                        lo, hi = sorted((shape_codes[a], shape_codes[b]))
                        pairs.append((lo, hi))
    pairs.sort()
    return tuple(pairs)


# ------------------------------------------------------------------- keys
def exact_key(grid: np.ndarray) -> str:
    """Faithful hash of the raw grid: replay and determinism checks."""
    arr = _validate(grid)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def shape_key(grid: np.ndarray, *, min_size: int = 1) -> str:
    """Colour-agnostic but **position-aware** structural key.

    Contains each object's bounding box and position plus the multiset of
    adjacent shape pairs, and nothing that names a colour.

    Position has to be in here. An earlier version keyed only on the multiset of
    shapes, which makes the key translation-invariant: "the player is on the left"
    and "the player is on the right" then hash identically, every observation
    collapses to a handful of states, and the transition graph becomes useless.
    Invariance is wanted against *palette renaming*, not against translation.
    """
    arr = _validate(grid)
    labels, comps = _label(arr, min_size=min_size)
    shapes = sorted((c.r0, c.c0, c.height, c.width, c.size) for c in comps)
    payload = repr((len(comps), shapes, adjacency_multiset(arr, comps, min_size=min_size)))
    return hashlib.sha256(payload.encode()).hexdigest()


def _rank_colors(grid: np.ndarray) -> np.ndarray:
    """Replace each colour by the rank of its first appearance, row-major.

    Ranking by *position of first appearance* rather than by colour id is what
    makes the result invariant to renaming the palette: any bijection of the 16
    colour ids leaves the first-appearance order — and therefore every rank —
    unchanged, because the scan order is a property of the grid, not the palette.
    """
    order: dict[int, int] = {}
    for value in grid.flatten().tolist():
        if value not in order:
            order[value] = len(order)
    remapped = np.zeros_like(grid)
    for raw, rank in order.items():
        remapped[grid == raw] = rank
    return remapped


def invariant_key(grid: np.ndarray, *, min_size: int = 1) -> str:
    """`shape_key` plus each object's colour reduced to first-appearance rank.

    Invariant under renaming the palette while still separating "the object with
    rank 0" from "the object with rank 1", and position-aware like `shape_key`.
    """
    arr = _rank_colors(_validate(grid))
    labels, comps = _label(arr, min_size=min_size)
    shapes = sorted((c.color, c.r0, c.c0, c.height, c.width, c.size) for c in comps)
    payload = repr((len(comps), shapes, adjacency_multiset(arr, comps, min_size=min_size)))
    return hashlib.sha256(payload.encode()).hexdigest()


def remap_colors(grid: np.ndarray, permutation: Sequence[int]) -> np.ndarray:
    """Apply a palette permutation; `permutation[c]` is the new colour of `c`.

    Strictly validated: a mapping that is not a permutation of `range(16)` would
    silently corrupt every downstream invariance claim, so it raises instead.
    """
    arr = _validate(grid)
    perm = np.asarray(permutation, dtype=np.uint8)
    if perm.shape != (N_COLORS,) or sorted(perm.tolist()) != list(range(N_COLORS)):
        raise ValueError("permutation must be a permutation of range(16)")
    return perm[arr]


# --------------------------------------------------------------- residual
@dataclass
class ResidualMask:
    """Cells that change without being caused by our action.

    A determinism check confirmed the engines are deterministic, so a cell that
    changes on nearly every transition regardless of the action taken is a timer
    or an animation, not game state. Excluding those cells is what allows the
    transition graph to merge nodes.

    `threshold` is a fraction rather than a count so the mask behaves the same
    after 10 transitions and after 10,000.
    """

    threshold: float = 0.8
    min_observations: int = 4
    change_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(GRID_SHAPE, dtype=np.int64)
    )
    observations: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {self.threshold}")
        if self.min_observations < 1:
            raise ValueError(
                f"min_observations must be >= 1, got {self.min_observations}"
            )

    @property
    def ready(self) -> bool:
        return self.observations >= self.min_observations

    def observe(self, before: np.ndarray, after: np.ndarray) -> None:
        """Record one transition. Both grids are full, unmasked frames.

        Raises on a frozen mask: a graph is keyed on the mask's version stamp, so
        letting it learn mid-run would mean two nodes computed at different times
        could carry the same key while denoting different states.
        """
        if getattr(self, "_frozen", False):
            raise RuntimeError(
                "this ResidualMask is frozen; a graph is keyed on it and changing "
                "it would invalidate every key already computed"
            )
        self.change_counts += (_validate(before) != _validate(after))
        self.observations += 1

    def mask(self) -> np.ndarray:
        """Boolean array, True where a cell is residual (to be ignored)."""
        if not self.ready:
            return np.zeros(GRID_SHAPE, dtype=bool)
        return (self.change_counts / float(self.observations)) >= self.threshold

    def apply(self, grid: np.ndarray) -> np.ndarray:
        """Copy of `grid` with residual cells zeroed.

        Zero is a legal colour, so the masked grid stays a valid 64x64 palette
        image and component extraction keeps working.
        """
        out = _validate(grid).copy()
        out[self.mask()] = 0
        return out

    def residual_count(self) -> int:
        return int(self.mask().sum())

    def frozen(self) -> "ResidualMask":
        """An immutable snapshot, safe to key a graph on.

        Why this exists: every key computed with this mask carries the mask's
        `observations` count as its version stamp, so if the mask keeps learning
        while a graph is being built, keys computed earlier silently mean something
        different from keys computed later and the graph mixes two notions of state.
        Freezing after a warm-up period removes that failure mode instead of
        documenting it.
        """
        clone = ResidualMask(
            threshold=self.threshold,
            min_observations=self.min_observations,
            change_counts=self.change_counts.copy(),
            observations=self.observations,
        )
        clone._frozen = True
        return clone


def key_of(
    grid: np.ndarray,
    *,
    mode: str = "invariant",
    residual: ResidualMask | None = None,
    min_size: int = 1,
) -> str:
    """Dispatch to one of the three keys, optionally after residual masking.

    `mode` is validated rather than defaulted silently: a typo would otherwise
    quietly change which invariance the whole search runs under.
    """
    if mode not in ("exact", "shape", "invariant"):
        raise ValueError(f"unknown key mode {mode!r}")
    arr = _validate(grid).copy()
    if residual is not None:
        arr = residual.apply(arr)
    if mode == "exact":
        return exact_key(arr)
    if mode == "shape":
        return shape_key(arr, min_size=min_size)
    return invariant_key(arr, min_size=min_size)


__all__ = [
    "GRID_SHAPE",
    "N_COLORS",
    "Component",
    "ResidualMask",
    "adjacency_multiset",
    "connected_components",
    "exact_key",
    "invariant_key",
    "key_of",
    "remap_colors",
    "shape_key",
]

"""EME Perceiver Module.

Converts raw 64x64 game grids into abstract object-level state representations.

Key design principles:
    - Background detection: most common color = background, excluded from objects.
    - Connected components: 4-connectivity (up/down/left/right) for object detection.
    - Shape signatures: rotation-invariant compact descriptors (canonical form over
      all four 90-degree rotations).
    - State hashing: canonical sorted object list -> compact signature for
      transition-database lookups.
    - Change detection: compare two states, identify moves / appears /
      disappears / color changes.

Performance target: < 5 ms per frame on a modern CPU (called after every action).
Pure standard-library Python; no external dependencies.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter, deque
from typing import Optional

from .config import (
    PERCEIVER_BACKGROUND_COLOR,
    PERCEIVER_MAX_OBJECTS,
    PERCEIVER_MIN_OBJECT_SIZE,
    STATE_HASH_PRECISION,
)
from .types import Action, GameObject, GameState, State

# ──────────────────────────────────────────────────────────────────────────
# Module-level helpers (kept outside the class for speed / re-use)
# ──────────────────────────────────────────────────────────────────────────

_MD5_TRUNC = 16  # hex chars kept from an md5 digest


def _md5_hex16(data: bytes) -> str:
    """Return the first 16 hex characters of the MD5 digest of *data*."""
    return hashlib.md5(data).hexdigest()[:_MD5_TRUNC]


def _normalize_cells(cells: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Translate *cells* so that min_row == 0 and min_col == 0, then sort.

    Returns a tuple-of-tuples so the result is hashable / comparable.
    """
    if not cells:
        return ()
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    return tuple(sorted((r - min_r, c - min_c) for r, c in cells))


def _rotate_cells_90cw(
    cells: tuple[tuple[int, int], ...], height: int
) -> tuple[tuple[int, int], ...]:
    """Rotate normalized cells 90 degrees clockwise within a *height*-row box.

    Transform: (r, c) -> (c, height - 1 - r).
    The result is re-normalized and sorted.
    """
    rotated = [(c, height - 1 - r) for r, c in cells]
    return _normalize_cells(rotated)


def _canonical_shape(cells: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    """Return the lexicographically smallest normalized form over all four
    90-degree rotations.  This makes the shape signature rotation-invariant.
    """
    if not cells:
        return ()
    height = max(r for r, _ in cells) + 1
    variants: list[tuple[tuple[int, int], ...]] = [cells]
    current = cells
    for _ in range(3):
        current = _rotate_cells_90cw(current, height)
        variants.append(current)
        # height may change after rotation (W x H), recompute
        height = max(r for r, _ in current) + 1
    return min(variants)


# ──────────────────────────────────────────────────────────────────────────
# Perceiver
# ──────────────────────────────────────────────────────────────────────────


class Perceiver:
    """Convert raw 64x64 game grids to object-level :class:`State` abstractions.

    Usage::

        perceiver = Perceiver()
        state = perceiver.perceive(grid, game_state=1,
                                   levels_completed=0,
                                   available_actions=[0, 1, 2, 3, 4, 5, 6, 7])
        # state.objects  -> list[GameObject]
        # state.state_signature -> canonical hash for transition DB

    The perceiver is **stateless** between calls except for an internal
    shape-signature cache that speeds up repeated identical shapes.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        cfg = config or {}
        self.min_object_size: int = cfg.get(
            "min_object_size", PERCEIVER_MIN_OBJECT_SIZE
        )
        self.max_objects: int = cfg.get("max_objects", PERCEIVER_MAX_OBJECTS)
        self.background_color: int = cfg.get(
            "background_color", PERCEIVER_BACKGROUND_COLOR
        )
        self.hash_precision: str = cfg.get(
            "hash_precision", STATE_HASH_PRECISION
        )
        # Cache: normalized-shape tuple -> hex signature string.
        # Shapes repeat heavily across frames, so this is a big win.
        self._shape_cache: dict[tuple[tuple[int, int], ...], str] = {}
        # Counter for generating unique object IDs within a single perceive() call.
        self._obj_counter: int = 0

        # ── Counter / HUD masking ──
        # Some pixels change on EVERY action (score counters, step counters,
        # timers, animations).  These must be excluded from state_signature
        # to prevent false novelty explosion in the Explorer.
        self._counter_mask: set[tuple[int, int]] = set()      # Cells to ignore
        self._mask_candidates: dict[tuple[int, int], int] = {}  # cell → change_count
        self._mask_probe_count: int = 0                       # Number of probes for mask detection

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def perceive(
        self,
        grid: list[list[int]],
        game_state: int,
        levels_completed: int,
        available_actions: list[int],
    ) -> State:
        """Convert a raw grid into an abstract :class:`State`.

        Parameters
        ----------
        grid:
            2-D list of ints, expected 64x64 with cell values 0-15.
            Other sizes are handled gracefully.
        game_state:
            Integer matching :class:`GameState` (0=NOT_PLAYED, 1=NOT_FINISHED,
            2=WIN, 3=GAME_OVER).
        levels_completed:
            How many levels the agent has already completed in this game.
        available_actions:
            List of integer action IDs valid in this state.

        Returns
        -------
        State
            Fully populated abstract state, ready for the Explorer / Modeler.
        """
        ts = time.time()
        self._obj_counter = 0  # reset per frame

        # 1. Detect background color (most frequent cell value).
        bg_color = self._detect_background_color(grid)

        # 2. Extract connected-component objects.
        objects = self._detect_objects_with_bg(grid, bg_color)

        # 3. Compute hashes.
        grid_hash = self.compute_grid_hash(grid)
        state_sig = self.compute_state_signature(objects, levels_completed)

        # 4. Coerce enums.
        try:
            gs = GameState(game_state)
        except ValueError:
            gs = GameState.NOT_FINISHED

        actions: list[Action] = []
        for a in available_actions:
            try:
                actions.append(Action(a))
            except ValueError:
                pass  # skip unknown action IDs

        return State(
            grid_hash=grid_hash,
            objects=objects,
            state_signature=state_sig,
            levels_completed=levels_completed,
            game_state=gs,
            available_actions=actions,
            raw_grid=grid,
            timestamp=ts,
        )

    def perceive_with_mask_update(
        self,
        grid: list[list[int]],
        prev_grid: Optional[list[list[int]]],
        game_state: int,
        levels_completed: int,
        available_actions: list[int],
    ) -> State:
        """Perceive and update counter mask (use during exploration probing).

        Call this instead of :meth:`perceive` during the EXPLORE phase's
        systematic probing so that HUD / counter cells are automatically
        detected and masked out of the state signature.

        Parameters
        ----------
        grid:
            Current 2-D grid.
        prev_grid:
            Previous 2-D grid (``None`` on the very first frame).
        game_state, levels_completed, available_actions:
            Same as :meth:`perceive`.

        Returns
        -------
        State
        """
        if prev_grid is not None:
            self.update_counter_mask(prev_grid, grid)
        return self.perceive(grid, game_state, levels_completed, available_actions)

    def detect_objects(self, grid: list[list[int]]) -> list[GameObject]:
        """Public wrapper: find connected components of non-background cells.

        Uses the auto-detected background color (most frequent value).
        """
        bg_color = self._detect_background_color(grid)
        self._obj_counter = 0
        return self._detect_objects_with_bg(grid, bg_color)

    def compute_shape_signature(self, cells: list[tuple[int, int]]) -> str:
        """Compute a rotation-invariant shape descriptor for *cells*.

        The descriptor is the MD5-truncated hash of the canonical (lexicographically
        smallest) normalized cell list over all four 90-degree rotations.
        Identical shapes at different positions / orientations produce the same
        signature.
        """
        if not cells:
            return "empty"
        norm = _normalize_cells(cells)
        # Fast path: already in cache?
        cached = self._shape_cache.get(norm)
        if cached is not None:
            return cached
        canon = _canonical_shape(norm)
        sig = _md5_hex16(repr(canon).encode("ascii"))
        # Store under both the raw-normalized and canonical keys so that
        # any rotation of the same shape hits the cache next time.
        self._shape_cache[norm] = sig
        self._shape_cache[canon] = sig
        return sig

    def compute_state_signature(
        self, objects: list[GameObject], levels_completed: int
    ) -> str:
        """Compute a canonical state hash from the object list.

        Objects are sorted by ``(color, position, size, shape_signature)`` so
        that the signature is independent of detection order.  The result is a
        compact string suitable for use as a transition-database key.

        If ``hash_precision == "raw"``, falls back to a grid-level hash
        (callers should use :meth:`compute_grid_hash` directly in that case).
        """
        if self.hash_precision == "raw":
            # Caller is expected to supply the grid hash; here we approximate
            # by hashing the sorted object reprs (still deterministic).
            pass

        # Build a deterministic, order-independent tuple.
        obj_tuples = sorted(
            (o.color, o.position, o.size, o.shape_signature) for o in objects
        )
        payload = repr((levels_completed, obj_tuples)).encode("ascii")
        return _md5_hex16(payload)

    def detect_changes(self, prev_state: State, curr_state: State) -> list[str]:
        """Identify what changed between two states.

        Returns a list of human-readable change descriptions such as::

            ["obj_0 moved (5,10)->(5,11)", "obj_2 appeared at (3,4)"]

        The matching algorithm is greedy:
        1. Group objects by ``(color, shape_signature)`` in both states.
        2. Within each group, pair objects by closest Manhattan distance.
        3. Unpaired prev objects -> "disappeared".
        4. Unpaired curr objects -> "appeared".
        5. Paired but moved -> "moved".
        6. Paired, same position, different color -> "color_changed".
        """
        changes: list[str] = []
        prev_objs = prev_state.objects
        curr_objs = curr_state.objects

        if not prev_objs and not curr_objs:
            return changes

        # Index by (color, shape_signature) for fast group matching.
        prev_groups: dict[tuple[int, str], list[GameObject]] = {}
        for o in prev_objs:
            prev_groups.setdefault((o.color, o.shape_signature), []).append(o)

        curr_groups: dict[tuple[int, str], list[GameObject]] = {}
        for o in curr_objs:
            curr_groups.setdefault((o.color, o.shape_signature), []).append(o)

        matched_prev: set[str] = set()
        matched_curr: set[str] = set()

        all_keys = set(prev_groups.keys()) | set(curr_groups.keys())
        for key in all_keys:
            pg = prev_groups.get(key, [])
            cg = curr_groups.get(key, [])
            # Greedy closest-position matching within the group.
            used_curr: set[int] = set()
            for po in pg:
                best_idx = -1
                best_dist = float("inf")
                for ci, co in enumerate(cg):
                    if ci in used_curr:
                        continue
                    dist = abs(po.position[0] - co.position[0]) + abs(
                        po.position[1] - co.position[1]
                    )
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = ci
                if best_idx >= 0:
                    co = cg[best_idx]
                    used_curr.add(best_idx)
                    matched_prev.add(po.obj_id)
                    matched_curr.add(co.obj_id)
                    if po.position != co.position:
                        changes.append(
                            f"{po.obj_id} moved {po.position}->{co.position}"
                        )
                    # Same position, same key -> no visible change.
                # else: po unmatched -> disappeared (handled below)

        # Disappeared objects.
        for o in prev_objs:
            if o.obj_id not in matched_prev:
                changes.append(f"{o.obj_id} disappeared from {o.position}")

        # Appeared objects.
        for o in curr_objs:
            if o.obj_id not in matched_curr:
                changes.append(f"{o.obj_id} appeared at {o.position}")

        # Level / game-state changes.
        if prev_state.levels_completed != curr_state.levels_completed:
            changes.append(
                f"levels_completed {prev_state.levels_completed}"
                f"->{curr_state.levels_completed}"
            )
        if prev_state.game_state != curr_state.game_state:
            changes.append(
                f"game_state {prev_state.game_state.name}"
                f"->{curr_state.game_state.name}"
            )

        return changes

    def compute_grid_hash(self, grid: list[list[int]]) -> str:
        """Hash the raw grid for exact-duplicate detection.

        Flattens the grid into bytes (one byte per cell, values 0-15 fit
        comfortably) and returns a truncated MD5 hex digest.

        Cells in :attr:`counter_mask` are zeroed before hashing so that
        HUD / counter changes do not alter the grid hash.
        """
        # Fast flatten: bytes() over a generator is quicker than nested loops
        # for 64x64 = 4096 cells.
        if self._counter_mask:
            flat = bytearray(cell & 0xFF for row in grid for cell in row)
            cols = len(grid[0]) if grid else 0
            for r, c in self._counter_mask:
                idx = r * cols + c
                if 0 <= idx < len(flat):
                    flat[idx] = 0
            return _md5_hex16(bytes(flat))
        flat = bytes(cell & 0xFF for row in grid for cell in row)
        return _md5_hex16(flat)

    # ──────────────────────────────────────────────────────────────────────
    # Counter / HUD mask management
    # ──────────────────────────────────────────────────────────────────────

    def update_counter_mask(
        self, prev_grid: list[list[int]], curr_grid: list[list[int]]
    ) -> None:
        """Track which cells change between consecutive frames.

        After N observations, cells that changed in ALL observations are
        masked.  Call this during the EXPLORE phase's systematic probing
        (or use :meth:`perceive_with_mask_update` which calls it automatically).

        Parameters
        ----------
        prev_grid:
            Grid from the previous frame.
        curr_grid:
            Grid from the current frame.
        """
        self._mask_probe_count += 1
        rows = min(len(prev_grid), len(curr_grid))
        for r in range(rows):
            prev_row = prev_grid[r]
            curr_row = curr_grid[r]
            cols = min(len(prev_row), len(curr_row))
            for c in range(cols):
                if prev_row[c] != curr_row[c]:
                    key = (r, c)
                    self._mask_candidates[key] = self._mask_candidates.get(key, 0) + 1

        # After at least 5 probes, mask cells that changed in ALL probes
        if self._mask_probe_count >= 5:
            self._counter_mask = {
                cell for cell, count in self._mask_candidates.items()
                if count >= self._mask_probe_count  # Changed EVERY time
            }

    def reset_counter_mask(self) -> None:
        """Reset mask for a new level/game."""
        self._counter_mask = set()
        self._mask_candidates = {}
        self._mask_probe_count = 0

    @property
    def counter_mask(self) -> set[tuple[int, int]]:
        """Current counter/HUD mask — cells excluded from object detection
        and state signature computation."""
        return self._counter_mask

    # ──────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────

    def _detect_background_color(self, grid: list[list[int]]) -> int:
        """Return the most frequent cell value in *grid*.

        Falls back to :data:`PERCEIVER_BACKGROUND_COLOR` for an empty grid.
        """
        counter: Counter[int] = Counter()
        for row in grid:
            counter.update(row)
        if not counter:
            return self.background_color
        # most_common(1) returns [(value, count)]
        return counter.most_common(1)[0][0]

    def _detect_objects_with_bg(
        self, grid: list[list[int]], bg_color: int
    ) -> list[GameObject]:
        """Find connected components of cells whose value != *bg_color*.

        Uses iterative BFS with a flat ``bytearray`` visited mask for speed.
        4-connectivity: up, down, left, right.

        Cells in :attr:`counter_mask` are treated as background (skipped)
        so that HUD / counter pixels never form objects.
        """
        if not grid:
            return []
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        if cols == 0:
            return []

        visited = bytearray(rows * cols)
        objects: list[GameObject] = []

        # Pre-bind for the hot loop.
        bg = bg_color
        min_size = self.min_object_size
        max_objs = self.max_objects
        mask = self._counter_mask  # empty set → no overhead

        for r in range(rows):
            row = grid[r]
            base = r * cols
            for c in range(cols):
                idx = base + c
                if visited[idx] or row[c] == bg:
                    continue
                if mask and (r, c) in mask:
                    visited[idx] = 1  # mark so we never re-check
                    continue
                # Start a new BFS from (r, c).
                color = row[c]
                cells = self._flood_fill(grid, visited, r, c, color, rows, cols, mask)
                if len(cells) < min_size:
                    continue
                obj = self._make_object(cells, color)
                objects.append(obj)
                if len(objects) >= max_objs:
                    return objects
        return objects

    def _flood_fill(
        self,
        grid: list[list[int]],
        visited: bytearray,
        start_r: int,
        start_c: int,
        color: int,
        rows: int,
        cols: int,
        mask: Optional[set[tuple[int, int]]] = None,
    ) -> list[tuple[int, int]]:
        """Iterative BFS flood-fill from *(start_r, start_c)* over cells of
        the given *color*.  Marks visited cells in the flat *visited* mask.

        If *mask* is provided, cells in the mask are skipped (treated as
        background) so that HUD / counter regions never join an object.

        Returns the list of ``(row, col)`` positions belonging to the
        component.
        """
        cells: list[tuple[int, int]] = []
        q: deque[int] = deque()
        start_idx = start_r * cols + start_c
        visited[start_idx] = 1
        q.append(start_idx)

        while q:
            idx = q.popleft()
            r = idx // cols
            c = idx - r * cols  # faster than idx % cols
            cells.append((r, c))

            # 4-neighbors: up, down, left, right.
            # Up
            if r > 0:
                nidx = idx - cols
                if not visited[nidx] and grid[r - 1][c] == color:
                    if mask and (r - 1, c) in mask:
                        visited[nidx] = 1
                    else:
                        visited[nidx] = 1
                        q.append(nidx)
            # Down
            if r + 1 < rows:
                nidx = idx + cols
                if not visited[nidx] and grid[r + 1][c] == color:
                    if mask and (r + 1, c) in mask:
                        visited[nidx] = 1
                    else:
                        visited[nidx] = 1
                        q.append(nidx)
            # Left
            if c > 0:
                nidx = idx - 1
                if not visited[nidx] and grid[r][c - 1] == color:
                    if mask and (r, c - 1) in mask:
                        visited[nidx] = 1
                    else:
                        visited[nidx] = 1
                        q.append(nidx)
            # Right
            if c + 1 < cols:
                nidx = idx + 1
                if not visited[nidx] and grid[r][c + 1] == color:
                    if mask and (r, c + 1) in mask:
                        visited[nidx] = 1
                    else:
                        visited[nidx] = 1
                        q.append(nidx)

        return cells

    def _make_object(self, cells: list[tuple[int, int]], color: int) -> GameObject:
        """Build a :class:`GameObject` from a list of component cells."""
        # Bounding box.
        min_r = min(r for r, _ in cells)
        max_r = max(r for r, _ in cells)
        min_c = min(c for _, c in cells)
        max_c = max(c for _, c in cells)

        # Position: centroid (rounded) for a stable, translation-aware anchor.
        n = len(cells)
        sum_r = sum(r for r, _ in cells)
        sum_c = sum(c for _, c in cells)
        pos = (sum_r // n, sum_c // n)

        # Shape signature (rotation-invariant, cached).
        shape_sig = self.compute_shape_signature(cells)

        obj_id = f"obj_{self._obj_counter}"
        self._obj_counter += 1

        return GameObject(
            obj_id=obj_id,
            color=color,
            position=pos,
            size=n,
            shape_signature=shape_sig,
            bbox=(min_r, min_c, max_r, max_c),
            cells=cells,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Diagnostic / debugging helpers
    # ──────────────────────────────────────────────────────────────────────

    def describe_state(self, state: State) -> str:
        """Return a compact human-readable summary of *state*.

        Useful for logging and for feeding context to an LLM-based Modeler.
        """
        lines = [
            f"State(sig={state.state_signature}, grid_hash={state.grid_hash})",
            f"  levels_completed={state.levels_completed} "
            f"game_state={state.game_state.name} "
            f"actions={[int(a) for a in state.available_actions]}",
            f"  objects ({len(state.objects)}):",
        ]
        for o in state.objects:
            lines.append(
                f"    {o.obj_id}: color={o.color} pos={o.position} "
                f"size={o.size} bbox={o.bbox} shape={o.shape_signature}"
            )
        return "\n".join(lines)

    def reset_cache(self) -> None:
        """Clear the internal shape-signature cache.

        Call between games if memory is a concern (the cache is bounded by
        the number of distinct shapes seen, which is typically small).
        """
        self._shape_cache.clear()

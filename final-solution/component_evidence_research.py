"""Experimental mask correspondences. Not included in the production archive.

A matching mask is an observed pattern, not proof that an object moved or that
an action caused its motion. Repeated masks are deliberately left ambiguous.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from inference.evidence_memory import normalize_grid


@dataclass(frozen=True)
class Mask:
    color: int
    origin: tuple[int, int]
    shape: tuple[tuple[int, int], ...]
    bbox: tuple[int, int, int, int]

    @property
    def points(self):
        row, col = self.origin
        return frozenset((row + r, col + c) for r, c in self.shape)


@dataclass(frozen=True)
class MaskShift:
    before: Mask
    after: Mask

    @property
    def delta(self):
        return tuple(b-a for a,b in zip(self.before.origin, self.after.origin))


def components(grid, *, max_area=64):
    """Exact four-connected same-color masks. No background/HUD assumption."""
    grid = normalize_grid(grid)
    if not isinstance(max_area, int) or isinstance(max_area, bool) or max_area < 1:
        raise ValueError('max_area must be a positive integer')
    height, width = len(grid), len(grid[0])
    visited = bytearray(height * width)
    groups = defaultdict(list)
    for row in range(height):
        for col in range(width):
            offset = row * width + col
            if visited[offset]:
                continue
            color = grid[row][col]
            visited[offset] = 1
            stack = [(row, col)]
            points = []
            while stack:
                r,c = stack.pop()
                points.append((r,c))
                for rr,cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                    if 0 <= rr < height and 0 <= cc < width:
                        j = rr * width + cc
                        if not visited[j] and grid[rr][cc] == color:
                            visited[j] = 1
                            stack.append((rr,cc))
            if len(points) > max_area:
                continue
            r0 = min(r for r,c in points)
            c0 = min(c for r,c in points)
            bbox = r0,c0,max(r for r,c in points),max(c for r,c in points)
            shape = tuple(sorted((r-r0,c-c0) for r,c in points))
            mask = Mask(color, (r0,c0), shape, bbox)
            groups[(color, shape)].append(mask)
    return dict(groups)


def unique_mask_shifts(before, after, *, max_area=64):
    """Return only one-to-one exact patterns; never solve ambiguous identity."""
    before, after = normalize_grid(before), normalize_grid(after)
    if len(before) != len(after) or len(before[0]) != len(after[0]):
        return []
    old, new = components(before, max_area=max_area), components(after, max_area=max_area)
    result = []
    for key in sorted(old.keys() & new.keys()):
        if len(old[key]) != 1 or len(new[key]) != 1:
            continue
        a,b = old[key][0],new[key][0]
        if a.origin != b.origin:
            result.append(MaskShift(a,b))
    return sorted(result, key=lambda m: (-len(m.before.shape),
        -sum(abs(d) for d in m.delta), m.before.color, m.before.origin))


def novel_mask_shifts(before, after, whole_color_feature):
    """Omit correspondences already expressed by a whole-color translation."""
    translated = {row[0] for row in whole_color_feature[2] if row[3] is not None} \
        if whole_color_feature[0] == 'changed' else set()
    return [s for s in unique_mask_shifts(before, after) if s.before.color not in translated]

"""Independent differential and graph-oracle checks for exact segmentation."""
import hashlib
import importlib.util
import itertools
from pathlib import Path
import random

import pytest

from inference.utils.grid_utils import ARC_COLOR_CHARS
from inference.utils.segmentation import _enclosure_parents, segment_layer


REFERENCE = Path(__file__).parent / 'fixtures' / 'segmentation_reference.py'
assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == (
    '0d19669e5a36351e41a6b94b7c68f5b258829de78441a03a8749687c262b452c')
spec = importlib.util.spec_from_file_location('scored_segmentation_reference', REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def reachable(adjacency, start, removed=-1):
    seen = {start}
    stack = [start]
    while stack:
        for vertex in adjacency[stack.pop()]:
            if vertex != removed and vertex not in seen:
                seen.add(vertex)
                stack.append(vertex)
    return seen


def oracle_parents(adjacency, outside):
    """Independent delete-one-vertex BFS; no DFS low-link calculations."""
    enclosing = [set() for _ in adjacency]
    for removed in range(len(adjacency)):
        if removed == outside:
            continue
        reached = reachable(adjacency, outside, removed)
        for vertex in range(len(adjacency)):
            if vertex != removed and vertex not in reached:
                enclosing[vertex].add(removed)
    return [max(s, key=lambda v: (len(enclosing[v]), -v)) if s else -1
            for s in enclosing]


def test_all_connected_labelled_graphs_through_six_vertices():
    # Includes non-planar graphs; the proof is not restricted to a few game layouts.
    checked = 0
    for size in range(1, 7):
        edges = list(itertools.combinations(range(size), 2))
        for mask in range(1 << len(edges)):
            graph = [[] for _ in range(size)]
            for bit, (a, b) in enumerate(edges):
                if mask & (1 << bit):
                    graph[a].append(b)
                    graph[b].append(a)
            if len(reachable(graph, size - 1)) != size:
                continue
            assert _enclosure_parents(graph, size - 1) == oracle_parents(graph, size - 1)
            checked += 1
    assert checked == 27476


@pytest.mark.parametrize('height,width', [(0, 0), (1, 1), (1, 9), (9, 1), (2, 4), (3, 3), (3, 4)])
def test_exhaustive_binary_small_grids(height, width):
    for values in itertools.product(range(2), repeat=height * width):
        grid = [list(values[r * width:(r + 1) * width]) for r in range(height)]
        assert segment_layer(grid, ARC_COLOR_CHARS) == reference.segment_layer(grid, ARC_COLOR_CHARS)


def test_nested_rings_and_single_cell_openings():
    for size in (3, 9, 31, 64):
        grid = [[min(r, c, size - 1 - r, size - 1 - c) % 16
                 for c in range(size)] for r in range(size)]
        assert segment_layer(grid, ARC_COLOR_CHARS) == reference.segment_layer(grid, ARC_COLOR_CHARS)
        for r in range(size // 2):
            grid[r][size // 2] = 0
        assert segment_layer(grid, ARC_COLOR_CHARS) == reference.segment_layer(grid, ARC_COLOR_CHARS)


def test_seeded_multicolor_shapes_and_color_relabelling():
    rng = random.Random(20261102)
    for _ in range(160):
        height, width = rng.randrange(1, 20), rng.randrange(1, 20)
        colors = rng.randrange(2, 17)
        grid = [[rng.randrange(colors) for _ in range(width)] for _ in range(height)]
        permutation = list(range(16))
        rng.shuffle(permutation)
        variants = [grid, [list(row) for row in zip(*grid)],
                    [[permutation[v] for v in row[::-1]] for row in grid]]
        for variant in variants:
            original = [row[:] for row in variant]
            assert segment_layer(variant, ARC_COLOR_CHARS) == reference.segment_layer(variant, ARC_COLOR_CHARS)
            assert variant == original


def test_long_chain_does_not_need_python_recursion():
    # More vertices than any 64x64 image: recursion would exceed normal limits.
    size = 5001
    graph = [[] for _ in range(size)]
    for vertex in range(size - 1):
        graph[vertex].append(vertex + 1)
        graph[vertex + 1].append(vertex)
    expected = [v + 1 for v in range(size)]
    expected[-2:] = [-1, -1]
    assert _enclosure_parents(graph, size - 1) == expected


def test_empty_rows_preserve_scored_behavior():
    for grid in ([], [[]], [[], []]):
        assert segment_layer(grid, ARC_COLOR_CHARS) == reference.segment_layer(grid, ARC_COLOR_CHARS)

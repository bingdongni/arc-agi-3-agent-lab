"""Tests for src.perceiver — object detection, shape signatures, change detection."""
from __future__ import annotations

import time
import pytest

from src.perceiver import Perceiver
from src.types import Action, GameState


# ── helpers ──────────────────────────────────────────────────────────────

def _blank(size=64):
    return [[0] * size for _ in range(size)]


def _perceive(perceiver, grid, gs=1, lc=0, actions=None):
    return perceiver.perceive(grid, gs, lc, actions or list(range(8)))


# ── object detection ─────────────────────────────────────────────────────

class TestDetectObjects:
    def test_detect_objects_basic(self, perceiver, sample_grid):
        """Three distinct coloured blobs → three GameObjects."""
        objs = perceiver.detect_objects(sample_grid)
        assert len(objs) == 3, f"Expected 3 objects, got {len(objs)}"
        colors = sorted(o.color for o in objs)
        assert colors == [1, 2, 3], f"Unexpected colors: {colors}"
        sizes = sorted(o.size for o in objs)
        assert sizes == [1, 4, 4], f"Unexpected sizes: {sizes}"

    def test_detect_objects_background(self, perceiver):
        """Most-common colour is treated as background and excluded."""
        g = _blank()
        # background = 0 (4096 - 2 cells); two non-bg cells
        g[10][10] = 5
        g[30][30] = 7
        objs = perceiver.detect_objects(g)
        assert len(objs) == 2
        assert all(o.color != 0 for o in objs), "Background colour leaked into objects"

    def test_empty_grid(self, perceiver):
        """All-background grid → zero objects."""
        g = _blank()
        objs = perceiver.detect_objects(g)
        assert objs == [], f"Expected no objects on blank grid, got {len(objs)}"

    def test_single_large_object(self, perceiver):
        """A 4×4 block of one colour is detected as a single object."""
        g = _blank()
        for r in range(5, 9):
            for c in range(5, 9):
                g[r][c] = 4
        objs = perceiver.detect_objects(g)
        assert len(objs) == 1
        assert objs[0].size == 16
        assert objs[0].color == 4


# ── shape signatures ─────────────────────────────────────────────────────

class TestShapeSignature:
    def test_rotation_invariant(self, perceiver):
        """An L-shape and its 90° rotation share the same signature."""
        # Original L:  (0,0) (1,0) (2,0) (2,1)
        cells_a = [(0, 0), (1, 0), (2, 0), (2, 1)]
        # Rotated 90° CW: (0,0) (0,1) (0,2) (1,0)
        cells_b = [(0, 0), (0, 1), (0, 2), (1, 0)]
        sig_a = perceiver.compute_shape_signature(cells_a)
        sig_b = perceiver.compute_shape_signature(cells_b)
        assert sig_a == sig_b, f"L-shape signatures differ: {sig_a} vs {sig_b}"

    def test_translation_invariant(self, perceiver):
        """Same shape at different positions → identical signature."""
        shape = [(0, 0), (0, 1), (1, 0)]
        sig_a = perceiver.compute_shape_signature([(r + 5, c + 5) for r, c in shape])
        sig_b = perceiver.compute_shape_signature([(r + 30, c + 40) for r, c in shape])
        assert sig_a == sig_b, "Translation changed the shape signature"

    def test_different_shapes_differ(self, perceiver):
        """Distinct shapes must produce distinct signatures."""
        sig_line = perceiver.compute_shape_signature([(0, 0), (0, 1), (0, 2)])
        sig_square = perceiver.compute_shape_signature([(0, 0), (0, 1), (1, 0), (1, 1)])
        assert sig_line != sig_square, "Different shapes got the same signature"


# ── state signatures ─────────────────────────────────────────────────────

class TestStateSignature:
    def test_consistency(self, perceiver, sample_grid):
        """Same grid → same state_signature across two calls."""
        s1 = _perceive(perceiver, sample_grid)
        s2 = _perceive(perceiver, sample_grid)
        assert s1.state_signature == s2.state_signature

    def test_sensitivity(self, perceiver, sample_grid):
        """Altering one cell changes the signature."""
        s1 = _perceive(perceiver, sample_grid)
        modified = [row[:] for row in sample_grid]
        modified[5][5] = 9          # change object A colour
        s2 = _perceive(perceiver, modified)
        assert s1.state_signature != s2.state_signature, "Signature insensitive to grid change"

    def test_grid_hash_deterministic(self, perceiver, sample_grid):
        h1 = perceiver.compute_grid_hash(sample_grid)
        h2 = perceiver.compute_grid_hash(sample_grid)
        assert h1 == h2


# ── change detection ─────────────────────────────────────────────────────

class TestChangeDetection:
    def _make_state(self, perceiver, grid, lc=0, gs=1):
        return _perceive(perceiver, grid, gs=gs, lc=lc)

    def test_moved(self, perceiver):
        """Object that shifts position is reported as 'moved'."""
        g1 = _blank(); g1[10][10] = 1
        g2 = _blank(); g2[10][12] = 1       # same colour, shifted right
        s1 = self._make_state(perceiver, g1)
        s2 = self._make_state(perceiver, g2)
        changes = perceiver.detect_changes(s1, s2)
        assert any("moved" in c for c in changes), f"No 'moved' in {changes}"

    def test_appeared(self, perceiver):
        """New object in curr_state is reported as 'appeared'."""
        g1 = _blank(); g1[10][10] = 1
        g2 = _blank(); g2[10][10] = 1; g2[20][20] = 2   # extra object
        s1 = self._make_state(perceiver, g1)
        s2 = self._make_state(perceiver, g2)
        changes = perceiver.detect_changes(s1, s2)
        assert any("appeared" in c for c in changes), f"No 'appeared' in {changes}"

    def test_disappeared(self, perceiver):
        """Object removed in curr_state is reported as 'disappeared'."""
        g1 = _blank(); g1[10][10] = 1; g1[20][20] = 2
        g2 = _blank(); g2[10][10] = 1                   # obj at (20,20) gone
        s1 = self._make_state(perceiver, g1)
        s2 = self._make_state(perceiver, g2)
        changes = perceiver.detect_changes(s1, s2)
        assert any("disappeared" in c for c in changes), f"No 'disappeared' in {changes}"

    def test_level_change_detected(self, perceiver):
        """levels_completed delta appears in change list."""
        g = _blank(); g[5][5] = 1
        s1 = self._make_state(perceiver, g, lc=0)
        s2 = self._make_state(perceiver, g, lc=1)
        changes = perceiver.detect_changes(s1, s2)
        assert any("levels_completed" in c for c in changes)


# ── performance ──────────────────────────────────────────────────────────

class TestPerformance:
    def test_200_frames_under_1_second(self, perceiver):
        """Perceiving 200 frames must complete in < 1 s total."""
        g = _blank()
        for i in range(20):
            g[i * 3][i * 3] = (i % 15) + 1
        t0 = time.perf_counter()
        for _ in range(200):
            _perceive(perceiver, g)
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"200 frames took {elapsed:.2f}s (limit 1.0s)"

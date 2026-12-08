"""Tests for CrossGameInsightTracker (user's cgit.py, reviewed + hardened).

NOTE: cgit.py only exists in bundle, not in gold-baseline-dataset/stage.
We load it via importlib without polluting sys.path, to avoid breaking
later tests that need stage's inference.agent.world_model etc.
"""
import importlib.util
import sys
from pathlib import Path

_BUNDLE_SRC = Path("/mnt/e/Kaggle/duck-gold/bundle/src/ARC3-Inference")
_CGIT_PATH = _BUNDLE_SRC / "inference" / "framework" / "cgit.py"

# Load cgit module directly from file path (no sys.path pollution).
_spec = importlib.util.spec_from_file_location("inference.framework.cgit", _CGIT_PATH)
_module = importlib.util.module_from_spec(_spec)
sys.modules["inference.framework.cgit"] = _module
_spec.loader.exec_module(_module)

CrossGameInsightTracker = _module.CrossGameInsightTracker
EffectCategory = _module.EffectCategory
_is_hud_only_change = _module._is_hud_only_change
_count_changed_cells = _module._count_changed_cells
_action_signature = _module._action_signature


def _grid(v=0, rows=64, cols=64):
    return tuple(tuple(v for _ in range(cols)) for _ in range(rows))


def _with_cell(grid, r, c, v):
    rows = [list(row) for row in grid]
    rows[r][c] = v
    return tuple(tuple(row) for row in rows)


def test_hud_only_change():
    g0 = _grid(0)
    g1 = _with_cell(g0, 0, 5, 3)  # edge cell change
    assert _is_hud_only_change(g0, g1) is True
    g2 = _with_cell(g0, 10, 10, 3)  # interior change
    assert _is_hud_only_change(g0, g2) is False
    assert _is_hud_only_change(g0, g0) is False  # no change
    print("PASS test_hud_only_change")


def test_count_changed_cells():
    g0 = _grid(0)
    g1 = _with_cell(_with_cell(g0, 1, 1, 2), 5, 5, 3)
    assert _count_changed_cells(g0, g1) == 2
    print("PASS test_count_changed_cells")


def test_action_signature():
    assert _action_signature("ACTION1", None) == "ACTION1"
    assert _action_signature("ACTION6", {"row": 0, "col": 30}) == "MOUSE_edge"
    assert _action_signature("ACTION6", {"row": 30, "col": 30}) == "MOUSE_interior"
    assert _action_signature("ACTION6", {"x": 0, "y": 30}) == "MOUSE_edge"
    print("PASS test_action_signature")


def test_classify_effect():
    t = CrossGameInsightTracker()
    g0 = _grid(0)
    g1 = _with_cell(g0, 30, 30, 1)
    assert t._classify_effect(g0, g1, False, False, False) == EffectCategory.MOVE_PLAYER
    assert t._classify_effect(g0, g0, False, False, False) == EffectCategory.NO_OP
    assert t._classify_effect(g0, g1, True, False, False) == EffectCategory.TRIGGER_GAME_OVER
    assert t._classify_effect(g0, g1, False, True, False) == EffectCategory.TRIGGER_LEVEL_UP
    assert t._classify_effect(g0, g1, False, False, True) == EffectCategory.TRIGGER_WIN
    print("PASS test_classify_effect")


def test_full_flow_priors():
    t = CrossGameInsightTracker()
    g0 = _grid(0)
    # game A: ACTION1 moves player, ACTION6 edge = HUD, ACTION3 game over
    t.record_game_transition("gA", "ACTION1", None, g0, _with_cell(g0, 30, 30, 1), False, False, False)
    t.record_game_transition("gA", "ACTION6", {"row": 0, "col": 10}, g0, _with_cell(g0, 0, 10, 2), False, False, False)
    t.record_game_transition("gA", "ACTION3", None, g0, g0, True, False, False)
    t.finalize_game("gA", False, 0)
    # round 1: priors exist
    priors = t.get_priors_for_new_game(1)
    assert priors is not None
    assert "Prior evidence from other games" in priors
    assert "GAME_OVER" in priors  # dangerous action fact
    # round 11: no priors (injection window over)
    assert t.get_priors_for_new_game(11) is None
    # no game id, no coordinates in priors
    assert "gA" not in priors
    stats = t.get_stats_summary()
    assert stats["games_observed"] == 1
    print("PASS test_full_flow_priors")


def test_empty_tracker_no_priors():
    t = CrossGameInsightTracker()
    assert t.get_priors_for_new_game(1) is None
    print("PASS test_empty_tracker_no_priors")


def test_no_coordinates_no_solutions_in_facts():
    t = CrossGameInsightTracker()
    g0 = _grid(0)
    t.record_game_transition("gX", "ACTION6", {"row": 63, "col": 63}, g0, _with_cell(g0, 0, 0, 2), False, False, False)
    t.finalize_game("gX", False, 0)
    priors = t.get_priors_for_new_game(1)
    assert priors is not None
    # facts must not contain raw coordinates
    import re
    assert not re.search(r"\b\d{1,2},\s?\d{1,2}\b", priors), priors
    print("PASS test_no_coordinates_no_solutions_in_facts")


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)

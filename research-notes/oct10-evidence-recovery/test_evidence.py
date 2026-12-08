import copy
import unittest
from types import SimpleNamespace

from evidence_memory import EvidenceIndex, pixel_delta, visual_key


def frame(grid, step=0, level=1):
    return SimpleNamespace(grid=copy.deepcopy(grid), step=step, level=level)


def entry(grid, action="", step=0, level=1, **result):
    return SimpleNamespace(frame=frame(grid, step, level), action=action, result=result)


class EvidenceTests(unittest.TestCase):
    def test_full_border_and_small_change(self):
        a = [[0] * 8 for _ in range(8)]
        b = copy.deepcopy(a)
        b[0][0] = 8
        index = EvidenceIndex()
        index.observe([entry(a), entry(b, "UP", 1)])
        rec = index.find(bbox=(0, 0, 0, 0))["records"][0]
        self.assertEqual(rec["delta"]["changed_cells"], 1)
        self.assertEqual(rec["delta"]["sample_cells"], [[0, 0, "W", "R"]])
        self.assertEqual(index.find(outcome="unchanged")["total_matches"], 0)

    def test_attempt_and_level_boundary(self):
        h = [entry([[0]]), entry([[1]], "UP", 1, game_over=True),
             entry([[0]], "RESET", 2), entry([[2]], "DOWN", 3, 2, level_completed=True),
             entry([[3]], "RIGHT", 4, 2)]
        index = EvidenceIndex()
        index.observe(h)
        first, reset, complete, last = index.records
        self.assertEqual((first["level"], first["attempt"]), (1, 0))
        self.assertEqual((reset["level"], reset["attempt"]), (1, 1))
        self.assertEqual((complete["level"], complete["attempt"]), (1, 1))
        self.assertEqual((last["level"], last["attempt"]), (2, 0))
        self.assertEqual(index.find(outcome="game_over")["total_matches"], 1)
        index.observe(h)
        self.assertEqual(len(index.records), 4)

    def test_equal_pixels_preserve_different_outcomes(self):
        h = [entry([[0]]), entry([[0]], "UP", 1), entry([[0]], "RESET", 2),
             entry([[0]], "UP", 3, game_over=True)]
        index = EvidenceIndex()
        index.observe(h)
        matches = index.find(action="UP", same_visual=visual_key(h[0].frame))["records"]
        self.assertEqual(len(matches), 2)
        self.assertNotEqual(matches[0]["outcomes"], matches[1]["outcomes"])

    def test_bbox_uses_pixels_not_bounding_rectangle(self):
        a = [[0] * 8 for _ in range(8)]
        b = copy.deepcopy(a)
        b[0][0], b[7][7] = 1, 1
        index = EvidenceIndex()
        index.observe([entry(a), entry(b, "UP", 1)])
        self.assertEqual(index.find(bbox=(3, 3, 4, 4))["total_matches"], 0)
        self.assertEqual(index.find(color="w")["total_matches"], 1)

    def test_shape_removal_region(self):
        index = EvidenceIndex()
        index.observe([entry([[0, 1], [2, 3]]), entry([[0]], "UP", 1)])
        self.assertEqual(index.find(bbox=(1, 1, 1, 1))["total_matches"], 1)
        self.assertTrue(index.records[0]["delta"]["shape_changed"])

    def test_restart_and_truncation_replace_old_records(self):
        index = EvidenceIndex()
        h = [entry([[0]]), entry([[1]], "UP", 1)]
        index.observe(h)
        index.observe([entry([[0]]), entry([[2]], "UP", 1)])
        self.assertEqual(len(index.records), 1)
        self.assertEqual(index.records[0]["delta"]["color_changes"], {"W>g": 1})
        index.observe(h[:1])
        self.assertEqual(index.records, [])

    def test_pagination_and_query_are_non_mutating(self):
        h = [entry([[0]])] + [entry([[i % 16]], "UP", i) for i in range(1, 10)]
        index = EvidenceIndex()
        index.observe(h)
        q = index.find(limit=2, offset=3)
        self.assertEqual([r["history_index"] for r in q["records"]], [6, 5])
        q["records"][0]["delta"]["changed_cells"] = 999
        self.assertEqual(index.records[5]["delta"]["changed_cells"], 1)
        self.assertEqual(index.prompt_records(h[-1].frame, limit=0), [])
        self.assertLessEqual(len(index.prompt_records(h[-1].frame, limit=1)), 1)
        with self.assertRaises(ValueError):
            index.find(bbox=(2, 0, 1, 1))

    def test_numerical_and_sandbox_frames_match(self):
        f = frame([[1, 2], [3, 4]])
        sandbox = SimpleNamespace(_grid=f.grid, level=f.level, step=f.step)
        self.assertEqual(visual_key(f), visual_key(sandbox))
        self.assertEqual(pixel_delta(f, f)["changed_cells"], 0)


if __name__ == "__main__":
    unittest.main()

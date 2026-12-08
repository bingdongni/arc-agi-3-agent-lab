"""Tests for rejecting missing, stale and malformed release evidence."""
import tempfile
import unittest
from pathlib import Path

import gate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="gate-test-", dir=gate.ROOT)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "fixture.txt"
        self.path.write_text("frozen CPU evidence", encoding="ascii")
        ref = gate.artifact(self.path)
        self.record = {"schema_version": 1, "candidate_id": "test-only",
                       "frozen_inputs": [dict(ref)],
                       "checks": [{"id": key, "status": "PASS", "evidence": [dict(ref)]}
                                  for key in gate.CRITERIA]}

    def test_frozen_record_passes_but_is_not_medal_certificate(self):
        result = gate.evaluate(self.record, "pre_submit")
        self.assertTrue(result["ready"])
        self.assertIn("no remote action", result["scope"])

    def test_changed_missing_or_unverified_evidence_blocks_release(self):
        self.record["checks"][-1]["status"] = "UNVERIFIED"
        self.assertFalse(gate.evaluate(self.record, "pre_submit")["ready"])
        self.record["checks"][-1]["status"] = "PASS"
        self.path.write_text("changed evidence", encoding="ascii")
        self.assertFalse(gate.evaluate(self.record, "pre_submit")["ready"])
        self.record["frozen_inputs"][0]["path"] = str(self.path.with_name("missing.txt"))
        self.assertFalse(gate.evaluate(self.record, "research_cpu")["ready"])

    def test_omitted_duplicate_or_invalid_check_does_not_pass(self):
        self.record["checks"].pop()
        self.assertFalse(gate.evaluate(self.record, "pre_submit")["ready"])
        self.record["checks"].append(dict(self.record["checks"][0]))
        self.assertFalse(gate.evaluate(self.record, "research_cpu")["ready"])
        self.record["checks"][0]["status"] = True
        self.assertFalse(gate.evaluate(self.record, "research_cpu")["ready"])
        self.record["checks"][0]["status"] = []
        self.assertFalse(gate.evaluate(self.record, "research_cpu")["ready"])
        self.record["checks"][0]["id"] = {}
        self.assertFalse(gate.evaluate(self.record, "research_cpu")["ready"])

    def test_outside_workspace_or_missing_pass_evidence_is_rejected(self):
        self.record["frozen_inputs"][0]["path"] = "C:/not-a-task-artifact.txt"
        self.assertFalse(gate.evaluate(self.record, "research_cpu")["ready"])
        self.record["frozen_inputs"] = [gate.artifact(self.path)]
        self.record["checks"][0]["evidence"] = []
        self.assertFalse(gate.evaluate(self.record, "research_cpu")["ready"])


if __name__ == "__main__":
    unittest.main()

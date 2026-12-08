"""Targeted regression tests; no network, model, simulator or GPU calls."""
import ast
import unittest
import nbformat
from datetime import datetime, timedelta

from IPython.core.inputtransformer2 import TransformerManager

import audit


class AuditTests(unittest.TestCase):
    def test_ipython_patch_and_shell_cells_are_not_python_syntax_errors(self):
        for source in ("%%writefile /kaggle/test.patch\n--- a/file.py\n+++ b/file.py\n", "!nvidia-smi\n"):
            transformed = TransformerManager().transform_cell(source)
            compile(transformed, "notebook", "exec")

    def test_fable_double_braces_compile_but_fail_at_runtime(self):
        expression = ast.parse('{{"__name__": "fable_layer_patch"}}', mode="eval")
        with self.assertRaisesRegex(TypeError, "unhashable"):
            eval(compile(expression, "isolated_fable_trap", "eval"), {"__builtins__": {}})
        expression = ast.parse('{"__name__": "fable_layer_patch"}', mode="eval")
        self.assertEqual(eval(compile(expression, "isolated_repair", "eval"), {"__builtins__": {}}),
                         {"__name__": "fable_layer_patch"})

    def test_partial_completion_cap_and_efficiency_are_distinct(self):
        result = audit.score_game([10, 10, 10], [1, 1, 0], 2)
        self.assertEqual(result["score"], 50)
        self.assertEqual(result["completion_ceiling"], 50)
        result = audit.score_game([10, 10, 10], [20, 20, 999], 2)
        self.assertEqual(result["score"], 12.5)
        self.assertEqual(result["completion_ceiling"], 50)

    def test_resampling_scope_does_not_claim_hidden_confidence(self):
        result = audit.resampling_sensitivity([0, 100])
        self.assertEqual(result["mean"], 50)
        self.assertIn("not an interval for hidden", result["scope"])

    def test_deadline_repair_has_constant_global_end_in_both_modes(self):
        start = 1700000000.0
        nb = audit.read_json(audit.FABLE)
        source = next("".join(c["source"]) for c in nb["cells"]
                      if "Count setup and model loading" in "".join(c.get("source", [])))
        tree = ast.parse(source)
        begin = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "budget")
        node = ast.Module(body=tree.body[begin:begin + 3], type_ignores=[])
        for mode in (True, False):
            ns = {"target": type("Target", (), {"max_runtime_s": 32400})(),
                  "NOTEBOOK_START_EPOCH": start, "TRUE_SUBMISSION": mode,
                  "datetime": datetime, "timedelta": timedelta}
            exec(compile(node, "reviewed_deadline", "exec"), ns)
            self.assertEqual(ns["soft_end"].timestamp(), start + 31800)
            for setup in (0, 668, 1500):
                self.assertEqual(ns["soft_end"].timestamp() - (start + setup), 31800 - setup)

    def test_actual_repaired_notebooks_have_no_definite_static_traps(self):
        for path in (audit.FABLE, audit.WORKSPACE / "gold26/notebook-a-schedule/arc3-a-schedule.ipynb"):
            self.assertEqual(audit.notebook_audit(path)["static_problems"], [])
            nb = audit.read_json(path)
            sources = ["".join(c.get("source", [])) for c in nb["cells"]]
            actual = next(s for s in sources if "soft_end = datetime.fromtimestamp(NOTEBOOK_START_EPOCH)" in s)
            self.assertNotIn("if not TRUE_SUBMISSION:\n    budget", actual)
            self.assertIn("if not 0 < budget <= 32400.0:", actual)

    def test_clock_origin_precedes_setup_and_is_not_reset(self):
        for path in (audit.FABLE, audit.WORKSPACE / "gold26/notebook-a-schedule/arc3-a-schedule.ipynb"):
            cells = [c for c in audit.read_json(path)["cells"] if c["cell_type"] == "code"]
            first = "".join(cells[0]["source"])
            self.assertEqual(first, "import time\nNOTEBOOK_START_EPOCH = time.time()\n")
            raw = "\n".join("".join(c["source"]) for c in cells)
            self.assertEqual(raw.count("NOTEBOOK_START_EPOCH = time.time()"), 1)
            self.assertIn("NOTEBOOK_START_TIME = NOTEBOOK_START_EPOCH", raw)
            self.assertNotIn("NOTEBOOK_START_TIME = time.time()", raw)

    def test_notebook_cells_match_the_declared_schema(self):
        for path in (audit.FABLE, audit.WORKSPACE / "gold26/notebook-a-schedule/arc3-a-schedule.ipynb"):
            nb = audit.read_json(path)
            nbformat.validate(nb)
            if nb["nbformat_minor"] < 5:
                first = next(c for c in nb["cells"] if c["cell_type"] == "code")
                self.assertNotIn("id", first)


if __name__ == "__main__":
    unittest.main()

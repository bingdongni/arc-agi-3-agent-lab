"""Compile + import check for the forked harness (fast, no engine needed)."""
from __future__ import annotations

import importlib
import py_compile
import sys
from pathlib import Path

ROOT = Path("/mnt/e/Kaggle/arc3-gold/src/ARC3-Inference")
failures = 0
for path in sorted(ROOT.glob("inference/**/*.py")):
    try:
        py_compile.compile(str(path), doraise=True)
    except py_compile.PyCompileError as exc:
        failures += 1
        print("COMPILE FAIL", path, exc)
for module in (
    "inference.agent.governor",
    "inference.agent.python_tool_sandbox",
    "inference.agent.prompts",
    "inference.agent.tool_agent",
    "inference.framework.solver",
):
    try:
        importlib.import_module(module)
        print("import ok", module)
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print("IMPORT FAIL", module, type(exc).__name__, exc)
# the sandbox bootstrap is a string: compile it too
from inference.agent import python_tool_sandbox as pts  # noqa: E402

try:
    compile(pts._SANDBOX_BOOTSTRAP, "<bootstrap>", "exec")
    print("bootstrap compile ok")
except SyntaxError as exc:
    failures += 1
    print("BOOTSTRAP SYNTAX", exc)
sys.exit(1 if failures else 0)

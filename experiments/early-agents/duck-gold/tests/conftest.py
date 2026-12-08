"""Portable test import paths pinned to the competition SDK artifacts.

Priority: gold-baseline-dataset/stage (enhanced) > bundle (original Tufa).
The stage version contains our gold-medal enhancements (AWS Tool-Pruning,
Behavior Fingerprint, D1-D6 layers) and must take precedence.

IMPORTANT: If STAGE_SRC exists, BUNDLE_SRC is NOT added to sys.path to avoid
namespace conflicts (bundle lacks world_model.py, goal_inference.py, etc.).
An autouse fixture protects sys.path from being polluted by individual test
files that hard-code bundle paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent

# Stage (enhanced) first, then bundle (original) as fallback.
STAGE_SRC = ROOT / "gold-baseline-dataset" / "stage" / "src" / "ARC3-Inference"
BUNDLE_SRC = ROOT / "bundle" / "src" / "ARC3-Inference"

# Build the canonical sys.path prefix.
_CANONICAL_PATHS: list[str] = []
if STAGE_SRC.exists():
    _CANONICAL_PATHS.append(str(STAGE_SRC))
else:
    _CANONICAL_PATHS.append(str(BUNDLE_SRC))
_CANONICAL_PATHS.append(str(ROOT / "bundle" / "src" / "tufa-arc-agi-framework" / "src"))
_CANONICAL_PATHS.append(str(WORKSPACE / "arc-prize-2026-arc-agi-3" / "arc_agi_3_wheels" / "arc_agi-0.9.8-py3-none-any.whl"))
_CANONICAL_PATHS.append(str(WORKSPACE / "arc-prize-2026-arc-agi-3" / "arc_agi_3_wheels" / "arcengine-0.9.3-py3-none-any.whl"))

# Set initial sys.path.
for path in reversed(_CANONICAL_PATHS):
    sys.path.insert(0, path)

# Modules that MUST come from STAGE_SRC (not bundle). If any of these were
# loaded from bundle, we purge them so the next import picks up stage.
_STAGE_ONLY_MODULES = {
    "inference",
    "inference.agent",
    "inference.agent.tool_agent",
    "inference.agent.prompts",
    "inference.agent.python_tool_sandbox",
    "inference.agent.world_model",
    "inference.agent.goal_inference",
    "inference.agent.expectation_checked_execution",
    "inference.agent.graph_exploration",
    "inference.agent.constrained_search",
    "inference.agent.cross_level_persistence",
    "inference.framework",
    "inference.framework.solver",
}


def _purge_bundle_modules():
    """Purge stage-only modules if they were loaded from bundle path."""
    if not STAGE_SRC.exists():
        return
    for mod_name in list(sys.modules):
        if mod_name in _STAGE_ONLY_MODULES or mod_name.startswith("inference.agent."):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "__file__") and mod.__file__:
                mod_file = str(Path(mod.__file__))
                if str(STAGE_SRC) not in mod_file and str(BUNDLE_SRC) in mod_file:
                    del sys.modules[mod_name]
        elif mod_name.startswith("inference.framework."):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "__file__") and mod.__file__:
                mod_file = str(Path(mod.__file__))
                if str(STAGE_SRC) not in mod_file and str(BUNDLE_SRC) in mod_file:
                    del sys.modules[mod_name]


def _restore_canonical_path():
    """Ensure canonical paths are at the front of sys.path."""
    # Remove all bundle ARC3-Inference paths (keep only stage).
    bundle_arc3 = str(BUNDLE_SRC)
    sys.path[:] = [p for p in sys.path if p != bundle_arc3]
    # Re-ensure canonical paths are at the front.
    for path in reversed(_CANONICAL_PATHS):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


@pytest.fixture(autouse=True)
def _protect_sys_path():
    """Ensure sys.path is not polluted by individual test files.

    Some test files (test_cgit*.py, test_ecp_chain.py, etc.) hard-code
    bundle paths via sys.path.insert(0, ...). This fixture runs before
    each test and restores the canonical sys.path prefix.
    """
    # Setup: restore canonical path and purge bundle-loaded modules.
    _restore_canonical_path()
    _purge_bundle_modules()
    saved = list(sys.path)
    yield
    # Teardown: restore sys.path and purge bundle-loaded modules.
    sys.path[:] = saved
    _restore_canonical_path()
    _purge_bundle_modules()

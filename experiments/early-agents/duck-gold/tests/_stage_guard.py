"""Collection-time guard: ensure `inference.*` resolves to the stage copy.

Legacy test modules (test_cgit*, test_ecp_chain, ...) hard-insert the bundle
path into sys.path at collection time. If one of them is collected before a
stage-only test module, `inference.agent` binds to the bundle copy (which
lacks p_layer and other stage-only modules) and collection of the stage test
fails with ImportError. conftest's per-test fixture purges bundle modules
before each test runs, but collection imports happen earlier.

Import this module FIRST (before any `inference.*` import) in test files that
need stage-only modules. It re-pins the stage path and purges bundle-bound
`inference.*` entries from sys.modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

_STAGE_SRC = (
    Path(__file__).resolve().parents[1]
    / "gold-baseline-dataset"
    / "stage"
    / "src"
    / "ARC3-Inference"
)


def ensure_stage_imports() -> None:
    stage = str(_STAGE_SRC)
    if stage in sys.path:
        sys.path.remove(stage)
    sys.path.insert(0, stage)
    for name in [m for m in list(sys.modules) if m == "inference" or m.startswith("inference.")]:
        mod_file = str(getattr(sys.modules[name], "__file__", None) or "").replace("\\", "/")
        if "/bundle/" in mod_file:
            del sys.modules[name]


ensure_stage_imports()

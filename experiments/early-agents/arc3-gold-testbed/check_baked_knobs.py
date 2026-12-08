#!/usr/bin/env python3
"""Which tuning knobs actually reach a Kaggle run?

There are two delivery paths and a knob that uses neither silently reverts to its
default inside the kernel -- so tuning it locally looks like it worked while the
submitted run ignores it. That is a false experiment, not a style issue.

  path 1 (pickle)  -- `HarnessSolver` fields built at deploy time, e.g.
                      ``governor_config: GovernorConfig = field(
                      default_factory=GovernorConfig.from_env)``. Everything the
                      Governor reads travels this way, because the whole config
                      object is captured in the launching shell and pickled.
  path 2 (setup_env) -- `__NAME__` placeholders in framework/kaggle.py that the
                      setup cell writes into `TAAF_KAGGLE_SETUP_ENV`; the solver
                      process reads them at import time in the kernel.

Usage:
    check_baked_knobs.py
"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path("/mnt/e/Kaggle/arc3-gold/src/ARC3-Inference/inference")
KAGGLE_PY = SRC / "framework" / "kaggle.py"
SOLVER_PY = SRC / "framework" / "solver.py"

READ_RE = re.compile(
    r"""_env_(?:bool|int|float)\(\s*["']([A-Z0-9_]{3,})["']|"""
    r"""os\.environ\.get\(\s*["']([A-Z0-9_]{3,})["']|"""
    r"""os\.getenv\(\s*["']([A-Z0-9_]{3,})["']"""
)
PLACEHOLDER_RE = re.compile(r"__([A-Z0-9_]{3,})__")

# Modules whose reads happen in the *kernel* process at import time, so they must
# go through setup_env. Modules reached only through the pickled config do not.
SETUP_ENV_MODULES = ["agent/tool_agent.py", "agent/python_tool_sandbox.py",
                     "agent/noop_guard.py", "agent/observation_digest.py"]
PICKLED_MODULES = ["agent/governor.py"]
# ToolAgent constructor arguments that the solver carries as its own fields.
PICKLED_FIELDS = {"ARC3_HARD_NOOP_GUARD", "ARC3_ANIMATION_AWARENESS"}
# Supplied by Kaggle / the notebook itself, never by the launching shell.
RUNTIME_OWNED = {
    "LOCAL_ANALYZER_API_KEY", "LOCAL_ANALYZER_BASE_URL", "LOCAL_ANALYZER_MODEL_ID",
    "LOCAL_ANALYZER_SITE_URL", "LOCAL_ANALYZER_TIMEOUT", "LOCAL_ANALYZER_CONTEXT_WINDOW",
    "LOCAL_ANALYZER_SEED",
}


def reads(path: Path) -> set[str]:
    if not path.exists():
        return set()
    names: set[str] = set()
    for m in READ_RE.finditer(path.read_text(encoding="utf-8")):
        names.add(next(g for g in m.groups() if g))
    return {n for n in names if n.startswith(("ARC3_", "LOCAL_"))}


def main() -> int:
    kaggle_src = KAGGLE_PY.read_text(encoding="utf-8")
    baked = set(PLACEHOLDER_RE.findall(kaggle_src))
    solver_src = SOLVER_PY.read_text(encoding="utf-8")
    print(f"setup_env placeholders declared : {len(baked)}")
    print("pickle covers                   : GovernorConfig.from_env() "
          f"({'present' if 'GovernorConfig.from_env' in solver_src else 'MISSING'}) "
          f"+ fields {sorted(PICKLED_FIELDS)}")

    problems: list[tuple[str, str]] = []
    for rel in PICKLED_MODULES:
        names = reads(SRC / rel) - RUNTIME_OWNED
        print(f"\n=== {rel} (path 1: pickle) ===")
        print(f"  {len(names)} knob(s), all delivered via the pickled GovernorConfig")

    for rel in SETUP_ENV_MODULES:
        names = reads(SRC / rel) - RUNTIME_OWNED
        missing = sorted(n for n in names if n not in baked and n not in PICKLED_FIELDS)
        print(f"\n=== {rel} (path 2: setup_env) ===")
        print(f"  reads {len(names)}; {len(names) - len(missing)} reachable, "
              f"{len(missing)} NOT")
        for n in missing:
            print(f"    !! {n}")
            problems.append((rel, n))

    print(f"\nTOTAL knobs that would silently no-op in a Kaggle run: {len(problems)}")
    if problems:
        print("Bake these into framework/kaggle.py (placeholder + setup_env key) or")
        print("carry them as solver fields, otherwise tuning them is unobservable.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

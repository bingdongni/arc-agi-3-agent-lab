"""Small synthetic counterexamples for assumptions in prior reference code."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_module(label: str, path: Path):
    specification = importlib.util.spec_from_file_location(label, path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot load reference module: {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[label] = module
    specification.loader.exec_module(module)
    return module


def diagnose() -> dict:
    state_path = ROOT.parent / "arc3-science" / "arc3" / "state.py"
    state = load_module("audited_reference_state", state_path)
    before = np.zeros((64, 64), dtype=np.uint8)
    before[20, 20] = 1
    after = before.copy()
    after[20, 20] = 2
    mask = state.ResidualMask()
    for i in range(mask.min_observations):
        mask.observe(before, after) if i % 2 == 0 else mask.observe(after, before)
    # A game can require clicking a cell only when it is color 2, or alternate
    # a hazard phase in this cell. Shape equality is not decision equivalence.
    invariance = {
        "raw_frames_differ": state.exact_key(before) != state.exact_key(after),
        "per_frame_color_key_collides": state.invariant_key(before) == state.invariant_key(after),
        "frequently_changing_cell_is_removed": bool(mask.mask()[20, 20]),
        "masked_exact_key_collides": state.exact_key(mask.apply(before)) == state.exact_key(mask.apply(after)),
    }
    n = 12
    fatal_at = n + 1
    budget = {
        "survived_actions": n, "consistent_fatal_threshold": fatal_at,
        "survival_observations_are_consistent": all(t < fatal_at for t in range(1, n + 1)),
        "next_action_is_fatal": n + 1 >= fatal_at,
        "scope": "A logical counterexample, not an estimate of any hidden game's actual budget.",
    }
    return {
        "reference_source": str(state_path), "reference_source_sha256": hashlib.sha256(state_path.read_bytes()).hexdigest(),
        "state_abstraction_counterexample": invariance, "budget_claim_counterexample": budget,
        "scope": "Synthetic witnesses against universal safety/equivalence claims; no hidden data, no agent-performance result.",
    }


if __name__ == "__main__":
    results = diagnose()
    (ROOT / "reference_counterexamples.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

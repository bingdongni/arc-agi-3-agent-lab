# EME — Explore-Model-Execute Agent

An agent for the **ARC Prize 2026 (ARC-AGI-3)** competition. It solves unseen
interactive grid games (64x64, 16 colors, 8 actions) by separating play into
six phases:

**Perceive → Explore → Model → Plan → Execute → Adapt**

The core insight: exploration on incomplete levels is *free* (no score penalty),
so the agent explores aggressively, builds a verified symbolic world model, then
executes an optimal plan. Target: 110 games within a 9-hour wall-clock budget.

## Layout

- `src/types.py` — shared dataclasses (State, GameObject, Transition, WorldModel, …)
- `src/config.py` — all tunable constants (time budgets, phase ratios, thresholds)
- `src/perceiver.py` — raw grid → object-level abstraction (connected components,
  rotation-invariant shape signatures, canonical state hashing, change detection)

Pure standard-library Python 3.12+, CPU-only. The perceiver targets < 5 ms/frame.

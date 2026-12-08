# arc3-science

A clean-room research implementation for ARC Prize 2026 (ARC-AGI-3), built from
measured interfaces rather than assumptions.

## The two facts that determine the architecture

**1. Scoring is a depth game with a convex payoff.** The official per-game score is

```
E_e = min(  sum_{l<=k} w_l / sum_{l<=n} w_l ,          # completion cap
            sum_l w_l * S_l / sum_l w_l )              # weighted level scores
S_l = min(1.15, baseline_actions_l / agent_actions_l)^2
w_l = l                                                 # level index, 1-based
```

With `w_l = l`, the completion cap makes the *last* level of a game worth `n` times
the first. Measured on the real 25-game baselines: `vc33` (n=7) goes from 75% at
six levels to 100% at seven — one level, +25 points. Going from zero to one level
is +3.6. So the objective is maximum depth, not uniform action thrift.

**2. The LLM request budget cannot produce the actions.** The competition gives one
notebook, 9 hours, one GPU. Measured serving rate is ~300 requests/hour, i.e. ~2700
requests for 110 games = **~24.5 LLM calls per game**. A game needs hundreds of
actions. Therefore the overwhelming majority of actions must come from a policy
that costs no LLM calls, and the LLM is reserved for a few high-level inferences
per game (mechanism/goal induction, world-model revision).

Published evidence agrees: a pure CNN with zero LLM calls won the preview event at
12.58%; a zero-LLM, zero-training frontier graph search reached official private
rank 3; while per-step LLM baselines score below 1% on the official metric.

## Measured ground truth (offline testbed)

* `arc_agi` 0.1.0 / `arcengine` 0.1.0, Python 3.11.9, numpy 2.4.4.
* `Arcade(operation_mode=OFFLINE, environments_dir=...)` loads all **25 demo games**
  from `environment_files/<game>/<hash>/<game>.py` (source available).
* `EnvironmentInfo.baseline_actions` gives the **real per-level human baselines**
  (e.g. `vc33 [7,18,44,61,131,34,152]`, `ar25 [32,50,75,37,89,159,233,73]`).
* `Observation` (Pydantic `FrameDataRaw`) fields: `game_id`, `state`,
  `levels_completed`, **`win_levels`** (= n, the total number of levels),
  `action_input`, `guid`, `full_reset`, **`available_actions`** (the authority on
  legal actions — `vc33` level 1 exposes only `[6]`, i.e. click-only), and
  **`.frame`, which is a LIST of 64x64 grids** (animation frames), not one grid.
* `GameAction` is an Enum whose members do **not** construct from their int value
  (`GameAction(1)` raises) — always address members by name
  (`GameAction.__members__["ACTION1"]`), never by value.
* Engine stepping speed measured at **~3,090 steps/s**, so 110 games x ~500 actions
  is ~18 seconds of compute. Local experimentation is effectively unlimited;
  the scarce resource is GPU quota for *serving*, not for evaluation.

## Layout

```
arc3/            core library (env, scoring, state canonicalisation, policies)
spec/            mined ground truth about the 25 games, and an independent
                 reference implementation of the official scoring
tests/           unit tests; every module has one, run with pytest or directly
```

## Rule for this repo

Interface facts are measured (see the probes) and written down; nothing is guessed.
If a behaviour is not measured, it is marked as unknown in the module docstring
rather than assumed.

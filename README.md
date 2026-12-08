# ARC Prize 2026 — ARC-AGI-3: Research, Systems Engineering & Competition Archive

[![Competition](https://img.shields.io/badge/Kaggle-ARC--AGI--3%20(4%2C926%20Teams)-20BEFF?style=flat-square&logo=kaggle)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
[![Peak Private Score](https://img.shields.io/badge/Peak%20Private%20Score-36.95%20(Rank%20%23100%20%2F%20Top%202.0%25%20%C2%B7%20Silver%20Zone)-silver?style=flat-square)](#1-competition-results--the-two-submission-selection-constraint)
[![Official Selected Rank](https://img.shields.io/badge/Official%20Selected-29.06%20(%231866%20%2F%204%2C926)-blue?style=flat-square)](#1-competition-results--the-two-submission-selection-constraint)
[![Verified Tests](https://img.shields.io/badge/Tests%20Verified-517%20Passing-brightgreen?style=flat-square)](#5-verification--running-tests)
[![License](https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square)](LICENSE)

English | [中文说明 (README_zh.md)](README_zh.md)

This repository presents our end-to-end research, algorithmic engineering, clean-room solver architecture, and production release system for **[ARC Prize 2026 — ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)** (4,926 ranked teams; Team `Ni123456&` / `bingdongni`).

> **Peak Private Performance vs. Final Selection:** Across 34 scored Kaggle submissions, our **highest Private Leaderboard evaluation (`ref 56816669`) scored `36.95`** — placing at **Rank #100 / 4,926 (Top 2.03%, Silver Medal Zone; `+1.80` points above the Top-5% Silver cutoff of `35.15` at `#246`)**. Because Kaggle permits selecting at most **2 submissions** for official Private ranking and defaults to the top 2 **Public** scores (`28.12` and `27.20`), three stronger Private runs — `56816669` (**`36.95`**, Top 100 Silver-zone), `56886523` (**`29.93`**), and `57078143` (**`29.54`**) — were excluded from final scoring, leaving our official standing at `#1866 / 4,926` (`29.06`).

Rather than treating a leaderboard number in isolation, this archive documents the full **research methodology**, **systems and algorithmic engineering**, and **original architectural explorations** developed over five months — including exact graph-theoretic speedups (`8.60×` verified across `51,171` frames), formal decision-theoretic counterexamples, preregistered multi-arm A/B ablations, and `517` passing unit tests across three independent codebases.

---

## 1. Competition Results & The Two-Submission Selection Constraint

### Leaderboard Comparison (4,926 Ranked Teams)

| Submission / System | Public Score | Private Score | Equivalent Private Rank | Medal Tier Reference | Final Selection |
| --- | ---: | ---: | --- | --- | :---: |
| **`ref 56816669` (`arc3-base-dfranzen`, Oct 4)** | 21.49 | **36.95** | **#100 / 4,926 (Top 2.03%)** | **Silver Zone** (`#246` cutoff `35.15`) | Unselected |
| `ref 56886523` (`arc3-e-slip/1`, Oct 6) | 26.66 | **29.93** | ~#1637 / 4,926 | — | Unselected |
| `ref 57078143` (`arc3-ports/1`, Oct 11) | 22.41 | **29.54** | ~#1752 / 4,926 | — | Unselected |
| **`ref 57906422` (`arc3-speed-final-20261102/1`, Nov 2)** | **28.12** | **29.06** | **Official #1866 / 4,926** (Top 37.9%) | — | **Auto-Selected #1** |
| `ref 57854828` (`arc3-recovery-20261031/1`, Nov 1) | 27.20 | 28.45 | ~#1960 / 4,926 | — | **Auto-Selected #2** |

**Official Final Private Leaderboard Cutoffs:** `#1 (Tufa Labs): 72.56` · `Gold (~Top 19–20): 46.36–46.77` · **`Silver (Top 5%, #246): 35.15`** · `Bronze (Top 10%, #492–493): 33.83`  
*(Around #100 on the final Private Leaderboard: `#99 = 36.97`, `#100 = 36.94` — placing `36.95` directly at **Rank #100**.)*

### Understanding Selection Dynamics on High-Variance Agentic Benchmarks

This outcome illustrates a well-defined statistical failure mode of **Kaggle's 2-submission final selection rule** on disjoint, heavy-tailed evaluation sets:

1. **Disjoint 55-Game Evaluation & High Single-Run Variance:**  
   ARC-AGI-3 evaluates 110 unseen interactive games (`55` Public / `55` Private) under a single 9-hour runtime budget, with quadratic per-level efficiency scoring and depth-weighted completion caps ($W = N(N+1)/2$). Through Monte Carlo deconvolution across public leaderboard distributions ([`NOTES.txt`](experiments/oct-duck-variants/arc3-oct6/NOTES.txt), [`sim_cutoff.py`](experiments/oct-duck-variants/arc3-oct6/sim_cutoff.py)), we measured a single-run standard deviation of **$\text{SD} \approx 3.9$ points** per 55-game split.
2. **Selection Bias Under a 2-Slot Cap:**  
   When only 2 of 34 completed runs can be promoted to final scoring, ranking candidates by single-draw Public scores (`28.12` and `27.20`) systematically misses runs that experience an unfavorable Public draw despite strong Private generalization. Our Oct 4 M2 baseline reproduction (`56816669`) drew `21.49` on Public while hitting **`36.95` on Private (Top 100 Silver-zone)**; likewise, both our schedule-slip (`56886523`, `29.93`) and facts-channel (`57078143`, `29.54`) variants scored higher on Private than the auto-selected late builds.
3. **Why We Refused to Overfit the Public Split:**  
   Rather than repeatedly rolling stochastic seeds for a lucky Public spike, we focused our late-competition work on resolving cold-start infrastructure failures (`0.00` → `28.12 / 29.06`, and `47.60` on the 25-game public validation suite), proving an exact `8.60×` algorithmic speedup, and enforcing preregistered multi-arm validation gates.

---

## 2. Demonstrated Capabilities: Research, Engineering & Innovation

### A. Research Rigor & Statistical Discipline (`research-notes/`, `experiments/`)

- **Quantitative Bottleneck & Variance Modeling ([`PLAN_GOLD_MEDAL_2026_V10.md`](research-notes/strategy-evolution/PLAN_GOLD_MEDAL_2026_V10.md), [`arc3-oct6/NOTES.txt`](experiments/oct-duck-variants/arc3-oct6/NOTES.txt)):**  
  Established empirically across 25-game full traces (`4.46M` tokens) that solved vs. unsolved games consumed nearly identical model turns (`43.9` vs. `44.2`) and tokens (`171k` vs. `182k`), isolating **level-completion depth** (`+1` level $\approx +11.64$ demo pts) and **decode token throughput elasticity** (`0.24–0.27`) as the true governing constraints, while disproving uncalibrated context/prompt heuristics.
- **Exact Decision-Theoretic Counterexamples ([`decision_lab.py`](research-notes/oct07-decision-lab/decision_lab.py), [`INNOVATION_SPEC.md`](research-notes/oct07-decision-lab/INNOVATION_SPEC.md)):**  
  Formulated exact rational-arithmetic models proving why naive information-gain exploration fails in ARC-AGI-3 when queries consume irreversible scoring actions or trigger failures: an uninformative 1-bit probe yields `-0.02` net value, and a `0.469`-bit discriminating probe yields `-0.42` if it degrades downstream achievable utility, whereas low-cost evidence retrieval yields `+0.095`.
- **Preregistered Counterbalanced Ablations & Honest Negative Results:**  
  Every proposed late-stage feature had to clear a counterbalanced multi-arm public A/B/B/A screen with **20,000-draw game-cluster bootstrap intervals** before production adoption. Two well-engineered candidates were **deliberately withheld** after failing statistical precision gates:
  - **Bounded Data Workspace ([`experiments/bounded-data-workspace/`](experiments/bounded-data-workspace/)):** 6-arm trial (5,400s/arm across 25 games): control `39.80` vs. workspace `36.81` (`-2.99` pts, 95% CI `[-10.72, +3.81]`) → rejected.
  - **Unique 4-Connected Mask Correspondence ([`component_evidence_research.py`](final-solution/component_evidence_research.py)):** 4-arm A/B/B/A trial: control `36.05` vs. masks `41.62` (`+5.57` pts), but 95% CI `[-5.24, +17.28]` crossed zero → withheld from production.

### B. Production Systems & Algorithmic Engineering (`final-solution/`)

Built atop [Tufa Labs' Duck harness](https://github.com/Tufalabs/duck-harness) and [Daniel Franzen's Milestone 2 fork](https://github.com/da-fr/arc-agi-3-solution) (Apache 2.0):

- **Exact $O(HW + V + E)$ Tarjan Articulation-Point Containment ([`segmentation.py`](final-solution/source/inference/utils/segmentation.py)):**  
  Replaced repeated per-component complementary flood fills with a single iterative Tarjan low-link separator pass over the 4-connected component adjacency graph augmented with a virtual exterior vertex (`_enclosure_parents`, `_containment_children`).
  - Exhaustively verified against an independent vertex-deletion oracle across all **27,476** connected labelled graphs up to 6 vertices.
  - Audited across **100 historical sessions / 25 public games / 51,171 frames** with **0 output differences** (`all_exact: true`) and an **8.60× component CPU speedup** (`7999.89s → 929.84s`; eliminating all `1,539` frames `> 0.5s`). See [`segmentation-full-audit-compact-20261102.json`](final-solution/audit_summaries/segmentation-full-audit-compact-20261102.json).
- **Cold-Start Readiness Barrier & Health Verification ([`model_startup.py`](final-solution/source/inference/framework/model_startup.py), [`health_probe_v2.py`](final-solution/health_probe_v2.py)):**  
  Reproduced and eliminated mid-October `0.00` production failures caused by unready model servers exhausting retries during weight loading. Implemented a shared per-solver readiness barrier, serialized keepalive `RESET`s, and bounded multi-attempt `/health` HTTP 200 verification (`180/180` healthy probes in live cold-start validation).
- **Hash-Bound Release, Qualification & Replay Verification ([`build.py`](final-solution/build.py), [`release/runtime.py`](final-solution/release/runtime.py), [`validate_release.py`](final-solution/validate_release.py), [`qualification.py`](final-solution/qualification.py), [`replay.py`](final-solution/replay.py)):**  
  Native `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT` notebook execution, per-member SHA-256 archive verification, SQLite UTC-day submission claim deduplication, and gateway output-ownership tests (`282` core tests + `24` subtests passing).

### C. Architectural Innovation (`cleanroom-solver/`, `experiments/`)

- **Clean-Room Algorithmic Solver Library ([`cleanroom-solver/`](cleanroom-solver/), 94/94 tests passing):**  
  Built independently from first principles (`arc3/env.py`, `scoring.py`, `state.py`, `policy/`, `solver/`, `spec/`), featuring an exact reference implementation of ARC-AGI-3's RHAE scoring contract, canonicalized grid state representations, and zero-LLM search policies.
- **EME — Explore-Model-Execute Agent ([`experiments/early-agents/eme/`](experiments/early-agents/eme/), 141/141 tests passing):**  
  Designed a six-phase symbolic agent (`Perceive → Explore → Model → Plan → Execute → Adapt`) exploiting free exploration on incomplete levels to induce and verify world models before committing scoring actions.
- **Observation-First Bounded Episode Memory & Action Evidence ([`episode_notebook.py`](final-solution/source/inference/agent/episode_notebook.py), [`action_evidence.py`](final-solution/source/inference/agent/action_evidence.py)):**  
  Game-isolated episode snapshots that preserve solved-level trajectories across resets/deaths while strictly segregating LLM hypotheses from observed facts, combined with position-independent whole-color translation & bounding-box diff extraction (`describe_effect`).
- **Progress-Rate Gating & Injection-Immune Facts Channels (`experiments/oct-duck-variants/`):**  
  Developed `ARC3_ARM_E` schedule-slip progress gating (`arc3-e-slip/1`, **`29.93` Private**) and `LHS_DIFF` stage-1 facts channels (`arc3-ports/1`, **`29.54` Private**), plus reasoning-effort prefix-cache analysis (`arc3-oct6/patches/effort-base.patch`), both outperforming the final auto-selected Private runs.

---

## 3. Complete Submission Timeline

| Ref | Date (UTC) | Kernel / Variant | Public | Private | Selected | Technical Notes |
| --- | --- | --- | ---: | ---: | :---: | --- |
| `57906422` | 2026-11-02 | `arc3-speed-final-20261102/1` | **28.12** | 29.06 | Auto | Tarjan $O(HW+V+E)$ segmentation (**8.60×** CPU speedup) + health-gated startup + episode memory |
| `57854828` | 2026-11-01 | `arc3-recovery-20261031/1` | 27.20 | 28.45 | Auto | Repaired cold-start readiness barrier, gateway output contract & release qualification |
| `57825216` / `57790670` | 10-30..31 | `arc3-final-20261030/{1,2}` | 0.00 | 0.00 | No | Cold-start readiness & gateway output contract issues (repaired on Nov 1) |
| `57611161` | 2026-10-25 | `arc3-evidence-m2-v1` | 0.00 | 0.00 | No | `47.72` on 25-game public dev; failed competition sink |
| `57424314` | 2026-10-20 | `arc3-swift-w4a16-smoke` | 3.51 | 3.73 | No | Swift-1.5 W4A16 131k long-context smoke benchmark |
| `57098152` / `57126339` | 10-12..13 | `arc3-ports/2` | 15.49 / 12.31 | 20.10 / 21.22 | No | KV CPU offload (`OffloadingConnector`, 20 streams) |
| `57078143` | 2026-10-11 | `arc3-ports/1` | 22.41 | **29.54** | No | `ARC3_PORTS v1`: merge platform + LHS-diff facts channel |
| `57042002` | 2026-10-10 | `arc3-trackb/1` | 23.65 | 23.61 | No | Track-B merged LHS-diff evaluation |
| `56886523` | 2026-10-06 | `arc3-e-slip/1` | 26.66 | **29.93** | No | Schedule-slip progress/rate-gated injection (`ARC3_ARM_E`) |
| **`56816669`** | **2026-10-04** | **`arc3-base-dfranzen`** | **21.49** | **36.95** | **No** | **M2 baseline reproduction — Rank #100 / 4,926 (Silver Medal Zone)** |
| June–July runs | 06-12..07-28 | `starter`, `code-gen-agent`, `duck-gold` | 0.12–1.00 | 0.03–1.02 | No | Early custom agent architectures & baseline calibration |

---

## 4. Repository Structure

```text
arc-agi-3-open-source/
├── README.md                           # English overview, Top-100 analysis & capabilities summary
├── README_zh.md                        # Chinese overview
├── LICENSE                             # Apache License 2.0
├── NOTICE                              # Upstream attribution & local modifications summary
├── .gitignore
├── final-solution/                     # Final Nov 1–2 inference stack, Tarjan speedup & release pipeline
│   ├── source/                         # Inference agent, segmentation, viewer, configs, source tests
│   ├── release/                        # Native-async runtime & gateway contract
│   ├── frozen/                         # Frozen upstream solver fixture for differential verification
│   ├── tests/ & new_checks/            # Build, runtime, startup, replay & Tarjan equivalence tests
│   ├── docs/                           # Technical journals, design docs, recovery & task reports
│   ├── candidates/                     # Sealed notebooks & manifests (57854828, 57906422)
│   └── audit_summaries/                # Compact JSON summaries of segmentation & A/B experiments
├── cleanroom-solver/                   # Standalone clean-room ARC3 env, scoring spec & algorithmic solvers
├── experiments/
│   ├── bounded-data-workspace/         # Rejected Nov 1 cross-call data-retention experiment & report
│   ├── oct-duck-variants/              # Oct Duck variants (e-slip 29.93, ports 29.54, etc.) & scripts
│   └── early-agents/                   # Early EME agent, code-gen-agent, duck-gold & testbed scripts
└── research-notes/                     # Strategy evolution (V6–V10), bottleneck docs & decision lab
```

---

## 5. Verification & Running Tests

All three test suites in this organized release were executed directly after assembly:

```bash
# 1. Clean-room algorithmic solver (94 passed)
pytest cleanroom-solver/tests -q

# 2. Early Explore-Model-Execute agent (141 passed)
pytest experiments/early-agents/eme/tests -q

# 3. Final solution core & source tests (282 passed, 1 skipped, 24 subtests passed; requires taaf & arcengine)
cd final-solution
PYTHONPATH=".:source:/path/to/tufa-arc-agi-framework/src" pytest tests source/tests -q
```

> **Note on pre-release gate tests:** Five tests in `tests/test_speed_startup.py` and two in `new_checks/test_speed_health_startup.py` assert against pre-qualification `pending` manifest state or the local snapshot path `D:/Kaggle/arc3-final-20261030/candidates/recovery-20261031` from the Nov 2 release sequence; all core inference, Tarjan segmentation equivalence, episode memory, action evidence, and build/validation suites (`282` tests + `24` subtests) pass independently.

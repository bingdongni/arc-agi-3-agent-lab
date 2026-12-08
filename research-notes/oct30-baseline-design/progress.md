# ARC3 final candidate ledger — plan: D:/Kaggle/arc3-research-20261030/implementation-plan.md

- User authorized research, substantial reconstruction and up to two pushes/submissions; latest steering emphasizes top-team evidence and independent improvements.
- Research: current snapshots saved; 7 public notebooks downloaded without model weights. Top-team private methods remain unknown.
- Ruling: Batch is not a positive scoring signal — ordinary commits may be Batch; use official flag or responding gateway. Cost if wrong: unresolved modes fail visibly and need contingency.
- Ruling: create a small standalone snapshot directory, since the task root and current candidate are not Git repositories. Preserve originals and all valid submitted versions.
- Ruling: keep the current serving model/base scheduler; publish experimental memory changes as unverified until actual scoring. Avoid an uncalibrated scheduler refactor with no defensible counterfactual measurements.

| Interfaces | Compatibility review |
|---|---|
| Task 1 runtime -> Task 3 validation | Native async runtime has testable mode and execution APIs; validation exercises generated artifact rather than only helper functions. |
| Task 2 source -> Task 1 build | Builder reads isolated source at build time and hashes members; rebuild is mandatory after memory edits. |
| Task 1/2 -> Task 4 | Exact source/notebook hashes must match the committed remote version before submission. |
| Task 1 internal | Native async exceptions abort later cells; commit placeholder is forbidden in scoring. |
| Task 2 internal | Winning action attribution is based on previous frame; snapshot update must trigger fresh context estimation. |
| Task 3 internal | Observed replay coverage is not a counterfactual policy score. |
| Task 4 internal | Push completion and code submission ID are distinct evidence; neither proves final scoring completion. |

- Baseline old builder: 8/8 unittest tests pass, but those encode Batch-as-score and do not verify artifact freshness.
- Baseline evidence tests: running under existing evidence environment; pytest unavailable, using unittest discovery.

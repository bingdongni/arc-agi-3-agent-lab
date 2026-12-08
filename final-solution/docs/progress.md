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
- Continuation: the old 35-test evidence suite passed, but the old equivalence check was self-referential; Task 3 must use the separate SHA-verified upstream fixture. pytest/IPython/ipykernel/nbclient installation in the root evidence environment is complete.
- Research continuation: checked October 25 primary failure-analysis paper and October 16 Makaroff research log; docs/research.md distinguishes controlled findings, public scores and unknown private methods. Apache-2.0 LICENSE/NOTICE retained.
- Cleanup attempted only for the unused nested ARC3-Inference/.venv after absolute-path and active-process checks. Automatic approval policy rejected the deletion, with no files removed; retain it and continue. The working root evidence environment and all archives remain available.
- Task 1 implementation: e5dce96, 22 focused tests passed; independent review dispatched with c3492ca..e5dce96 diff. The known broader-suite fixture gap remains assigned to Task 3.
- Task 1: complete. Independent spec compliance and quality review approved; generated wrapper ordering/exception and ordinary-commit probes passed. Review: docs/task-1-review.md.
- Task 2: dispatched /root/episode_memory_impl, BASE 66297c2; scope is episode module, direct ToolAgent lifecycle/trim hooks and behavioral tests. No other implementation runs concurrently.
- Live read-only check: Kaggle API reports GPU 20.55h used / 9.45h remaining, refresh 2026-10-31 00:00 UTC; competition deadline is 2026-11-02 23:59 UTC and team count is 4,969. No push or submission made in this continuation.
- Task 2: complete at 46458b2 after fix round 1. Original review found and fix resolved interpretation level duplication; scoped re-review approved. Reports: docs/task-2-review.md and docs/task-2-fix-review.md.
- Task 3: implementation commit 3007338; full local verification reported 79 passed, 24 subtests, one documented zmq Proactor warning. Independent Task 3 review is pending. No Kaggle mutation yet.
- Ruling: apply the existing notebook-start soft deadline to scoring during Task 3. Per-game 532 minutes excludes setup while target global budget is 32400 seconds; retain the existing 600-second teardown reserve. Cost: up to ten minutes of nominal computation, in exchange for bounded teardown and output validation before hard termination.
- Task 3 final fixes: parser truncation/grammar, replay game alignment, zero-row and nested-credential rejection, source/runtime/builder/test/submission bindings, and synthetic deadline execution are implemented. Fresh serial verification passed 101 tests, 24 subtests, and the rebuilt notebook passed direct nbclient execution. The 100-session archive audit found 25 matched game IDs with pass ambiguity correctly reported. Kaggle push/submission remains pending release mutation.

## 2026-10-30 late continuation — current state

The entries above are historical. The current release, evidence, limitations and
next actions are recorded in [evening-20261030.md](evening-20261030.md).

- Recovered formal best 26.66 (`arc3-e-slip/1`); the two later 0.00 results remain unexplained without competition-rerun traces.
- Implemented automatic bounded action contrasts, optional feature verification, real SDK scoring-path tests, zero-action failure detection, exact-version publishing and daily submission guards.
- Serial full suite: 142 tests and 24 subtests passed. Real Kaggle SDK enum responses and both public-validation drivers are covered.
- Two completed short GPU screens cost about 1.0232 hours combined. The automatic-evidence screen was 6.1905 versus 8.1196 mean score on six public games, one ordered stochastic draw per arm. This does not establish causal or private-set improvement.
- Model checks remain off. Automatic evidence is provisionally on, with full-pixel translation checks and no added action-blocking rule.
- Private production **version 2** is COMPLETE and remote-verified; no competition submission was made in this continuation. Notebook hash: `dbbc5714718f4bc7d9d1073b99280b751724df57464788c34beb092d065ad1b9`.
- Full 25-public-game single-pass validation is RUNNING, with a 7,200-second policy budget and 9,000-second hard cap. Production and full-validation source archive: `4ca30c9bba1e8261c043f9578805e5168f1188e0411e7b39fb7fc18db2f1d421`.
- Same-chat continuation is scheduled for Oct 31 01:50 result verification and Oct 31–Nov 2 at 08:05 China time. It requires a running computer/app and gates any submission on evidence, exact artifact identity and actual daily allowance.
- No medal/private-score claim is supported yet. Preserve the known valid fallback and review both final-selection slots before Nov 3 07:59 China time.

### Oct 31 01:50 heartbeat result

- Full public validation v1 is COMPLETE: mean 47.59988977, 7/25 games won, 110/183 levels, 5,233 non-RESET actions. Other 18 games stopped at budget; no crashed/gave_up states or solver-error notes.
- Exact full-validation and production v2 remote cells/inputs/source were reverified. Source remains `4ca30c9bba1e8261c043f9578805e5168f1188e0411e7b39fb7fc18db2f1d421`. No source changes, repushes, new GPU runs or competition submissions.
- Three sampled transcripts contain 121 action-evidence feedback messages, no auxiliary-channel errors and 11 recovered model-code errors. Four missing-wrapt startup messages appear in all three GPU runs; the earlier case-sensitive log scan was corrected. End-budget timeout messages are documented.
- Token counters differ: action/final records 4,112,381 versus analyzer notes 4,326,477; do not imply exact matched compute. GPU balance is 6.10934 hours, zero reserved, before the 08:00 refresh.
- Production v2 passes the public stability gate. The 47.60 public-environment score is not a formal leaderboard/private score, and no causal uplift or medal level is established. At 08:05, reconcile real submission history, daily allowance and exact artifact before the one eligible formal submission. Full audit: `reports/full-validation-audit-20261031.json`.

### Oct 31 user-requested continuation — formal submission sent

- API preflight at 11:24 China time confirmed one submission available, no Oct 31 submission, and refreshed GPU balance 30 hours.
- Fixed local publication-state preservation and added atomic SQLite UTC-day/notebook-version claims. Full tests: **148 passed, 24 subtests**; publication subset: **20 passed**. Inference source/Notebook stayed byte-identical to validated v2; no new push or GPU experiment. Commit: `28187f0`.
- Sent exactly one formal code-submission request: **57825216**, `bingdongni/arc3-final-20261030/2`, accepted **11:32:59 China time**. Latest API status at **11:42:48** is **PENDING**, score absent; today's allowance is **0**. Receipt: `dist/publication-receipt.json`; claim ledger: `reports/submission-claims.sqlite`.
- CPU scale check: actual harness/sandbox/SQLite/competition REST with 110 synthetic sessions, 120 solver slots, ten active streams; all completed 220 deterministic toy actions, with 110 feedback and 110 episode-notebook deliveries, no session-marker leaks or solver-error notes. This is a transport/isolation check, not a policy score. Report: `reports/live-harness-scale-20261031.json`.
- Repurposed `arc3` to monitor this formal submission hourly, quiet on unchanged status and paused on completion/failure; `arc3-2` daily continuation remains. SDK PENDING has enum value 0 and can be omitted by `to_dict`; monitoring reads `status.name` explicitly.
- Do not retry v2, duplicate today's submission or use public 47.60 as formal/private evidence. The best completed formal result remains the historical 26.66 until the new evaluation finishes.

### Oct 31 12:14 heartbeat — formal result recorded

- Official competition API check at **2026-10-31 04:14:15 UTC / 12:14:15 China time** returned **57825216: COMPLETE, public score 0.00**, changing the previous PENDING state. Explicit SDK `status.name` and score are preserved in `reports/submission-57825216-status.json`; the transition is appended to `reports/submission-57825216-events.jsonl`.
- Exact submission: `bingdongni/arc3-final-20261030/2`, Notebook SHA256 `dbbc5714718f4bc7d9d1073b99280b751724df57464788c34beb092d065ad1b9`. The accepted receipt and SQLite unique claims remain intact. No retry, repush, new submission or GPU experiment was performed.
- The result-check time does not establish the actual evaluation start, duration or failure cause. Competition-rerun traces remain unavailable; the formal-zero root cause is **unresolved**. Public-environment 47.60 and synthetic test passes are not formal/private-score evidence.
- **arc3 is PAUSED** after this terminal result; **arc3-2** daily research/qualification remains unchanged. Preserve formal best **26.66**, submission **56886523**, as fallback. Today's allowance was last observed as zero; the next window is **Nov 1 08:00 China time**, requiring fresh official eligibility checks and evidence-backed changes before any later submission.

### Oct 31 recovery after user steering

- Current recovery details and limitations: [recovery-20261031.md](recovery-20261031.md). No new formal submission. Accepted receipt/claims and formal 26.66 fallback preserved.
- Reproduced cold-model requests exhausting retries before any non-RESET action; a shared readiness barrier with serialized startup RESETs makes the same two toy games win. This is a reproduced failure mechanism, not a trace-backed explanation of 57825216. Previous full GPU validation pre-waited for readiness and did not exercise this production difference.
- Inference/runtime checks: **161 tests, 24 subtests passed**. Added true original-pickle compatibility, cancellation, shared-health and cold-model regression coverage; corrected the notebook budget origin to the first production runtime cell.
- One real-model cold-start diagnostic pushed at 13:06 China time. Canonical returned id **bingdongni/do-not-submit-arc3-cold-start-recovery/1**, source **3adbaa4dd9fd762c7e4055fa2d270f450eb2b62804a3ae5bdcd85fc3bdce1e4f**, Notebook **8e802d5b4eba8b2c171a4569addcc698ae6f3172c2f7a5258b6248935ddb225c**. Exact remote code/runtime/input metadata verified. QUEUED at 13:11; no retry or second push. Hard cap one hour; two public games through local competition REST. Actual Kaggle Parquet sink is absent and explicitly not validated.
- Fixed actual SDK QUEUED enum-zero omission and title-derived slug handling in publication. Accepted pushes are persisted before remote waits, mismatched ids block submission, and accepted/pushed receipts cannot be overwritten by another push. Subsequent production directories are selected via `--dist`.
- Repurposed `arc3` for the exact cold-start diagnostic, hourly at minute 30. The final two-stage monitor expires Nov 2 00:00 China time, allowing it to audit the conditional comparison described below. It stays quiet on queued/healthy states and pauses on terminal failure/completed comparison. `arc3-2` daily research/eligibility remains unchanged.
- Corrected scoring-file ownership: removed gateway-file deletion and the in-notebook finalized-Parquet requirement; retained actual action progress checks and standalone finalized-file validation. A real open PyArrow writer survives setup. This repairs an unsupported protocol assumption without claiming the zero's actual cause.
- New releases require a source/artifact-bound startup qualification before a formal request. A missing/stale qualification blocks before the allowance/API submission path. Startup-only proof is explicitly separated from actual gateway output and private-score claims.
- Independent mask prototype stayed outside production. Read-only audit of the unchanged 100-session archive: 18,463 nonterminal transitions, 10,347 exact additional correspondences on 6,704 transitions, additional evidence in 23/25 games; 23 synthetic/invariance tests passed. No score uplift is inferred. Full details and proposed isolated-process comparison are in the recovery journal.
- Final local verification: **203 tests, 24 subtests passed**, 72.12 seconds. Replacement is sealed at `candidates/recovery-20261031`, Notebook SHA256 **38615be809e32ad3485c5b5314f521c08e3bd92d56e638eb5f6bd972c8c3e694**, inference source **3adbaa4dd9fd762c7e4055fa2d270f450eb2b62804a3ae5bdcd85fc3bdce1e4f**. It is neither pushed nor submitted. Manifest verification passes; its pending startup qualification demonstrably blocks before any API call. The real-model diagnostic is still queued at the last API/page checks.
- Added Git byte preservation and verified all 117 tracked files against their staged bytes, preserving sealed hashes across Windows checkouts. Commits: recovery **33cafd5**, byte preservation **10158aa**.
- Prepared, but did not launch, a bounded public feature comparison: A/B/B/A, four fresh policy subprocesses, 90 minutes each, successful idle cache flush between arms, six hours total policy time, 7.5-hour Notebook cap. Notebook **f906f5476edff12c18b50cd423d0757b1fb83ad3865e069f6cb76a2744085a78**. Eight controller/analysis tests passed. Launch is blocked pending real cold-start qualification, sealed artifact checks, >=9 free raw GPU hours and the Nov 1 08:00 China-time cutoff. No additional competition request.
- The existing `arc3` monitor may launch that one sealed comparison only after a genuine cold-start PASS and successful artifact-bound qualification; it then tracks only the accepted comparison version. Failed qualification, insufficient quota or the cutoff stops the automatic branch. It cannot merge the prototype or submit to the competition. The saved configuration was read back and verified; no duplicate automation was created.

### Oct 31 16:06 daily reconciliation

- Official history still ends with **57825216: COMPLETE, 0.00**, exactly one Oct 31 request, allowance **0**. Raw quota: **29.514857 GPU hours unreserved**. No new competition request or GPU job was started. Evidence: `reports/daily-review-20261031-0805utc.json` and summary.
- Exact cold-start diagnostic `/1` changed QUEUED to **RUNNING**, with no API failure message; startup qualification is still pending and no feature-comparison push receipt exists. RUNNING does not prove model readiness or successful cold-start validation. The existing `arc3` monitor retains its exact-result/conditional-launch duties.
- The daily heartbeat was delivered at **08:05 UTC / 16:05 China time**, differing from the requested 08:05 China time. Updated the same `arc3-2` task to an explicit UTC start and two remaining occurrences, **Nov 1 and Nov 2 00:05 UTC / 08:05 China time**, and refreshed its obsolete v2 prompt. Read-back plus recurrence parsing confirms both saved timestamps; actual scheduler delivery remains unverified. No duplicate task or changes to the hourly monitor. Evidence: `reports/daily-schedule-audit-20261031.json`.
- Preserve formal 26.66 fallback, accepted v2 receipt/claims and sealed repair artifacts. Await the real cold-start audit before qualification, long research or any future eligible formal candidate.

### Oct 31 16:31–16:36 cold-start audit and controlled research

- Cold-start diagnostic **`do-not-submit-arc3-cold-start-recovery/1` COMPLETE, audited PASS**; precise remote source/execution cells/input/runtime metadata match. Downloaded only small summaries/logs and two text transcripts, no weights/SQLite. Report: `reports/cold-start-audit-20261031.json`.
- Elapsed 2,401.49 s, **8/15 public levels**, 656 recorded actions / **654 non-RESET**, **357,130 recorded generated tokens**; 160 model requests / **0 before readiness**. First model request 803.079 s, first non-RESET action 830.961 s. Four startup RESETs, including the periodic 492.036 s keepalive; all 658 gateway commands HTTP 200. Both games cancelled at budget, not fully won.
- Text logs show **79 anchored action-feedback fields, 0 auxiliary-error fields**, 8 recovered model-code exceptions and 2 stale-state protection interruptions. Budget timeout at action 223 has two duplicate driver records; four missing-wrapt startup messages and three resolver-warning records remain documented. Local simulator hides baselines and has no real Kaggle Parquet sink: no formal/private score claim and no proof of the actual 57825216 zero cause.
- Ran `qualification.py --dist candidates/recovery-20261031` successfully, binding only startup scope at 16:35:22. Candidate Notebook/source hashes unchanged; candidate not pushed/submitted. Qualification is not permission to submit a diagnostic or bypass later eligibility/version checks.
- Guarded launcher accepted **one** experimental push at 16:35:42: **`bingdongni/arc3-mask-evidence-comparison-20261031/1`**. Pre-push GPU remaining 29.325864 h; no formal request. Exact remote Notebook/source/prototype/controller and runtime inputs verified; execution cells SHA256 **7d3348ce12c5b8dd1ccce8ce1a5e22f4a8de45b7f270f1f9e5633539cdf96e7c**. Official **RUNNING** at 16:36:23. Receipt and audit: `reports/mask-comparison-push-20261031.json`, `reports/mask-comparison-version-audit.json`.
- `arc3` now ACTIVE only for that exact comparison version, with no additional GPU/push/competition actions authorized in the monitor. Await complete four-arm evidence before paired public analysis; do not merge or infer private uplift automatically. Daily Nov 1/2 08:05 checks, formal best26.66 and accepted v2 receipt/claims remain preserved.

### Oct 31 23:27–23:32 comparison terminal audit

- **`arc3-mask-evidence-comparison-20261031/1` COMPLETE**, exact remote execution/source/prototype/controller/input/runtime audit passes. All four arms valid with the same 25 distinct games; means independently recomputed; no solver-failure notes. Summary SHA256 **f955a048c8f0f79975383db33b0df93947973ab22e0efc93e69758d30ad97d68**.
- A/B/B/A public means **33.106175 / 39.577520 / 43.671098 / 38.993270**; levels **81 / 94 / 98 / 89** of 183 each, full wins **5 / 4 / 5 / 6**. Non-RESET actions **3584 / 3784 / 4124 / 3360**; recorded generated tokens **3238536 / 3277249 / 3121036 / 3167803**. Prototype augmented counts **0 / 1325 / 1676 / 0**, prototype errors all zero. Five serving HTTP-200 flushes; total elapsed 24058.59 s. Raw account GPU decrease6.687779 h, remaining **22.638084 h**.
- Paired analysis: control **36.049723**, masks **41.624309**, difference **+5.574587 points**; replicate pair differences **+6.471345 / +4.677828**. Conditional 95% game-cluster interval **[-5.237233, +17.281702]**, fixed seed and20k draws. It crosses zero; the predeclared screen is **false**. 11 games improved/9 worsened/5 tied; median difference zero. Combined masks levels192 versus control170, but full wins9 versus11. **Keep prototype outside production.** No private/medal or formal-score implication.
- Four matched transcripts selected by the first SHA256-ordered public game show feedback fields **47/34/36/39**, mask-bearing fields **0/18/9/0**, no sampled auxiliary-error fields. These samples contain23 recovered model-code exception messages and1 stale-state guard interruption; child logs have8/8/7/10 budget-timeout lines, not necessarily distinct requests. No all-session exception-free claim. Reports: `mask-comparison-audit-20261031.json`, `mask-comparison-analysis-20261031.json`, `mask-comparison-feedback-audit-20261031.json`, `mask-comparison-sensitivity-20261031.json` under reports.
- Completed result monitor **arc3 deleted** through the automation tool; **arc3-2 ACTIVE** remains scheduled for Nov1/2 08:05 China time. No new formal submission, GPU job, repush, rebuild, prototype merge or qualification overwrite. Preserve the startup-qualified unchanged recovery candidate, accepted v2 receipt/claims and formal best **26.66** for the next daily evidence/eligibility review.

### Nov 1 08:10–08:18 daily eligibility and formal request

- Fresh official history/allowance: no Nov1 request, allowance **1**, raw GPU balance **22.638084 h**; no unresolved claim. Deadline still Nov2 23:59UTC / Nov3 07:59China, one request/day. Existing source/test/manifest and startup qualification pass exact-hash verification. Evidence: `reports/submission-preflight-20261101.json`.
- Used the unchanged sealed repair **without masks**, preserving its 203-test/24-subtest evidence, cold-start PASS and two25-game public control runs. No rebuild, source change, new prototype adoption or qualification overwrite. Public evidence still does not prove private performance or actual Kaggle sidecar output.
- One ordinary private/offline production push accepted: **bingdongni/arc3-recovery-20261031/1**, ordinary commit COMPLETE. Remote execution cells/input/image/GPU match. Notebook **38615be809e32ad3485c5b5314f521c08e3bd92d56e638eb5f6bd972c8c3e694**; source **3adbaa4dd9fd762c7e4055fa2d270f450eb2b62804a3ae5bdcd85fc3bdce1e4f**; execution cells **333038b1fd7869682bba0b0234de8a8b1e7e69e061ecacd546e52bff374ddb17**.
- Exactly one formal request accepted **08:13:57.633 China time**, submission **57854828**. Official08:15:23 status **PENDING**, score absent, allowance **0**. Explicit SDK status.name saved in `reports/submission-57854828-status.json`; initial event appended. Receipt in `candidates/recovery-20261031/publication-receipt.json`, accepted claim **b96632c32a0847c097a5091a0ce689ee**. Old dist receipt/Oct31 accepted claim remain untouched. Never retry this version.
- Ordinary commit driver confirms commit/gateway-absent mode and no weight launch. Post-commit GPU balance **22.626451h**; no research GPU experiment. Formal PENDING does not mean a score or successful private execution. New **arc3-57854828** only monitors the formal result; **arc3-2** keeps the final Nov2 08:05 China-time review. Saved schedules read back; today's daily trigger arrived08:09China.
- Publisher limitation noted for final review: `reports/release-remote-vN` is shared across Notebook ids. Today's v1 cache was empty and validated; future same-version/different-id use must isolate the cache safely or get a tested publisher fix, rather than ignoring a mixed-file rejection. No inference or scoring-root-cause claim follows.
- Next: await57854828's real result, preserve formal best **26.66**, and use actual completed evidence for the last UTC-day opportunity and two final selections. No valid-score/private-medal guarantee.

### Nov 1 17:26 formal result — new known public best 27.20

- Official API at **2026-11-01 09:26:45.208615 UTC / 17:26:45 China time** changed **57854828** from PENDING to **COMPLETE**, public score **27.20**, total output bytes3782. Saved explicit SDK status.name and the real transition in `reports/submission-57854828-status.json` / events JSONL. No error description was present. Observation time does not establish actual evaluation start/end or queue duration.
- Exact production version **bingdongni/arc3-recovery-20261031/1**, Notebook **38615be809e32ad3485c5b5314f521c08e3bd92d56e638eb5f6bd972c8c3e694**, source **3adbaa4dd9fd762c7e4055fa2d270f450eb2b62804a3ae5bdcd85fc3bdce1e4f**. Mask prototype remains outside production; accepted receipt/claims and startup qualification are preserved.
- **27.20** is the new best known completed formal public score, **+0.54 points** over **26.66** (56886523、arc3-e-slip/1). Preserve both effective versions for final review. Positive formal scoring is established for this artifact; causal attribution of repairs, old-zero root causes, private-score gain/rank and medal placement are not established.
- Completed **arc3-57854828 monitor deleted** through the official automation tool. **arc3-2 ACTIVE** retains the final Nov2 08:05 China-time review, with its prompt updated to the real terminal score and both valid versions. No new submission, retry, push, GPU job, code/artifact/qualification mutation, claim rewrite or final-selection operation in this check.
- Next: final evidence/eligibility and two-selection review. Last UTC-day window begins Nov2 08:00China; deadline Nov3 07:59China. Fresh official limits and an independently justified candidate are required; do not simply repeat the now-scored version to use the final opportunity.


## Nov 1 user approval boundary and final research

The user has revoked automatic authorization for the last competition request.
Prepare and validate the exact candidate first; report its Notebook/source hashes,
canonical id/version, evidence and limitations, then obtain a new explicit user
approval before sending any final request. Silence, the daily window and prior
submission authorization are not approval. A changed candidate requires renewed
approval. No final request is currently approved. The Nov 2 daily automation has
been updated accordingly. Preserve formal 57854828/27.20 and 56886523/26.66, both
accepted receipts and all accepted/unresolved claims.

New source research is isolated from the scored snapshot at commit
cfd950b6c0906bd57631ae66e58915d01636d55e. See
`docs/final-research-20261101.md` for research evidence and the separate checkout.

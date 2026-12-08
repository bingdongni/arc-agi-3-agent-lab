# Final research, Nov 1

No final competition request is approved. The user must approve the exact
reviewed artifact/version after the evidence is reported.

Preserved scored checkpoint: cfd950b6c0906bd57631ae66e58915d01636d55e, formal
57854828 COMPLETE/27.20. Its startup qualification and accepted receipt remain
unchanged. Independent research checkout: `D:\Kaggle\arc3-research-final-20261101`.
No new GPU job or competition request has been made in this research stage yet.

Fresh raw quota on Nov 1: 26,544.778 seconds used, zero reserved, 108,000 total;
22.6264506 hours free, refresh Nov 7 UTC00:00.

Initial diagnosis: four matched transcripts from the completed mask comparison
contain 108/71/60/90 Python result blocks and 9/3/1/11 traceback-bearing blocks.
There are 9 NameErrors caused by missing variables across these samples. These
are four runs of one preselected public game, not a representative estimate for
all games. An observational-data namespace that survives isolated Python calls
is a research hypothesis; it has not been implemented or shown to improve score.

The proposed design preserves bounded pure data with observation provenance,
restores supported functions against it, excludes live frame/runtime handles,
and isolates each game. Data snapshots are not automatically refreshed. Reset/
level boundaries and stale data require explicit treatment and adversarial tests.
No mask feature will be merged based on its inconclusive previous comparison.

Primary references under review:
- https://arxiv.org/abs/2607.15439 (controlled executable-model ablations; models
  and effort differ from this fixed local model, no guarantee of transfer).
- https://arxiv.org/abs/2610.00834 (Kepler; reported replays include public
  development, so final replay score is not first-exposure acquisition).
- https://github.com/NIMI-research/Tycho (optional executable hypotheses and
  persistent workspace; published public scores use different, stronger models).

Next: implement and validate a reversible experimental capability, then a
preregistered resource-bounded comparison only if local correctness checks pass.

## Implementation and preregistered comparison

Implemented an opt-in data workspace in the isolated research checkout. It
transfers exact inert builtin values through a bounded typed graph, preserves
shared references and tuple/set/dictionary-key types, and validates restoration
before exposing it. No pickle, live frame handles, arbitrary classes or model
code is serialized as data. Supported source-only functions can depend on the
retained pure data. Provided runtime globals remain fresh and are reserved.

The journal is private to each game/session. RESET or a level change clears the
entire data namespace, including when the boundary occurs inside a snippet. A
timeout without a final payload clears the journal and never replays actions.
Snapshots retain an observation-step range and are explicitly not automatically
updated or promoted to verified mechanics. The feature is disabled by default.
The 64-name, 256-KiB, container/depth/atom bounds are enforced before large JSON
allocation, including shared subgraphs. Unretained values are explained to the
model. This is an independent implementation tailored to this harness; persistent
workspaces themselves are established prior art, not a claim of academic novelty.

A full run of the original frozen solver and generated scoring cells, through
actual local competition REST and isolated tools, now demonstrates that two
separate toy sessions retain their own data/function dependencies across calls
and win. The external output writer is emulated; this does not test the real
Kaggle sidecar or the policy on hidden games.

Six fresh policy processes: control_1, data_1, data_2, control_2, control_3, data_3;
25 public games in identical SHA256 order, 5,400 seconds each, nine policy hours.
Pairs are (control_1,data_1), (control_2,data_2), (control_3,data_3). Same model,
serving settings and warm GPU are reused; a successful idle cache flush is
required before each arm and after the last arm. Every child checks the actual
imported agent/sandbox/data-module hashes and the actual feature flag/prompt.
Notebook hard cap 39,600 seconds (11 h), server cap41,400 seconds (11.5 h), startup
cap2,700 seconds; no concurrent new GPU job. Launch requires at least13 raw free
GPU hours, zero reservation, passing bound tests, no prior push claim and UTC
Nov1 before15:00. A lost response retains its claim and cannot be retried. This
is a separate newly authorized research experiment; the old mask launcher and
its expired conditions are unchanged.

Preregistered public screen: mean score difference >=3 points, fixed-seed20,000
game-cluster bootstrap95% lower bound >0, all three paired replicate means >0,
all six complete/matched and no namespace internal or feature-delivery errors.
No partial/unmatched result produces an uplift report. This conditional interval
does not cover full run/scheduling uncertainty, public tuning bias or private
task shift. Passing the screen does not authorize automatic merge or submission.

Record per-arm/per-game score, levels, wins, actions, recorded generated tokens,
Python exception classes, supported-name retention, drops, namespace failures
and actual imported-source hashes. Syntactic references to prior names are a
limited measurement: they do not prove an executed read or model adoption.
Separate recovered model-code errors, guard interruptions, budget timeouts and
program crashes. Any new production artifact still needs matching startup
qualification, precise remote-version audit and explicit user approval.

Additional primary references:
- https://arxiv.org/abs/2402.01030 (CodeAct, executable actions and self-debugging;
  this research adds bounded state continuity to our existing code tool).
- https://arxiv.org/abs/2402.12275 (WorldCoder, executable models revised from
  experience; finite observations do not establish unseen-rule correctness).
- https://arxiv.org/abs/2305.16291 (Voyager, retained executable skills and feedback;
  different environment/model, no transferable ARC3 score claim).

The known 27.20 source, accepted receipt/claim and startup qualification stay
byte-identical in the primary checkout; no new competition request is approved
or has been made. No model weights or large datasets were downloaded.


## Nov 1 20:27 research job accepted — no competition request

The independently implemented bounded data workspace passed **255 tests and
24 subtests, with1 skipped**, including original-pickle/generated-scoring/local
REST proof that two isolated toy sessions reuse their own data and functions.
These are correctness/transport checks, not a policy-score or real-sidecar proof.
A separate subsequent publication-control change does not alter this sealed
inference archive or experiment.

One new research push was accepted at **12:27:38.618693 UTC /20:27 China time**:
**bingdongni/arc3-data-workspace-research-20261101/1**. Official **RUNNING** at
12:28:23UTC. Canonical id, exact executable cells, input attachments, private/
offline settings, pinned image and GPU were pulled and verified. No competition
request was made. Pre-push raw GPU balance22.6264506h. The new job runs six
independent policy arms/25 public games/90min each, three comparisons per mode;
9h policy time, 11h hard cap. Expected completion is early Nov2 China time, not
a guaranteed scheduler finish time.

Notebook SHA256 **5e1553513d02d339b1ea4cadd6cd6341f08f072e8ff90ee5a1b79bb930ec11e0**;
source **deb4a8d9437b5435b13b957275b9b3ca2af6876dbc6e99fa7caffe18bf928727**;
execution cells **03a272ab318c1de30f6213f658061074c26afbe9570aca0798670be9a6c49942**;
controller **7e63ef85ff69c2ec18710625983266b212875be17c4dea4834cb73c940504689**.
Research checkout **D:\Kaggle\arc3-research-final-20261101**, sealed inference/
controller commit **97d6267**. Full preregistration and limitations are in
`docs/final-research-20261101.md`. Do not modify/rebuild the accepted experiment.

The predeclared public screen requires >=3 points mean improvement, positive
conditional95% game-cluster lower bound and all three pair means positive, with
complete matched evidence and zero internal namespace/feature-delivery errors.
It cannot certify private generalization or authorize submission. Prior mask
results remain inconclusive and masks are not merged.

The newly created **arc3** monitor now watches only this exact research job,
quiet on healthy unchanged states and stops after terminal audit. Read-back
confirmed the saved prompt. **arc3-2** retains Nov2 08:05China review and explicitly
forbids a competition request without a new user approval of the exact candidate.
No final request is approved. Preserve official27.20 and26.66 versions, both
accepted receipts, startup qualification and original canonical claim ledger.
Evidence pointer: `reports/data-research-pointer-20261101.json`.


## Nov 1 20:38 final publication controls and opportunity audit

A second full CPU regression after adding final publication protections passed
**275 tests,24 subtests;1 skipped**,95.97s. Thirteen warnings are recorded
(Windows Jupyter event-loop compatibility and the deliberately baseline-free
local REST toy setup). Evidence is in the independent checkout at
`reports/pytest-final-controls-20261101.txt` and `reports/final-controls-tests-20261101.json`.
The original prelaunch255-test output remains immutable. Comparison source
**deb4a8d9437b5435b13b957275b9b3ca2af6876dbc6e99fa7caffe18bf928727**,
controller and Notebook are unchanged; the earlier sealed build/test snapshot
can be checked at commit97d6267 rather than against later publication files.

`reviewed_publish.py` is the required final request entry point in the independent
checkout. No approval file exists or is approved now. It binds the user's explicit
reply to competition, UTCday, canonical Notebook id/version, Notebook/source/
metadata/manifest/executable-cell hashes, approval time and expiry. The final
UTC-day and competition deadline are enforced. Missing, changed, future/expired
approval or diagnostic artifacts block before a request. Approval is checked
again after remote verification and before claiming/sending. This does not infer
consent from the request to research, a schedule, silence or old authorization.

All final publishing worktrees must use the ORIGINAL canonical ledger
`D:\Kaggle\arc3-final-20261030\reports\submission-claims.sqlite`; the reviewed
entry point fails if it is absent or has unresolved claims, and passes it to the
publisher. It never creates an empty replacement ledger to evade a claim.
The publisher now isolates remote audit caches by canonical Notebook-id hash and
version, fixing the documented same-version/different-id collision without
erasing old evidence. Unit tests cover both protections, accepted-state
preservation and approval rejection before claim/API mutation.

The independent opportunity audit parsed actual raw Python-call JSON and anchored
result blocks in the four preselected transcripts (108/71/60/90 calls). All9
NameErrors refer to a name with a prior syntactic assignment on the SAME level,
one or two calls earlier (levels3–7). This strengthens the continuity hypothesis.
It does not prove that an assignment executed, its value was retainable, RESET
did not intervene, or that memory would improve the score. It is still one public
game across four runs, not a representative all-game error rate. Evidence:
`reports/data-workspace-opportunity-audit-20261101.json` in the research checkout.

Next: await the exact six-arm result. Do not change the running experiment,
merge its source/flag or request competition scoring on a point estimate. If a
new production candidate is selected after the evidence review, it still needs
a NEW matching cold-start diagnostic and bound qualification: the unchanged
27.20 startup proof cannot qualify source deb4a8d... or a different Notebook.
The existing qualification.py intentionally points at the old accepted diagnostic
and must not be made to pass a new candidate by copying or editing evidence.
Prepare and verify new evidence explicitly, then push only the proper production
Notebook and report the precise candidate/version for user approval. Nothing in
this workflow authorizes a formal request before that approval.


## Nov 1 final GPU reserve, candidate-specific startup tooling and expanded trace audit

The user's final request remains conditional on a NEW explicit approval of the
concrete qualified production id/version and hashes. Research, ordinary saves,
a schedule or silence do not supply that approval. No approval file was created.
The best official results remain57854828/27.20 and56886523/26.66. Today's allowance
was read from the official API as0. No additional GPU job, push or formal request
was made during this follow-up.

At13:41:23UTC the exact accepted data-comparison/1 was RUNNING. Raw allowance was
108000s, used30966s+939939700ns, reserved0s:21.39807224h available at that instant.
Zero timeReserved does NOT mean no GPU is running. From its recorded22.62645056h
pre-push balance and11.5h server cap, a conservative remainder is11.12645056h,
assuming no other account GPU usage. The latest follow-up reading and protected
artifact checks are in reports/final-gpu-reserve-audit-20261101.json in research.
Actual completion must be read; neither a wall-time estimate nor quota predicts
scheduler availability.

Added gpu_budget.py: integer nanosecond arithmetic; rejects malformed quota,
active/non-COMPLETE research, other reservations and deadline violations.
New startup validation requires >=11.5h free, reserving1.5h for its server cap
and retaining10h. Production publication requires >=10h. The10h floor budgets
9h evaluation plus1h publication margin conservatively; it does not assert that
hidden reruns consume weekly quota. If the research uses its full cap, the startup
threshold could be unmet: the tool must block, not silently lower the reserve.
The production session settings are unchanged; we did not shorten an ordinary
save timeout on the unproven assumption that it cannot affect the hidden rerun.

Added final_startup.py, a separate candidate-bound path; the old qualification.py
and old passed proofs are preserved. It derives the diagnostic directly from the
actual new release, keeping every production setup/runtime/source cell identical
except the explicitly bounded diagnostic run/output boundary. It checks actual
imported source hashes, two ToolAgent constructors, the data flag and prompt.
Before launch it recomputes the original six-arm analysis, requires its unchanged
screen, compares the local summary with the exact remote output, reads fresh
quota, and records an exclusive push claim. Server cap5400s; notebook hard cap3600s;
policy deadline2400s; last launch beforeNov2 18:00UTC to leave review time. Lost
responses cannot be retried. This diagnostic is never eligible for submission.
Qualification requires COMPLETE on its accepted exact version, exact remote
cells/metadata, a matching remotely downloaded small summary, valid timing,
readiness/actions and feature evidence. At most2MiB of a named summary is fetched;
weights, SQLite and bulk outputs are not downloaded. Qualification remains only
startup evidence; the actual Kaggle Parquet sidecar is NOT tested. No new release
or diagnostic packet was built or qualified in this follow-up.

Added budgeted_release_push.py for the later ordinary production save. It requires
a passed bound startup proof, no earlier push claim/receipt and the fresh10h
reserve gate, then calls publisher with submit=False. Final competition scoring
still exclusively uses reviewed_publish.py AFTER new explicit user approval.
An unchanged or ambiguous existing request must always be reconciled first.

The complete CPU regression passed316 tests and24 subtests,1 skipped,13 warnings
in86.74s. The skip is the old preserved-probe test not present in this worktree;
warnings are the Windows Jupyter selector fallback and deliberate baseline-free
toy REST games. Log: reports/pytest-final-budget-startup-20261101.txt, SHA256
bca3d48eb7460b506565faeef67c4f512522e0a9c0c463db5af1eda8903c529c.
Bindings: reports/final-budget-startup-tests-20261101.json. A subsequently added
standalone trace parser passed4 targeted tests in0.04s; these were not part of the
316-test run. All are CPU checks, not real-model/private-score evidence.

The read-only corpus audit now covers all33 already-downloaded selected public
transcripts:1476 Python calls and1476 matched result blocks,0 invalid raw-call
JSON blocks and0 unmatched calls/results. There are28 NameError results;19 have
an earlier syntactic binding,18 at the same known prompt level. Anchored textual
observed_action_effects fields total356. The corpus mixes versions, policies and
budgets and is not a random/all-game sample. Prompt levels may lag actions inside
a call; RESET may intervene. Definition syntax does not establish execution,
retainability or the counterfactual effect on score. No model code was executed.
Reproduce with audit_workspace_errors.py; file hashes and counts are recorded in
reports/workspace-error-corpus-20261101.json. The six-arm adoption gate is unchanged.

Further primary-source review:
- Memento3 https://arxiv.org/html/2610.11794v1 uses revisable rulebooks compiled
  into executable models, with replay checks. Its ARC3 result uses ClaudeOpus5
  extra-high on the public set. It explicitly notes that public completion cannot
  isolate architecture from model/effort; this does not predict our local-model
  or private performance.
- Tycho https://arxiv.org/html/2607.28287v1 retains separate evidence/program
  workspaces and makes modeling optional. Its limitations describe one stochastic
  run per configuration, public development exposure and latency/budget effects.
  This supports measuring decision quality and resource cost, not adopting a
  mandatory world-model loop solely because of published public scores.

Next: finish/audit the already accepted six arms. Only if the original screen
passes and the exact source is retained, build/test a separate production release,
then use final_startup.py prepare/launch/qualify with that release and fresh exact
remote evidence. Preserve pending qualification until actual PASS; never copy old
proof. If asynchronous startup outlasts the daily turn, arrange a quiet exact-version
follow-up so the final audit is not lost. Then budgeted_release_push.py performs the
ordinary save; pull exact version, present evidence/risks, and wait for user approval.
No new public/private improvement is claimed now. Source deb4a8d..., accepted
Notebook5e155351... and namespace controller7e63ef85... are unchanged. Later local
builder/test changes do not invalidate or rebuild the sealed97d6267 experiment.


## Nov 1 sparse-counter analyzer defect reproduced and corrected before results

A new offline-analysis defect was found while reviewing the actual sealed child.
Its collections.Counter increments namespace_internal_errors only on an error.
A zero read in the PASS predicate does not insert that key; dict(counts) therefore
omits it on healthy runs. The old analyzer required an explicit integer key and
would reject such a completed run as Missing feature counters. The regression
executes measured_init/measured_python extracted from the exact sealed CHILD;
it reproduced that failure before the parser was changed. This is an analysis
bug, not proof of the cause of the three historical formal zero scores.

The correction is narrowly bound to controller SHA256
7e63ef85ff69c2ec18710625983266b212875be17c4dea4834cb73c940504689: only that serializer's
omitted namespace_internal_errors becomes zero in an analysis copy, with explicit
counter_encoding=implicit_zero_from_sealed_sparse_counter. Raw summaries remain
unchanged. Unknown serializers, missing always-written counters, positive errors,
negative/null/bool/string/float counters still fail. No partial run is accepted.
The original mean>=3, positive conditional95% lower bound, all3 pairs positive,
6complete matched arms and zero internal errors remain unchanged.

The targeted regression passed63 tests. Evidence and before/after analyzer hashes:
reports/sparse-counter-parser-fix-20261101.json in the independent checkout.
No real experimental scores or partial outputs were inspected to make this fix.
The inference source, Notebook and experiment controller remain byte-identical;
no GPU push or competition request was made. The offline analyzer hash is now
f349eb1f6c266f631620867aea1a500820b1fb4956930b95a64184dad255e278.


Final CPU rerun after the sparse-counter repair: **328 tests and24 subtests passed,1 skipped,13 warnings**,86.34s, completed14:07:48UTC /22:07China. Log reports/pytest-final-ready-20261101.txt SHA256 d636bad8905c358eaded9387c37dea0821f34a039648a7b8a94602c8dfd72b88; all current validation-file hashes are in reports/final-readiness-tests-20261101.json (independent checkout). Source, sealed research Notebook/controller and all protected main receipts/qualification/ledger were checked unchanged. No candidate approval or real new startup qualification exists.


## Nov 2 terminal audit: data workspace screen failed; preserve scored fallbacks

Exact diagnostic `bingdongni/arc3-data-workspace-research-20261101/1` is
**COMPLETE**, first observed 2026-11-01 22:38:23 UTC / Nov 2 06:38 China.
Six arms genuinely completed with PASS, 25 distinct matched public games each;
all actual imported source hashes and final child-log counters match the sealed
source/summary. Exact-version pull again matches execution cells, attachments,
private/offline settings, image and GPU. Source `deb4a8d...`, Notebook `5e155351...`,
controller `7e63ef85...` and child `0d6693f...` remain unchanged. Seven successful
idle/cache flushes bracket the six arms, including the final flush at 21:53:15
server log time. Execution elapsed **33924.89s**.

The original prespecified adoption screen **FAILED**. Control mean **39.797029**,
data-workspace mean **36.809500**, difference **-2.987529**.
Conditional 95% game-cluster interval **[-10.716904, +3.809866]**.
All three paired score differences are negative. Across games, 12 improved,
11 worsened and 2 tied; median difference is zero. This does not establish a
private-score decrease or improvement, and three repeats do not cover full
run/scheduling variance. Do not adopt or issue a new startup qualification for
this prototype on the basis of this result. No screen threshold was changed.

| Arm | Mean public score | Levels | Wins | Actions | Non-RESET | Recorded tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control_1 | 38.764314 | 92/183 | 5 | 3886 | 3874 | 3167089 |
| data_1 | 38.526487 | 91/183 | 5 | 3613 | 3605 | 3178351 |
| data_2 | 33.958849 | 84/183 | 5 | 3507 | 3497 | 3219769 |
| control_2 | 41.486112 | 90/183 | 6 | 3447 | 3439 | 3043292 |
| control_3 | 39.140662 | 94/183 | 4 | 4107 | 4094 | 3241647 |
| data_3 | 37.943164 | 86/183 | 5 | 3420 | 3408 | 3150823 |

| Pair (data minus control) | Score difference | Levels | Wins | Actions | Recorded tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| control_1 / data_1 | -0.237827 | -1 | +0 | -273 | +11262 |
| control_2 / data_2 | -7.527263 | -6 | -1 | +60 | +176477 |
| control_3 / data_3 | -1.197498 | -8 | +1 | -687 | -90824 |

Totals over the three runs: control276/549 levels,15 wins,11440 actions and
9452028 recorded tokens; data261/549 levels,15 wins,10540 actions and9548943
recorded tokens. Equal wall budgets did not mean equal actions or model work.

Delivery was real but did not demonstrate benefit: data arms produced5100
workspace payloads across5123 Python calls,4832 calls retained names and4011
calls syntactically referenced prior names. Controls had0 payloads across5175
calls. Feature flag/prompt mismatches and internal namespace errors were0 in
all arms. The sealed sparse Counter omits the internal-error key at zero;
the corrected analyzer explicitly records `implicit_zero_from_sealed_sparse_counter`
without changing the raw summary. NameErrors were105 control versus91 data;
this observational reduction is not a causal explanation of score differences.
Data reported3512 dropped values. The listed reason details cover3340:1427
namespace-size limit,702 name-count limit,932 unsupported type,246 boundary
clears,21 container-size limits and12 no-valid-final-payload clears. Only the
first12 rejected values per call are listed in source, so reason totals are
not the full dropped_count. These bounds/clears are not internal serializer errors.

Errors are separated in the audit: returned Python error labels excluding
protection/unclassified were351 control /336 data; protection interruptions
were70/63, unclassified errors28/35. The six full child logs have51 anchored
analyzer timeout/yield lines (8,5,10,10,9,9 in execution order), no traceback
markers, and final PASS records. Their final game states are120 cancelled and
30 won under the finite policy budget. A timeout/yield is not a process crash;
individual unclassified/timeout causes are not invented. Server log contains
two startup health503 responses before the first flush, four nonfatal
sitecustomize missing-wrapt messages, four late-kernel-load memory warnings,
and orderly SIGTERM shutdown; no actual OOM/CUDA-exception marker was found.
Cold/shared code-cache effects can remain despite request/cache flushing.

Downloaded only the60KB summary,12.6MB serve.log, six~28KB child logs and six
bounded prefixes from the preselected SHA256-first game `re86-8af5384d`.
The first full transcript exceeded the2MiB bound and was not saved; exact HTTP
206 prefixes of at most256KiB per arm were saved, ending on complete UTF-8 lines.
Total retained outputs14,398,776 bytes. No weights, SQLite, full bulk output or
large dataset was downloaded. Failure and hard-stop files are absent in the
exact output inventory. Prefix counts of anchored `^observed_action_effects:`
are7,6,6,6,5,5 (35 total), in execution order. Data prefixes each show8 `Data
workspace:` prompt sections and6 retained-name feedback lines; controls show0.
These are prefix-only counts, not full-run totals; prompt delivery/syntactic
references do not establish actual executed reads or model belief adoption.

Official raw GPU quota at22:39:08UTC /06:39China: allowed108000s,
used60483s+689000000ns, reserved0, available **13.1989753h**. Account usage rose
9.4274753h since pre-push; this is an account-level observation, not isolated
per-job billing. Preserve the10h production floor and11.5h fresh-startup floor;
any later launch needs a fresh check. The failed adoption screen blocks this
prototype regardless of available GPU. No additional GPU, merge, production
push, competition request, approval file or qualification was created.

Formal public best remains27.20 (57854828, `arc3-recovery-20261031/1`), with26.66
fallback (56886523, `arc3-e-slip/1`). All protected main receipts, startup proof
and submission ledger were hash-checked unchanged. This diagnostic must never
be submitted or selected. No real Kaggle sidecar/Parquet or private result was
tested here. Historical zero-score hidden-rerun causes remain unproven.

Evidence in the independent checkout:
- `reports/data-comparison-analysis-20261102.json`: exact predefined analysis;
- `reports/data-comparison-terminal-audit-20261102.json`: full counters, errors,
  feedback samples, source/receipt protection and resource audit;
- `reports/data-comparison-terminal-version-audit-20261102.json` and
  `reports/data-comparison-remote-v1-terminal`: exact remote version;
- `reports/data-comparison-download-audit-20261102.json`, output inventory and
  terminal-gpu-quota report: provenance, bounded download and raw resource data.
Summary SHA256 `43fa13ddfeac8a41c8c464791fc90c694fcb878ce2a35f5effb4240a20f264b6`;
analyzer SHA256 `f349eb1f6c266f631620867aea1a500820b1fb4956930b95a64184dad255e278`.
No production or experiment source changed during this audit, so the existing
328-test/24-subtest CPU evidence was not needlessly rerun.

Next: stop/delete the completed `arc3` result monitor after notifying the user;
retain `arc3-2` for Nov2 08:05 China final research/qualification and final-choice
review. There is currently no new evidence-supported release from this prototype.
Any different candidate requires its own evidence, current artifact validation
and fresh startup qualification. Before the last formal request, present the
exact candidate/evidence/risks and obtain new explicit user consent through the
reviewed publisher; the failed prototype is not a reason to bypass any gate.

Monitor closure confirmed by automation_update at 2026-11-01T22:46:34.980998+00:00: `arc3` was deleted. `arc3-2` remains ACTIVE for Nov2 08:05 China; its schedule and prompt were preserved.

# Research record — October 30, 2026

## Attribution and what remains unknown

The downloaded October 29 public leaderboard places Yi-Chia Chen @ Fields
Model first at 75.56 and Tufa Labs second at 70.02. Those implementations
are undisclosed in the public artifacts checked. Public notebooks linked
to team members establish prior work, not the solver behind their current
score. Current public medal cutoffs cannot predict private standings.

Tufa's original Duck publication describes a Python tool loop, multimodal
observations, context eviction and efficient local inference. Franzen's
Milestone 2 release extends the serving and adaptive scheduling stack.
The present candidate preserves that model/serving/scheduler combination;
switching models without an affordable controlled comparison would add
unmeasured variance. Primary references:

- https://tufalabs.ai/research/duck-harness/
- https://github.com/Tufalabs/duck-harness
- https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md
- https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801

## New primary evidence checked in this continuation

Liu et al., *How Humans Learn Unfamiliar Worlds: A Think-Aloud Dataset on
ARC-AGI-3*, arXiv 2610.34523, submitted October 25. The paper records 144
human trajectories from 64 participants on 25 public games, alongside 250
LLM-agent trajectories. It annotates mechanism recognition, action purposes,
errors and recovery, including belief revision and replanning. It does not
establish private-game results. Design inference: retain the observations
behind interpretations so later evidence can correct them. The candidate
does not embed human answers or game-specific private mechanics. This is
a corrected attribution; the earlier draft incorrectly described a
different failure-analysis experiment under this identifier.

- https://arxiv.org/abs/2610.34523
- https://arxiv.org/html/2610.34523v1

Sergei Makarov's public research log (updated October 16) emphasizes context
retention, serving throughput, configuration interactions and run noise.
It also reports observations about unnamed competitors training their own
models; without attributable artifacts that remains a report, not verified
identification of any top team's method. Its speculative rescoring of
selected levels is not used as a performance estimate here.

- https://makaroff.ai/

Rodionov's controlled public-set harness ablation (revised August 27)
compares textual and executable models, simplification, and exact replay
verification. Requiring executable hypotheses is not universally beneficial;
verification can help but consumes more resources. The paper explicitly
does not establish held-out generalization. This is the verified source for
the executable-model tradeoff, rather than the October 25 dataset paper.

Additional previously checked primary work:

- Official benchmark: https://arxiv.org/abs/2603.24621
- Harness ablations: https://arxiv.org/abs/2607.15439
- Tycho: https://arxiv.org/abs/2607.28287

## October 30 research update

Lehmann and Vahdati's controlled harness-evolution study (arXiv
2610.30499, October 21) evaluates 27 coding-agent lineages after two
revisions. Mean held-out RHAE improved by 2.80 points, with a 95% interval
from -1.44 to 7.35; development gains overstated held-out gains, and lower
inference cost sometimes reduced task performance. This supports freezing
the present scored candidate rather than making unmeasured last-minute
scheduler or model changes. It does not identify the methods of any Kaggle
leader.

Liu et al.'s October 25 think-aloud dataset (arXiv 2610.34523) contains 144
human trajectories from 64 participants across 25 public games and 250 LLM
trajectories. Successful human trajectories more often used qualitative
representations than successful LLM trajectories (50.0% versus 14.3% in the
paper's annotation). The observed association suggests a research direction
around compact mechanism-level abstractions, hypothesis testing, and belief
revision; it is not causal evidence or a private-set score estimate. The
current candidate retains bounded observations and labeled interpretations,
but does not claim to implement the full human strategy.

Wu's Kepler report (arXiv 2610.00834, September 30) describes executable
world-model hypotheses checked against past transitions and conditional
predictions. It reports 100.00 RHAE on the 25 public games under a frozen
Claude Opus 5 configuration. That is a result on the public subset with a
different model and resource profile, not evidence about Fields Model,
Tufa Labs, or any team's private competition score. Its source-leakage and
planner-repair failure cases also reinforce independent artifact and
behavioral verification.

- https://arxiv.org/abs/2610.30499
- https://arxiv.org/abs/2610.34523
- https://arxiv.org/abs/2610.00834

## Selection discipline

The archived four-pass public-game v3 mean is 47.7152, historical control
46.4932. These are not matched-seed comparisons; the game-paired interval
crosses zero. Offline replay can measure retention coverage and failure
patterns but cannot estimate what a new model policy would have scored.
No medal prediction or score uplift is assigned to the new episode module.

Keep the prior best submitted versions. Bind source, generated notebook,
remote committed version and submission ID before interpreting a result.
The ordinary commit's placeholder output is not a scored-rerun trace.

## October 31 recovery and independent feature research

The zero-result investigation and current exact diagnostic are documented in
[recovery-20261031.md](recovery-20261031.md). Current evidence supports repairing
startup admission/liveness and gateway-file ownership; it does not establish
the actual hidden-rerun failure of submission 57825216.

Re-read primary abstracts for
[WorldCoder](https://arxiv.org/abs/2402.12275),
[Executable World Models](https://arxiv.org/abs/2605.05138),
[Kepler](https://arxiv.org/abs/2610.00834), and
[Slot Attention](https://arxiv.org/abs/2006.15055).
WorldCoder and the ARC3 world-model papers motivate checking representations
against observations. Slot Attention motivates compositional representations,
but does not establish that monochrome connected components are physical
objects. Kepler's high public result uses another model/resource profile and
documents information-leakage/verification failures. None supplies a Kaggle
private-score estimate for this implementation.

The new independent prototype therefore adds only exactly checked mask
correspondences, without requiring a simulator or promoting them to causal
rules. It leaves repeated masks ambiguous and is equivariant under tested
color/geometric changes. Read-only replay found extra pattern evidence on
6,704 of 18,463 historical nonterminal transitions, across 23 of 25 public
games. These descriptive counts do not estimate counterfactual policy gains.
The prototype remains outside the shipped source pending real-model evaluation.
The optional model verifier remains off; no adoption was observed in the prior
short test, and a mandatory simulator would add unmeasured token/runtime cost.

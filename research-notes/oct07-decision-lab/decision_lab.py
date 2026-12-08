"""Exact finite-model counterexamples; not an ARC agent or generalization benchmark."""
from __future__ import annotations

import json
import math
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def query_value(prior, before, likelihood, after, cost=F(0)):
    """Value of one query followed by an optimal decision in the given model.

    after[theta][outcome][action] includes query-induced state changes. This
    calculation assumes correct finite hypotheses, likelihoods and utilities.
    """
    n = len(prior)
    if n == 0 or len(before) != n or len(likelihood) != n or len(after) != n:
        raise ValueError("hypothesis dimensions differ")
    m, k = len(likelihood[0]), len(before[0])
    if m == 0 or k == 0 or sum(prior) != 1 or any(p < 0 for p in prior) or cost < 0:
        raise ValueError("invalid prior, dimensions or cost")
    if any(len(u) != k for u in before) or any(len(row) != m or sum(row) != 1 or any(x < 0 for x in row) for row in likelihood):
        raise ValueError("invalid utility or likelihood dimensions")
    if any(len(row) != m or any(len(u) != k for u in row) for row in after):
        raise ValueError("invalid post-query utility dimensions")
    if any(not math.isfinite(float(x)) for row in before for x in row):
        raise ValueError("nonfinite pre-query utilities")
    if any(not math.isfinite(float(x)) for row in after for u in row for x in u):
        raise ValueError("nonfinite post-query utilities")
    base = max(sum(prior[t] * before[t][a] for t in range(n)) for a in range(k))
    following = sum(max(sum(prior[t] * likelihood[t][y] * after[t][y][a] for t in range(n))
                        for a in range(k)) for y in range(m))
    return following - base - cost


def predictive_entropy(prior, likelihood):
    probs = [sum(p * row[y] for p, row in zip(prior, likelihood)) for y in range(len(likelihood[0]))]
    return -sum(float(p) * math.log2(float(p)) for p in probs if p > 0)


def counterexamples() -> dict:
    # Each hypothesis is (correct goal direction, unrelated indicator bit).
    hypotheses = [(0, 0), (0, 1), (1, 0), (1, 1)]
    prior = [F(45, 100), F(45, 100), F(5, 100), F(5, 100)]
    utility = [[F(int(action == goal)) for action in range(2)] for goal, _ in hypotheses]
    irrelevant = [[F(int(y == bit)) for y in range(2)] for _, bit in hypotheses]
    decisive = [[F(int(y == goal)) for y in range(2)] for goal, _ in hypotheses]
    passive_after = [[list(row), list(row)] for row in utility]
    destructive_after = [[[u / 2 for u in row], [u / 2 for u in row]] for row in utility]
    irrelevant_value = query_value(prior, utility, irrelevant, passive_after, F(2, 100))
    decisive_value = query_value(prior, utility, decisive, passive_after, F(2, 100))
    destructive_value = query_value(prior, utility, decisive, destructive_after, F(2, 100))
    retrieval_value = query_value(prior, utility, decisive, passive_after, F(5, 1000))
    assert irrelevant_value == F(-2, 100)
    assert decisive_value == F(8, 100)
    assert destructive_value == F(-42, 100)
    assert retrieval_value == F(95, 1000)
    assert predictive_entropy(prior, irrelevant) > predictive_entropy(prior, decisive)

    # Settled pixels do not reveal an internal counter. Repeating WAIT can win.
    frames = [[0] * 4 for _ in range(3)]
    statuses = ["RUNNING", "RUNNING", "WIN"]
    assert frames[0] == frames[1] == frames[2] and statuses[-1] == "WIN"
    animation_left = [[0, 0], [1, 0], [0, 0]]
    animation_right = [[0, 0], [0, 1], [0, 0]]
    assert animation_left[-1] == animation_right[-1] and animation_left != animation_right

    # No supported candidate predicts the newly observed outcome.
    predicted = [{"unchanged"}, {"unchanged"}]
    observed = "delayed_goal_change"
    surviving = [i for i, outcomes in enumerate(predicted) if observed in outcomes]
    assert surviving == []

    true_completion_times = [10000, 20000, 60000, 80000]
    stopped_at = 50000
    censored = sum(t > stopped_at for t in true_completion_times)
    assert censored == 2
    return {
        "scope": "Hand-constructed exact counterexamples, no trained model, no official ARC games, no hidden generalization evidence.",
        "value_counterexample": {
            "irrelevant_entropy_bits": predictive_entropy(prior, irrelevant),
            "decisive_entropy_bits": predictive_entropy(prior, decisive),
            "irrelevant_query_value": str(irrelevant_value),
            "decisive_query_value": str(decisive_value),
            "destructive_decisive_query_value": str(destructive_value),
            "stored_evidence_retrieval_value_under_assumed_cost": str(retrieval_value),
            "conclusion": "Higher information can have lower decision value; state-changing probes and retrieval have different costs."},
        "observation_aliasing": {"same_settled_pixels_three_turns": True, "last_status": statuses[-1],
                                 "animation_distinguishes_equal_settled_boards": True,
                                 "conclusion": "Pixel equality and an observed no-op do not certify hidden-state equality or future no-ops."},
        "model_misspecification": {"surviving_candidates": surviving,
                                  "required_response": "Retain the contradictory observation and reopen the hypothesis class."},
        "censoring_counterexample": {"stopped_at_tokens": stopped_at, "censored_fraction": censored / len(true_completion_times),
                                    "eventual_completion_fraction_in_constructed_population": 1,
                                    "conclusion": "The censored survival tail is not an identified never-solves fraction."},
    }


def main():
    result = counterexamples()
    target = ROOT / "decision_counterexamples.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

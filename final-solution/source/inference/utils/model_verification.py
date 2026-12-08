"""Bounded falsification of compact predictions on observed transitions.

Embedded verbatim in the isolated runner. This checks an agent's chosen
abstraction, without requiring a pixel-perfect simulator or accessing a game.
Passing checks never certifies a hypothesis about unobserved or hidden state.
"""
import copy
import json


def _mv_feature(value):
    if value is None or value == {} or value == [] or value == ():
        raise ValueError("Return a nonempty, JSON-compatible feature, not None")
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(encoded) > 16384:
        raise ValueError("Feature exceeds 16384 characters; project to compact game properties")
    return encoded


def _mv_select(transitions, limit, level):
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 128:
        raise ValueError("limit must be an integer in 1..128")
    if level is not None and (isinstance(level, bool) or not isinstance(level, int) or level < 1):
        raise ValueError("level must be None or a positive integer")
    groups = {}
    eligible = 0
    for item in transitions:
        before, after = item.before_frame, item.after_frame
        action = str(item.action or "").strip()
        result = item.result or {}
        if (before is None or after is None or not action or action.upper() == "RESET"
                or result.get("executed") is False or result.get("automatic")
                or (level is not None and before.level != level)):
            continue
        eligible += 1
        key = (before.level, action)
        groups.setdefault(key, []).append(item)
    # Round-robin across action/level groups. Within each, alternate oldest and
    # newest examples, rather than allowing a long repetitive tail to dominate.
    queues = []
    for items in groups.values():
        ordered = []
        left, right = 0, len(items) - 1
        while left <= right:
            ordered.append(items[left])
            if left != right:
                ordered.append(items[right])
            left += 1
            right -= 1
        queues.append(iter(ordered))
    selected = []
    while queues and len(selected) < limit:
        remaining = []
        for queue in queues:
            item = next(queue, None)
            if item is not None:
                selected.append(item)
                remaining.append(queue)
                if len(selected) == limit:
                    break
        queues = remaining
    return selected, eligible


def verify_observed_model(transitions, predict, observe, *, limit=24, level=None):
    """Compare predict(before_frame, action_string) with observe(after_frame).

    Inputs to callbacks are independent copies. Output is a diagnostic, never
    an action permission, a probability, or evidence about held-out levels.
    """
    if not callable(predict) or not callable(observe):
        raise TypeError("predict and observe must be callable")
    selected, eligible = _mv_select(transitions, limit, level)
    matched = 0
    counterexamples = []
    observations = set()
    for item in selected:
        record = {"level": item.before_frame.level, "before_step": item.before_frame.step,
                  "after_step": item.after_frame.step, "action": item.action}
        try:
            # Predict first: the actual outcome is never passed to predict.
            expected = _mv_feature(predict(copy.deepcopy(item.before_frame), item.action))
            actual = _mv_feature(observe(copy.deepcopy(item.after_frame)))
            observations.add(actual)
            if expected == actual:
                matched += 1
                continue
            record.update(expected=expected[:1000], observed=actual[:1000])
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"[:1000]
        if len(counterexamples) < 5:
            counterexamples.append(record)
    checked = len(selected)
    return {
        "status": ("insufficient_evidence" if not checked else
                   "counterexamples_found" if matched != checked else "consistent_on_checked_transitions"),
        "eligible": eligible,
        "checked": checked,
        "matched": matched,
        "failed": checked - matched,
        "sampled": checked < eligible,
        "distinct_observed_features": len(observations),
        "counterexamples": counterexamples,
        "scope": "Observed transitions only; consistency is not proof of the rule or its generalization. "
                 "Constant features and hidden-state ambiguity require further discriminating observations.",
    }

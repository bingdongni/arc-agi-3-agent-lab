"""Tests for Experiment 12: execute the certified path as one batch.

Measured motivation: the e-full trace shows 4.01 primitive actions per acting
request and `batch_size == 1` on all 3,739 actions, while the leaderboard
arithmetic implies roughly 15 actions per request. The harness itself caps the
conversion rate -- `archive_plan_lines` ends with

    "do not dump this path into the env as a batch"

for a path produced by `CertifiedArchive.from_trace`, i.e. one whose every step
was already observed to work from the current controllable signature.

These tests pin both directions, because the safety argument depends on keeping
the guard clauses:
  * default stays byte-identical (the instruction to not batch survives);
  * enabled asks for one `action([...])` and names the action count;
  * the "if the board is UNKNOWN, ignore and experiment" escape hatch survives
    in BOTH modes;
  * the knob is reachable through the pickled GovernorConfig.

Run with:
    bash _wsl_test.sh test_plan_batch_execution.py
"""
from __future__ import annotations

import os

from inference.agent.governor import Governor, GovernorConfig

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


PLAN = [{"action": "UP"}, {"action": "UP"}, {"action": "RIGHT"}]


def _governor_with_plan(**overrides) -> Governor:
    """A governor whose certified-plan lookup is stubbed.

    `certified_return_plan` needs a populated transition tracker and a real grid;
    the directive branch is what this experiment changes, so that is what is
    pinned here.
    """

    gov = Governor(GovernorConfig(**overrides))
    gov.reset()
    gov._last_frame_grid = [[1]]
    gov.certified_return_plan = lambda valid_actions, grid: list(PLAN)  # type: ignore[assignment]
    return gov


def test_default_keeps_the_existing_instruction() -> None:
    gov = _governor_with_plan()
    check("default is off", gov.config.execute_plan_batch is False)
    lines = gov.archive_plan_lines(["UP", "RIGHT"])
    text = " ".join(lines)
    check("path still injected", bool(lines))
    check("default still forbids batching", "do not dump" in text)
    check("not counted", gov.counters.get("execute_plan_batch_directives", 0) == 0)


def test_enabled_asks_for_one_batch() -> None:
    gov = _governor_with_plan(execute_plan_batch=True)
    lines = gov.archive_plan_lines(["UP", "RIGHT"])
    text = " ".join(lines)
    check("directive emitted", bool(lines))
    check("asks for a single action([...]) call",
          "single `action([...])` call" in text)
    check("names the action count", "3 actions" in text)
    check("no longer forbids batching", "do not dump" not in text)
    check("explains the halt safety net",
          "stops the batch automatically" in text)
    check("counted", gov.counters.get("execute_plan_batch_directives") == 1)


def test_unknown_board_escape_hatch_survives_in_both_modes() -> None:
    """The guard that stops the agent blindly replaying a stale path."""

    for enabled in (False, True):
        gov = _governor_with_plan(execute_plan_batch=enabled)
        text = " ".join(gov.archive_plan_lines(["UP", "RIGHT"]))
        check(f"UNKNOWN guard present (execute_plan_batch={enabled})",
              "UNKNOWN" in text and "experiment" in text)


def test_empty_plan_emits_nothing_in_both_modes() -> None:
    for enabled in (False, True):
        gov = _governor_with_plan(execute_plan_batch=enabled)
        gov.certified_return_plan = lambda va, g: []  # type: ignore[assignment]
        check(f"no plan -> no directive (execute_plan_batch={enabled})",
              gov.archive_plan_lines(["UP"]) == [])


def test_archive_plan_off_is_silent() -> None:
    """GovernorConfig is frozen, so the flag is set at construction."""

    gov = _governor_with_plan(execute_plan_batch=True, archive_plan=False)
    check("archive plan off -> silent", gov.archive_plan_lines(["UP"]) == [])
    check("nothing counted",
          gov.counters.get("execute_plan_batch_directives", 0) == 0)


def test_env_knob_is_reachable() -> None:
    """GovernorConfig travels via the pickle, so from_env is the delivery path."""

    os.environ["ARC3_GOV_EXECUTE_PLAN_BATCH"] = "1"
    try:
        check("env value read", GovernorConfig.from_env().execute_plan_batch is True)
    finally:
        del os.environ["ARC3_GOV_EXECUTE_PLAN_BATCH"]

    check("defaults to off when unset",
          GovernorConfig.from_env().execute_plan_batch is False)


def test_world_model_path_gets_the_same_treatment() -> None:
    """Experiment 12 originally missed this path.

    `world_model_lines` carried the identical "do not dump as a batch" wording,
    even though its plan comes from a host BFS inside a residual-certified
    `step_fn` -- i.e. from a model the host has already replayed successfully.
    """

    from inference.agent.world_model_host import FitReport

    certified = FitReport(n=10, full_match=10, ctrl_match=10, leak_steps=0, phi1=True)
    plan = [{"action": "UP"}, {"action": "UP"}]

    for enabled in (False, True):
        gov = _governor_with_plan(execute_plan_batch=enabled)
        gov._last_frame_grid = [[1]]
        gov._world_model_refresh = lambda names, grid: (certified, list(plan))  # type: ignore[assignment]
        text = " ".join(gov.world_model_lines(["UP"]))
        if enabled:
            check("model path asks for one batch", "one `action([...])` call" in text)
            check("model path names the count", "2 actions" in text)
            check("model path no longer forbids batching", "do not dump" not in text)
        else:
            check("model path default still forbids batching", "do not dump" in text)


def test_selective_foresight_gates_on_certification() -> None:
    """WorldEvolver's selective foresight: an uncertified model injects no plan.

    This invariant predates this project's use of the term -- `_world_model_refresh`
    returns no plan unless `report.phi1` -- but it was never pinned by a test, and
    it is precisely what stops a low-confidence prediction from steering the agent.
    """

    from inference.agent.world_model_host import FitReport

    rejected = FitReport(n=10, full_match=4, ctrl_match=5, leak_steps=3, phi1=False)
    gov = _governor_with_plan(execute_plan_batch=True)
    gov._last_frame_grid = [[1]]
    gov._world_model_refresh = lambda names, grid: (rejected, [])  # type: ignore[assignment]
    text = " ".join(gov.world_model_lines(["UP"]))
    check("uncertified model injects no path", "CERTIFIED MODEL PATH" not in text)
    check("the rejection is still reported to the agent", "REJECTED" in text)

    certified = FitReport(n=10, full_match=10, ctrl_match=10, leak_steps=0, phi1=True)
    gov._world_model_refresh = lambda names, grid: (certified, [{"action": "UP"}])  # type: ignore[assignment]
    text = " ".join(gov.world_model_lines(["UP"]))
    check("certified model injects a path", "CERTIFIED MODEL PATH" in text)

    gov._world_model_refresh = lambda names, grid: (None, [])  # type: ignore[assignment]
    check("no fit -> no lines at all", gov.world_model_lines(["UP"]) == [])


if __name__ == "__main__":
    test_default_keeps_the_existing_instruction()
    test_enabled_asks_for_one_batch()
    test_unknown_board_escape_hatch_survives_in_both_modes()
    test_empty_plan_emits_nothing_in_both_modes()
    test_archive_plan_off_is_silent()
    test_env_knob_is_reachable()
    test_world_model_path_gets_the_same_treatment()
    test_selective_foresight_gates_on_certification()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all plan-batch-execution checks passed")

"""Prompt/knob wiring invariants.

Both failures pinned here are of the same species, and this project has hit it
repeatedly: something is implemented and tested, and the run still does not get
it -- because the *prompt* never advertised it, or because the prompt says the
opposite of what the harness is doing.

1. Experiment 16 exposes `log` in the sandbox. An unadvertised API is dead code:
   the model has no reason to call it, so the log would sit unused while the
   agent re-derives facts it could have read for free.

2. Experiment 12 (`ARC3_GOV_EXECUTE_PLAN_BATCH`) tells the Governor to hand the
   agent a certified plan to run in one batch. The base system prompt used to
   say, unconditionally, "do not dump that plan into the environment as a batch"
   -- so on exactly the runs that enabled the lever, the prompt cancelled it.

3. The addendum is a `.format()` template, so an unsubstituted placeholder would
   ship a literal `{plan_execution_line}` to the model.

Run with:
    bash _wsl_test.sh test_prompt_wiring.py
"""
from __future__ import annotations

from inference.agent import tool_agent as ta

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _prompt(**kwargs) -> str:
    base = {"tool_output_tokens": 1024, "workspace_enabled": True}
    base.update(kwargs)
    return ta._build_system_prompt(**base)


def test_event_log_is_advertised_when_available() -> None:
    with_log = _prompt(event_log_enabled=True)
    without = _prompt(event_log_enabled=False)
    check("log is described when the sandbox exposes it", "`log.search(" in with_log)
    check("log.get is described", "log.get(seq)" in with_log)
    check("the stub-id story is explained", "seq` id" in with_log or "`seq` id" in with_log)
    check(
        "the reason is stated (reads are free, actions are charged)",
        "Reading the log is FREE" in with_log,
    )
    check("log is absent from the prompt when disabled", "log.search" not in without)


def test_prompt_never_contradicts_the_governor() -> None:
    """The whole point: one flag, and the prompt agrees with what the host does."""
    batching = _prompt(execute_plan_batch=True)
    conservative = _prompt(execute_plan_batch=False)

    check(
        "batch mode tells the agent to execute a certified plan in one call",
        "ONE `action([...])`" in batching,
    )
    check(
        "batch mode does NOT also forbid batching",
        "do not dump that plan" not in batching,
    )
    check(
        "conservative mode keeps the one-at-a-time wording",
        "do not dump that plan" in conservative,
    )
    check(
        "conservative mode does not claim batching",
        "ONE `action([...])`" not in conservative,
    )
    check(
        "the safety net is explained where batching is requested",
        "halts the batch" in batching,
    )


def test_template_is_fully_substituted() -> None:
    for flag in (True, False):
        text = _prompt(execute_plan_batch=flag)
        check(
            f"no unsubstituted placeholder (batch={flag})",
            "{plan_execution_line}" not in text and "{tool_output_tokens}" not in text,
        )


def test_workspace_off_means_no_plan_wording_at_all() -> None:
    """Without the workspace there is no step_fn, so no plan-execution clause either."""
    text = _prompt(workspace_enabled=False, execute_plan_batch=True)
    check("no workspace addendum when disabled", "certify({" not in text)
    check("and no leftover plan clause", "certified plan" not in text)


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n--- {name} ---")
            fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): " + ", ".join(FAILURES))
        return 1
    print("all prompt-wiring assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

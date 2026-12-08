"""Tests for Experiment 18 (CPU stall fallback) and the guarded serving arm.

Two mechanisms, one shared risk: both are the kind of change that can look done
while doing nothing. A fallback that never fires is dead code; an arm that
selects NVFP4 weights without its runtime silently serves the wrong stack and
produces numbers nobody can attribute. So the tests pin "it actually fires" and
"it refuses to half-run", not just "the switch exists".

CPU fallback motivation. Actions are charged and the penalty is quadratic, so a
level searched to 100x the human cost scores ~0 -- an exhaustive solver must
never be the primary path (a standalone Occam run measured 0.0015). But a level
already scoring exactly 0 cannot be made worse, and completing it raises the
game's depth ceiling and unlocks the next level, whose weight is k. Depth is the
measured wall (+8.0 across the 25 public games versus +0.92 for perfect
efficiency). The LB-9 entry's own fork names this as its next step.

Run with:
    bash _wsl_test.sh test_cpu_fallback.py
"""
from __future__ import annotations

import inspect
import types

from inference.agent.governor import Governor, GovernorConfig
from inference.framework import kaggle as k

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _gov(*, enabled: bool = True, actions: int = 100, min_actions: int = 60,
         stalled: bool = True) -> Governor:
    gov = Governor(GovernorConfig(
        cpu_fallback=enabled, cpu_fallback_min_actions=min_actions,
    ))
    fake = types.SimpleNamespace(
        actions=actions,
        tried_actions=set(),
        no_change_actions=set(),
        tracker=types.SimpleNamespace(steps=lambda: [0] * actions),
    )
    gov._stats = lambda: fake                                  # noqa: SLF001
    gov.progress_stalled = lambda: stalled                     # noqa: SLF001
    gov.novelty_stalled = lambda: False                        # noqa: SLF001
    gov.wants_blind_directive = lambda: False                  # noqa: SLF001
    return gov


# ────────────────────────────────────────────────────── CPU fallback


def test_fallback_is_off_by_default() -> None:
    gov = _gov(enabled=False)
    check("disabled -> never wants it", gov.wants_cpu_fallback() is False)


def test_fallback_needs_a_genuine_stall() -> None:
    """A level the model is still cracking must not have its budget spent."""
    check("not stalled -> no", _gov(stalled=False).wants_cpu_fallback() is False)
    check("too few actions -> no", _gov(actions=10).wants_cpu_fallback() is False)
    check("at the threshold, stalled -> yes", _gov(actions=60).wants_cpu_fallback() is True)


def test_fallback_fires_at_most_once_per_level() -> None:
    gov = _gov()
    check("fires once", gov.wants_cpu_fallback() is True)
    gov.note_cpu_fallback(12, level_completed=False)
    check("never twice on the same level", gov.wants_cpu_fallback() is False)
    check("run counted", gov.counters.get("cpu_fallback_runs") == 1)
    check("actions counted", gov.counters.get("cpu_fallback_actions") == 12)
    gov._level = gov._level + 1                                # noqa: SLF001
    check("a new level re-arms it", gov.wants_cpu_fallback() is True)


def test_fallback_records_a_success() -> None:
    gov = _gov()
    gov.note_cpu_fallback(7, level_completed=True)
    check("success counted", gov.counters.get("cpu_fallback_level_completed") == 1)
    check("an event was emitted", any(e.get("kind") == "cpu_fallback" for e in gov.events))


def test_fallback_is_wired_into_the_turn() -> None:
    """A fallback nothing calls is dead code -- this project has hit that twice."""
    from inference.agent import tool_agent as ta

    check(
        "the turn calls the fallback",
        "_cpu_stall_fallback(" in inspect.getsource(ta.ToolAgent.analyze),
        "not wired -> the mechanism would never run",
    )
    src = inspect.getsource(ta.ToolAgent._cpu_stall_fallback)   # noqa: SLF001
    check("it is bounded by an action budget", "budget" in src)
    check("it checks for a repeated board", "seen_boards" in src)
    check("it stops on game over", "bailed" in src)


# ───────────────────────────────────────────────── serving arm guard


def test_fp8_arm_is_clean() -> None:
    for arm in ("", "fp8"):
        k.model_arm = lambda a=arm: a                        # noqa: SLF001
        check(f"arm {arm!r} passes", k.check_model_arm() == [])


def test_nvfp4_arm_is_refused_without_acknowledgement() -> None:
    k.model_arm = lambda: "nvfp4"                            # noqa: SLF001
    k.model_arm_is_acknowledged = lambda: False              # noqa: SLF001
    problems = k.check_model_arm()
    check("nvfp4 alone is refused", len(problems) == 1)
    check(
        "and it says which runtime is missing",
        "OCI image" in problems[0] and "wheelhouse" in problems[0],
        problems[0][:110],
    )
    k.model_arm_is_acknowledged = lambda: True               # noqa: SLF001
    check("acknowledged -> allowed", k.check_model_arm() == [])


def test_unknown_arm_is_refused() -> None:
    k.model_arm = lambda: "int4"                             # noqa: SLF001
    problems = k.check_model_arm()
    check("a typo'd arm fails loudly", len(problems) == 1 and "unknown" in problems[0])


def test_arm_selects_the_right_weights() -> None:
    import importlib

    from inference.framework import solver
    importlib.reload(solver)
    saved = k.model_arm
    try:
        k.model_arm = lambda: "nvfp4"                        # noqa: SLF001
        solver.model_arm = lambda: "nvfp4"                   # noqa: SLF001
        check("nvfp4 selects the RadixArk source",
              solver._default_kaggle_model_source() == k.NVFP4_MODEL_SOURCE)   # noqa: SLF001
        check("and the matching served name",
              solver._default_kaggle_served_model_name() == k.NVFP4_SERVED_MODEL_NAME)  # noqa: SLF001
    finally:
        k.model_arm = saved


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n--- {name} ---")
            fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): " + ", ".join(FAILURES))
        return 1
    print("all CPU-fallback / serving-arm assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

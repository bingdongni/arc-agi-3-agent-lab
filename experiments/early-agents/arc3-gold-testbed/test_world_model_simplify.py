"""Tests for Experiment 17: MDL-shaped simplification of a certified `step_fn`.

Measured motivation
-------------------
The ablation study "Do Coding Agents Need Executable World Models, Simplification,
and Verification to Solve ARC-AGI-3?" (arXiv:2607.15439) found prompted
simplification beat the corresponding no-simplification variant in 3 of its 4
settings, while "the world model must be executable" did NOT hold -- a text model
overtook a flexible-interface executable one in 2 of 4.

That matters here for a structural reason. ARC-AGI-3 difficulty comes from
composing mechanics across levels -- the technical report states later levels are
"expected to require the accumulation and integration of concepts learned earlier
in the environment" -- so the failure that costs levels is a `step_fn` that
memorises the current board's constants and then predicts nothing on the next
level. The ask therefore has to be MDL-shaped (same certification, fewer cases),
not "improve your model".

These tests pin the invariants that keep the nudge safe:
  * it never fires before the model certifies -- there is nothing stable to simplify;
  * it never fires before enough transitions to make simplicity meaningful;
  * it is rate-limited, so a long level is taxed once, not every turn;
  * the switch is one variable, and off reproduces the previous behaviour exactly;
  * it is actually wired into the world-model prompt block (implemented-and-not-
    wired is a failure mode this project has already hit more than once);
  * the wording is specific: shorter, more general, keep the replay passing.

Run with:
    bash _wsl_test.sh test_world_model_simplify.py
"""
from __future__ import annotations

import types

from inference.agent.governor import Governor, GovernorConfig

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _gov(*, steps: int, enabled: bool = True, every: int = 25,
         min_steps: int = 6) -> Governor:
    """A Governor whose level tracker reports `steps` transitions."""
    gov = Governor(GovernorConfig(
        world_model_simplify=enabled,
        simplify_min_steps=min_steps,
        simplify_every_steps=every,
    ))
    fake = types.SimpleNamespace(
        tracker=types.SimpleNamespace(steps=lambda: list(range(steps)))
    )
    gov._stats = lambda: fake                                  # noqa: SLF001 -- seam under test
    return gov


def _report(phi1: bool, n: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(phi1=phi1, n=n, full_match=n, ctrl_match=n)


# ────────────────────────────────────────────────────────── when it fires


def test_no_ask_before_certification() -> None:
    gov = _gov(steps=40)
    check("no report -> no ask", gov.world_model_simplify_lines(None) == [])
    check("uncertified model -> no ask", gov.world_model_simplify_lines(_report(False, 40)) == [])
    check("and it was not counted as issued", "world_model_simplify_directives" not in gov.counters)


def test_no_ask_before_enough_transitions() -> None:
    gov = _gov(steps=3, min_steps=6)
    check("too few transitions -> no ask", gov.world_model_simplify_lines(_report(True, 3)) == [])
    gov2 = _gov(steps=6, min_steps=6)
    check("at the threshold it does ask", len(gov2.world_model_simplify_lines(_report(True, 6))) == 1)


def test_ask_is_rate_limited() -> None:
    """A long level should pay this once per window, not once per turn."""
    gov = _gov(steps=6, every=25, min_steps=6)
    first = gov.world_model_simplify_lines(_report(True, 6))
    check("first ask fires", len(first) == 1)
    check(
        "immediately repeating is silent",
        gov.world_model_simplify_lines(_report(True, 7)) == [],
    )
    gov._stats = lambda: types.SimpleNamespace(  # noqa: SLF001
        tracker=types.SimpleNamespace(steps=lambda: list(range(20)))
    )
    check("still silent inside the window", gov.world_model_simplify_lines(_report(True, 20)) == [])
    gov._stats = lambda: types.SimpleNamespace(  # noqa: SLF001
        tracker=types.SimpleNamespace(steps=lambda: list(range(31)))
    )
    check("fires again after the window", len(gov.world_model_simplify_lines(_report(True, 31))) == 1)
    check(
        "two asks counted in total",
        gov.counters.get("world_model_simplify_directives") == 2,
    )


def test_switch_off_reproduces_previous_behaviour() -> None:
    gov = _gov(steps=100, enabled=False)
    check("off -> never asks", gov.world_model_simplify_lines(_report(True, 100)) == [])
    check("off -> counter untouched", "world_model_simplify_directives" not in gov.counters)


def test_reset_clears_the_window() -> None:
    gov = _gov(steps=6, every=25, min_steps=6)
    gov.world_model_simplify_lines(_report(True, 6))
    gov.reset()
    check("reset re-arms the window", gov._wm_simplify_at == 0)  # noqa: SLF001
    check("so a new level can be asked again", len(gov.world_model_simplify_lines(_report(True, 6))) == 1)


# ────────────────────────────────────────────────────────── what it says


def test_wording_is_mdl_shaped() -> None:
    gov = _gov(steps=10)
    (text,) = gov.world_model_simplify_lines(_report(True, 10))
    check("asks for a shorter model", "SHORTER" in text)
    check("asks for generality, not tidiness", "more general" in text)
    check("names the failure it prevents", "special-cases this board" in text)
    check("tells it to drop board-specific constants", "hard-coded" in text)
    check("requires the certification to survive", "certify(" in text)
    check("is explicit that it replaces the old model", "replaces the previous one" in text)


# ───────────────────────────────────────────────────────── wiring


def test_it_reaches_the_world_model_prompt_block() -> None:
    """The directive is useless if `world_model_lines` never emits it."""
    import inspect

    src = inspect.getsource(Governor.world_model_lines)
    check(
        "world_model_lines calls the simplification rule",
        "world_model_simplify_lines" in src,
        "not wired -> the rule would be dead code",
    )


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n--- {name} ---")
            fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): " + ", ".join(FAILURES))
        return 1
    print("all world-model simplification assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

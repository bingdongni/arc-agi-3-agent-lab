"""Tests for Experiment 11: conditional exploration batching.

Measured motivation (e-full trace): the agent never issues a list-form batch
(`batch_size == 1` on all 3,739 actions) and converts only 4.01 actions per
acting request, while 62.5% of requests execute no action at all. Under the
competition's budget -- 110 unseen games sharing one notebook, ~23 requests per
game -- that conversion rate, not the score power law, binds.

The rule must stay conditional, so these tests pin both directions:
  * off by default, byte-identical to previous behaviour;
  * fires at most once per level, so it cannot become standing prompt noise;
  * suppressed as soon as a plan is certified, because from then on the actions
    it encourages are exactly the a_k the score punishes;
  * silent in shadow mode, like every other Governor intervention.

Run with:
    bash _wsl_test.sh test_exploration_batching.py
"""
from __future__ import annotations

from inference.agent.governor import Claim, Governor, GovernorConfig

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _governor(**overrides) -> Governor:
    cfg = GovernorConfig(**overrides)
    gov = Governor(cfg)
    gov.reset()
    return gov


def test_disabled_by_default() -> None:
    """Default config must reproduce the previous behaviour exactly."""

    gov = _governor()
    check("default is 0", gov.config.explore_batch_min == 0)
    check("no directive", gov.exploration_batch_lines() == [])
    check("not counted", gov.counters.get("explore_batch_directives", 0) == 0)


def test_enabled_emits_guidance_with_the_key_clauses() -> None:
    gov = _governor(explore_batch_min=8)
    lines = gov.exploration_batch_lines()
    text = " ".join(lines)
    check("directive emitted", bool(lines))
    check("names the list form", "action([...])" in text)
    check("states the target size", "8 planned actions" in text)
    check("explains why exploration is cheap",
          "not charged against the score" in text)
    check("tells the agent to shrink back",
          "shrink the batch and re-observe" in text)
    check("counted", gov.counters.get("explore_batch_directives") == 1)


def test_fires_at_most_once_per_level() -> None:
    gov = _governor(explore_batch_min=8)
    first = gov.exploration_batch_lines()
    second = gov.exploration_batch_lines()
    third = gov.exploration_batch_lines()
    check("first emits", bool(first))
    check("second is silent", second == [])
    check("third is silent", third == [])
    check("emitted exactly once", gov.counters.get("explore_batch_directives") == 1)


def test_rearms_on_a_new_level() -> None:
    gov = _governor(explore_batch_min=8)
    gov.exploration_batch_lines()
    gov._level = 2
    check("re-armed on level 2", bool(gov.exploration_batch_lines()))
    gov._level = 3
    check("re-armed on level 3", bool(gov.exploration_batch_lines()))
    check("three emissions, one per level",
          gov.counters.get("explore_batch_directives") == 3)


def test_suppressed_once_a_plan_is_certified() -> None:
    """The whole point of the conditionality."""

    gov = _governor(explore_batch_min=8)
    gov._claims["move5"] = Claim(
        name="move5", expr="True", level=1, passed=3, failed=0
    )
    check("nothing emitted with a certified plan",
          gov.exploration_batch_lines() == [])
    check("not counted", gov.counters.get("explore_batch_directives", 0) == 0)


def test_shadow_mode_is_silent() -> None:
    gov = _governor(explore_batch_min=8, shadow=True)
    check("shadow emits nothing", gov.exploration_batch_lines() == [])


def test_governor_disabled_is_silent() -> None:
    gov = _governor(explore_batch_min=8, enabled=False)
    check("disabled governor emits nothing", gov.exploration_batch_lines() == [])


def test_env_knob_is_clamped_and_reachable() -> None:
    """ARC3_GOV_* travels via the pickled GovernorConfig, so from_env is the path."""

    import os

    os.environ["ARC3_GOV_EXPLORE_BATCH_MIN"] = "12"
    try:
        cfg = GovernorConfig.from_env()
        check("env value read", cfg.explore_batch_min == 12, str(cfg.explore_batch_min))
    finally:
        del os.environ["ARC3_GOV_EXPLORE_BATCH_MIN"]

    os.environ["ARC3_GOV_EXPLORE_BATCH_MIN"] = "9999"
    try:
        cfg = GovernorConfig.from_env()
        check("clamped to 64", cfg.explore_batch_min == 64, str(cfg.explore_batch_min))
    finally:
        del os.environ["ARC3_GOV_EXPLORE_BATCH_MIN"]

    os.environ["ARC3_GOV_EXPLORE_BATCH_MIN"] = "-5"
    try:
        cfg = GovernorConfig.from_env()
        check("negative falls back to off", cfg.explore_batch_min == 0,
              str(cfg.explore_batch_min))
    finally:
        del os.environ["ARC3_GOV_EXPLORE_BATCH_MIN"]


if __name__ == "__main__":
    test_disabled_by_default()
    test_enabled_emits_guidance_with_the_key_clauses()
    test_fires_at_most_once_per_level()
    test_rearms_on_a_new_level()
    test_suppressed_once_a_plan_is_certified()
    test_shadow_mode_is_silent()
    test_governor_disabled_is_silent()
    test_env_knob_is_clamped_and_reachable()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all exploration-batching checks passed")

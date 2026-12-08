"""Tests for Experiment 9: analyzer-timeout containment.

Observed on Kaggle (25 concurrent games, 900 s analyzer timeout):
    analyzer request failed at action N: Read timed out. (read timeout=900.0)
repeatedly, while `[schedule] status` showed only ~8 completed requests per
game after 30 minutes. Every RequestException was reported as retryable and the
solver retried the *same* analysis step after a 1 s sleep, so one oversized
generation consumed the game's whole wall clock.

The fix has two halves, both tested here:
  * classification -- a read timeout is tagged separately from a transport blip;
  * bounding       -- consecutive timeouts stop the game instead of looping.

The loop itself needs a live Game, so what is pinned here is the classification,
the carried failure kind, the bound, and that the bound is baked into the
deployed environment (a knob read at runtime in the kernel would never arrive).
"""
from __future__ import annotations

import requests

from inference.agent import tool_agent as ta
from inference.framework import kaggle as kg
from inference.framework import solver as sv

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def test_timeout_classification() -> None:
    check("requests.Timeout is a timeout", ta._is_timeout_error(requests.Timeout("x")))
    check("Read timed out message is a timeout",
          ta._is_timeout_error(requests.ReadTimeout("HTTPConnectionPool(...): Read timed out. (read timeout=900.0)")))
    check("connection refused is NOT a timeout",
          not ta._is_timeout_error(requests.ConnectionError("Connection refused by peer")))
    check("context-length error is NOT a timeout",
          not ta._is_timeout_error(RuntimeError("maximum context length exceeded")))


def test_failure_kind_is_carried() -> None:
    result = ta.AnalyzerTurnResult(
        step_executed=False, retryable_failure=True, failure_kind="timeout"
    )
    check("failure_kind defaults to empty for old call sites",
          ta.AnalyzerTurnResult(step_executed=True).failure_kind == "")
    check("failure_kind round-trips", result.failure_kind == "timeout" and result.retryable_failure)


def test_bound_is_sane_and_baked_in() -> None:
    check("bound is at least 1", sv._MAX_CONSECUTIVE_TIMEOUTS >= 1, str(sv._MAX_CONSECUTIVE_TIMEOUTS))
    check("session tracks consecutive timeouts",
          "_consecutive_timeouts" in {f.name for f in sv._HarnessGameSession.__dataclass_fields__.values()})

    script = kg.duck_kaggle_setup_command(
        kg.DuckKaggleVllmConfig(model_source=kg.DEFAULT_QWEN38_MODEL_SOURCE)
    )
    check("bound is baked into the deployed environment",
          "ARC3_MAX_CONSECUTIVE_TIMEOUTS" in script and "__ARC3_MAX_CONSECUTIVE_TIMEOUTS__" not in script)
    check("output-token cap is reachable as a build-time knob",
          "LOCAL_ANALYZER_MAX_OUTPUT" in script)


if __name__ == "__main__":
    test_timeout_classification()
    test_failure_kind_is_carried()
    test_bound_is_sane_and_baked_in()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all timeout-guard checks passed")

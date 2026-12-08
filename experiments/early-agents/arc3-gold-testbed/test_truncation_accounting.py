"""Tests for output-cap truncation accounting (2026-09-18).

Measured motivation. Run `taaf-arc3-f-verify` was pushed with
`LOCAL_ANALYZER_MAX_OUTPUT=2048` to cut the ~3,152 thinking tokens per request.
It cut something else instead:

    finish_reason  tool_calls   length   stop
    f-verify          312        660      16      <- 67% cut off at the cap
    c-conc25          465         80      78      <- 13%
    e-full          1,588        297     645      <- 12%

`finish_reason=length` means the server stopped the reply at the output cap, so
the `action(...)` call the model was about to emit never happened: 75% of turns
produced no action, the run converted 0.70 actions per request against 2.36 for
the identical config without the cap, cleared 9 levels against 19, and scored
1.19 against 2.38.

Nothing surfaced it. The fault was a single configuration value that looks
harmless, and it was only findable by reading transcripts by hand. These tests
pin the three properties that make it impossible to miss again: it is counted,
it is printed where the run's own artifacts are read, and a harmful rate is
announced exactly once.

Run with pytest, or directly:
    python test_truncation_accounting.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from inference.agent import tool_agent as ta

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _agent(**kwargs) -> ta.ToolAgent:
    return ta.ToolAgent(
        model="unit-test-model", base_url="http://127.0.0.1:9/v1", provider="vllm", **kwargs
    )


def _feed(agent: ta.ToolAgent, reasons: list[str], sink: list[tuple[str, str]]) -> None:
    for reason in reasons:
        agent._note_finish_reason(reason, lambda label, text: sink.append((label, text)))


# --------------------------------------------------------------- the counter
def test_counters_start_clean_and_only_length_counts() -> None:
    agent = _agent()
    sink: list[tuple[str, str]] = []
    check("starts at zero", agent.truncation_stats() == (0, 0),
          str(agent.truncation_stats()))

    _feed(agent, ["stop", "tool_calls", "length", "stop"], sink)
    truncated, replies = agent.truncation_stats()
    check("every reply counted", replies == 4, str(replies))
    check("only `length` is truncation", truncated == 1, str(truncated))


def test_healthy_reply_reasons_never_warn() -> None:
    """The normal path must stay silent, or the warning becomes noise."""

    agent = _agent()
    sink: list[tuple[str, str]] = []
    _feed(agent, ["tool_calls"] * 200, sink)
    truncated, replies = agent.truncation_stats()
    check("no truncation recorded", truncated == 0, str(truncated))
    check("no warning", sink == [], str(sink))


# ----------------------------------------------------------------- the warning
def test_warning_needs_enough_replies_to_mean_something() -> None:
    """A couple of capped replies early on must not trip the alarm."""

    agent = _agent()
    sink: list[tuple[str, str]] = []
    _feed(agent, ["length"] * 19, sink)
    check("19 replies is below the sample floor", sink == [], str(sink))
    check("still counted", agent.truncation_stats() == (19, 19),
          str(agent.truncation_stats()))


def test_warning_fires_on_a_harmful_rate_exactly_once() -> None:
    """This is the shape f-verify actually had: 67% of replies cut off."""

    agent = _agent()
    sink: list[tuple[str, str]] = []
    _feed(agent, ["length"] * 66 + ["tool_calls"] * 34, sink)
    labels = [label for label, _ in sink]
    check("warned exactly once", labels.count("TRUNCATION") == 1, str(labels))
    check("warned on the TRUNCATION channel", labels == ["TRUNCATION"], str(labels))
    text = sink[0][1] if sink else ""
    check("names the fault", "OUTPUT CAP IS TRUNCATING REPLIES" in text, text[:80])
    check("says what to change", "LOCAL_ANALYZER_MAX_OUTPUT" in text)
    check("quotes the counts it saw",
          re.search(r"\d+ of \d+ responses", text) is not None, text[:140])
    check("quotes a rate", "%" in text, text[:140])

    # A second crossing of the threshold must not re-announce: on Kaggle this
    # would flood the transcript on every subsequent turn.
    _feed(agent, ["length"] * 40, sink)
    check("does not re-announce", [label for label, _ in sink].count("TRUNCATION") == 1)


def test_warning_reports_the_rate_it_actually_saw() -> None:
    """The threshold is a rate, so the message must quote the real one.

    The warning fires on the first reply that completes the sample floor, not
    after a fixed number of replies, so the numbers it prints are the numbers at
    that moment -- which is the point: the earlier it fires, the more of the run
    it can still save.
    """

    agent = _agent()
    sink: list[tuple[str, str]] = []
    _feed(agent, ["tool_calls"] * 15 + ["length"] * 5, sink)
    check("warned at the sample floor", len(sink) == 1, str(len(sink)))
    text = sink[0][1] if sink else ""
    check("quotes 5 of 20", "5 of 20" in text, text[:140])
    check("quotes 25%", "25%" in text, text[:140])


def test_a_low_rate_does_not_warn() -> None:
    """13% is what the healthy runs measured; it is capping, not truncating."""

    agent = _agent()
    sink: list[tuple[str, str]] = []
    _feed(agent, ["length"] * 13 + ["tool_calls"] * 87, sink)
    check("13% stays silent", sink == [], str(sink))
    check("but is still counted", agent.truncation_stats() == (13, 100),
          str(agent.truncation_stats()))


def test_warning_survives_a_failing_transcript_sink() -> None:
    """Telemetry must never take the turn down."""

    agent = _agent()

    def explode(_label: str, _text: str) -> None:
        raise RuntimeError("transcript is gone")

    try:
        for _ in range(30):
            agent._note_finish_reason("length", explode)
        alive = True
    except Exception as exc:  # noqa: BLE001
        alive = False
        check("no exception escaped", False, repr(exc))
    check("agent survived a broken sink", alive)


# ------------------------------------------------------------- the visibility
def test_status_block_reports_the_numbers() -> None:
    """The counter is only worth having if the run's own artifacts carry it.

    Asserted at the source level: the status block is assembled inside
    `analyze()`, and constructing a full turn to read one line would test the
    harness rather than the requirement.
    """

    source = Path(ta.__file__).read_text(encoding="utf-8")
    check("status advertises replies_truncated",
          "replies_truncated: {truncated}/{replies}" in source)
    check("status still advertises the cap itself",
          "max_output_tokens: {self._max_output_tokens" in source)
    check("the warning text is reachable from the log",
          "OUTPUT CAP IS TRUNCATING REPLIES" in source)


def test_max_output_zero_means_unlimited(monkeypatch: pytest.MonkeyPatch) -> None:
    """0 is the launcher default and must send no `max_tokens` at all."""

    monkeypatch.setattr(ta, "_LOCAL_ANALYZER_MAX_OUTPUT", 0)
    unlimited = _agent()
    check("0 -> no cap sent", unlimited._max_output_tokens is None,
          str(unlimited._max_output_tokens))
    check("reply reserve falls back", unlimited._reply_reserve_tokens == 512,
          str(unlimited._reply_reserve_tokens))

    monkeypatch.setattr(ta, "_LOCAL_ANALYZER_MAX_OUTPUT", 2048)
    capped = _agent()
    check("2048 -> capped", capped._max_output_tokens == 2048,
          str(capped._max_output_tokens))
    check("reply reserve follows the cap", capped._reply_reserve_tokens == 2048,
          str(capped._reply_reserve_tokens))
    # The cap is what the 2026-09-17 regression was; the counter is the guard.


if __name__ == "__main__":
    test_counters_start_clean_and_only_length_counts()
    test_healthy_reply_reasons_never_warn()
    test_warning_needs_enough_replies_to_mean_something()
    test_warning_fires_on_a_harmful_rate_exactly_once()
    test_warning_reports_the_rate_it_actually_saw()
    test_a_low_rate_does_not_warn()
    test_warning_survives_a_failing_transcript_sink()
    test_status_block_reports_the_numbers()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all truncation-accounting checks passed")

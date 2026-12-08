"""Tests for the turn-scoped Governor fixes (2026-09-18).

All five came from reading a run's own traces and code rather than from
reasoning about the design:

1. `_soft_notices_in_streak` was written in four places and read in none, so
   the full ~150-token no-action block was re-sent on every no-action turn.
   Measured: 42-55% of turns produce no action (c-conc25 / e-full traces), so
   this was standing per-turn prompt cost for identical advice.
2. `_breaker_lines` bumps the directive counters, but it is reachable from two
   channels inside one turn -- `prompt_lines` and `inline_directive`, the latter
   once per inspection call -- so every counter read back from diagnostics was
   accumulated per *call* and inflated.
3. `prompt_lines` *popped* the recheck report, so a second call in one turn
   silently destroyed a settled host verdict.
4. The four host path blocks were emitted by both channels, so the same several
   hundred characters of plan/finding text entered one request twice.
5. The blind batch cap could fire in the same prompt that told the model to
   execute a certified path as one `action([...])`, truncating it to 3.

Each test pins the invariant *and* the reason it matters, because the failure
mode here is silent: nothing errors, the counters simply report numbers that are
not the numbers they claim to be.

Run with pytest, or directly:
    python test_governor_turn_scope.py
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


def _enter_noaction_streak(gov: Governor, turns: int) -> None:
    """Drive the no-action streak to `turns` requests without rendering."""
    for _ in range(turns):
        gov.observe_no_action_request()


# --------------------------------------------------------------------- issue 1
def test_soft_notice_is_read_not_just_written() -> None:
    """Full text once per streak, then only what moved."""

    gov = _governor()
    gov.begin_turn()
    _enter_noaction_streak(gov, 3)
    first = " ".join(
        gov._breaker_lines(valid_actions=["LEFT", "RIGHT", "ACTION6"])
    )
    check("first notice is the full text",
          "consecutive turns produced no action" in first,
          first[:80])
    check("streak counter advanced", gov._soft_notices_in_streak == 1,
          str(gov._soft_notices_in_streak))

    gov.begin_turn()
    gov.observe_no_action_request()
    second = " ".join(gov.prompt_lines(valid_actions=["LEFT", "RIGHT", "ACTION6"]))
    check("repeat notice is compact", "still no action" in second, second[:80])
    check("full text not repeated",
          "consecutive turns produced no action" not in second)
    check("streak counter advanced again", gov._soft_notices_in_streak == 2,
          str(gov._soft_notices_in_streak))
    check("compact form is materially shorter", len(second) < len(first) * 0.5,
          f"{len(second)} vs {len(first)} chars")

    # An executed action ends the streak, so the next notice is full again.
    gov.observe_executed_actions(
        [{"executed": True, "action_display": "LEFT", "board_changed": True}],
        grid_before=(), grid_after=(),
    )
    check("streak counter reset by an action", gov._soft_notices_in_streak == 0)
    check("no-action streak reset", gov._requests_without_action == 0)


def test_full_text_is_refreshed_periodically() -> None:
    """A compact-only streak must not be all the model is left with.

    `context_policy=cwl` can elide the turn that carried the full text, and a
    bare "still no action" would then be the whole instruction. The refresh is
    pinned to the host-probe threshold, so it is bounded by the point at which
    the host intervenes regardless.
    """

    gov = _governor()
    gov.begin_turn()
    _enter_noaction_streak(gov, 3)
    rendered: list[str] = []
    for _ in range(gov.config.noact_hard + 1):
        rendered.append(" ".join(gov.prompt_lines(valid_actions=["LEFT"])))
        gov.begin_turn()
        gov.observe_no_action_request()

    full = [i for i, text in enumerate(rendered) if "consecutive turns produced no action" in text]
    check("full text at the first notice", full[:1] == [0], f"full at turns {full}")
    check("refreshed at the probe threshold",
          gov.config.noact_hard in full, f"full at turns {full}")
    check("compact in between",
          all("still no action" in rendered[i] for i in range(1, gov.config.noact_hard)),
          f"full at turns {full}")


# --------------------------------------------------------------------- issue 2
def test_counters_count_turns_not_calls() -> None:
    """Three inline calls in one turn are one turn's worth of directive."""

    gov = _governor()
    gov.begin_turn()
    gov.observe_no_action_request()
    gov.observe_no_action_request()
    gov.observe_no_action_request()
    for _ in range(3):
        gov.inline_directive(valid_actions=["LEFT", "RIGHT"])
    check("soft directive counted once per turn",
          gov.counters.get("soft_directives") == 1,
          str(gov.counters.get("soft_directives")))

    # The prompt channel is the same turn, so it must not double-count either.
    gov.prompt_lines(valid_actions=["LEFT", "RIGHT"])
    check("prompt channel does not double-count",
          gov.counters.get("soft_directives") == 1,
          str(gov.counters.get("soft_directives")))

    gov.begin_turn()
    gov.observe_no_action_request()
    gov.prompt_lines(valid_actions=["LEFT", "RIGHT"])
    check("a new turn counts again",
          gov.counters.get("soft_directives") == 2,
          str(gov.counters.get("soft_directives")))


# --------------------------------------------------------------------- issue 3
def test_recheck_report_read_is_not_destructive() -> None:
    """A settled host verdict must survive being read more than once."""

    gov = _governor()
    gov._claims["gap1"] = Claim(name="gap1", expr="True", level=1, passed=3, failed=0)
    gov.record_recheck({"claims": [{"name": "gap1", "failed": 0, "errors": 0}]})
    check("verdict published", "gap1" in gov.peek_recheck_report(),
          gov.peek_recheck_report()[:80])

    first = " ".join(gov.prompt_lines(valid_actions=["LEFT"]))
    check("verdict delivered once", "gap1" in first, first[:120])
    check("verdict still readable after delivery",
          "gap1" in gov.peek_recheck_report(),
          "the read must not consume the report")

    second = " ".join(gov.prompt_lines(valid_actions=["LEFT"]))
    check("not re-delivered in the same turn", "gap1" not in second)
    check("still readable after a second call",
          "gap1" in gov.peek_recheck_report())

    # A new verdict is a new id, so it is delivered again.
    gov._claims["gap2"] = Claim(name="gap2", expr="True", level=1, passed=3, failed=0)
    gov.record_recheck({"claims": [{"name": "gap2", "failed": 0, "errors": 0}]})
    third = " ".join(gov.prompt_lines(valid_actions=["LEFT"]))
    check("a fresh verdict is delivered", "gap2" in third, third[:120])


# --------------------------------------------------------------------- issue 4
def test_path_blocks_delivered_once_per_turn() -> None:
    """Each host block reaches a turn at most once, on whichever channel."""

    gov = _governor()
    gov.host_finding_lines = lambda: ["HOST-FINDING-MARKER"]
    gov.begin_turn()

    first = gov._path_blocks([])
    check("first channel delivers", first == ["HOST-FINDING-MARKER"], str(first))
    second = gov._path_blocks([])
    check("second channel is silent", second == [], str(second))

    gov.begin_turn()
    check("a new turn re-delivers",
          gov._path_blocks([]) == ["HOST-FINDING-MARKER"])


def test_both_channels_together_inject_a_block_once() -> None:
    """The end-to-end shape: prompt + inline in one turn == one copy."""

    gov = _governor()
    gov.host_finding_lines = lambda: ["HOST-FINDING-MARKER"]
    gov.goal_procedure_lines = lambda: []
    gov.begin_turn()
    gov.observe_no_action_request()
    gov.observe_no_action_request()
    gov.observe_no_action_request()

    prompt = " ".join(gov.prompt_lines(valid_actions=["LEFT"]))
    inline = gov.inline_directive(valid_actions=["LEFT"])
    combined = f"{prompt} {inline}"
    check("block present", "HOST-FINDING-MARKER" in combined)
    check("block injected exactly once",
          combined.count("HOST-FINDING-MARKER") == 1,
          f"count={combined.count('HOST-FINDING-MARKER')}")


# --------------------------------------------------------------------- issue 5
def test_batch_cap_yields_to_an_advised_batch() -> None:
    """The host must not truncate a batch it just asked for."""

    gov = _governor()
    gov.wants_blind_directive = lambda: True
    gov.begin_turn()
    check("cap applies to a blind batch", gov.batch_cap() == 3,
          str(gov.batch_cap()))

    gov._batch_advised = True
    check("cap yields when a path was advised", gov.batch_cap() is None,
          str(gov.batch_cap()))

    gov.begin_turn()
    check("advice does not leak into the next turn",
          gov.batch_cap() == 3, str(gov.batch_cap()))


def test_batch_cap_yields_while_exploration_batching_is_justified() -> None:
    """The exploration advice stays useful until a plan is certified."""

    gov = _governor(explore_batch_min=8)
    gov.wants_blind_directive = lambda: True
    gov.begin_turn()
    check("advice emitted", bool(gov.exploration_batch_lines()))
    check("cap yields to the exploration advice", gov.batch_cap() is None,
          str(gov.batch_cap()))

    # Once a plan is certified, wide batches are the a_k the score punishes, so
    # the advice's premise is gone and the cap applies again.
    gov._claims["move5"] = Claim(name="move5", expr="True", level=1, passed=3, failed=0)
    check("cap returns once a plan is certified", gov.batch_cap() == 3,
          str(gov.batch_cap()))


def test_disabled_governor_is_unchanged() -> None:
    """Every path above must stay inert when the Governor is off."""

    gov = _governor(enabled=False)
    gov.begin_turn()
    check("no prompt lines", gov.prompt_lines(valid_actions=["LEFT"]) == [])
    check("no inline directive", gov.inline_directive(valid_actions=["LEFT"]) == "")
    check("no batch cap", gov.batch_cap() is None)


if __name__ == "__main__":
    test_soft_notice_is_read_not_just_written()
    test_full_text_is_refreshed_periodically()
    test_counters_count_turns_not_calls()
    test_recheck_report_read_is_not_destructive()
    test_path_blocks_delivered_once_per_turn()
    test_both_channels_together_inject_a_block_once()
    test_batch_cap_yields_to_an_advised_batch()
    test_batch_cap_yields_while_exploration_batching_is_justified()
    test_disabled_governor_is_unchanged()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all turn-scope checks passed")

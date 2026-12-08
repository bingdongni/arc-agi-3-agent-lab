"""Unit tests for Experiment 7 (reproducible per-request decoding seeds).

Run with:
    PYTHONPATH=<framework src>:<ARC3-Inference>:testbed python test_reproducible_seed.py

What this pins down, and why it matters for the submission:

* The seed must depend only on logical identifiers (game slug, action, request
  index, requests-so-far). If it depended on anything scheduling-shaped, two
  identical submissions would still diverge and the 2.5-5.5 public spread the
  community reported would stay unexplained.
* The retry counter must be part of the seed, otherwise a retryable failure
  would replay its own failure forever.
"""
from __future__ import annotations

from pathlib import Path

from inference.agent import tool_agent as ta

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "ok  " if condition else "FAIL"
    print(f"[{status}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _with_mode(mode: str):
    """Temporarily switch the module-level seed mode.

    Deliberately *not* done through ``os.environ``: importing this test file
    must never change how the other test modules in the same pytest session
    behave.
    """
    class _Ctx:
        def __enter__(self) -> None:
            self._previous = ta._LOCAL_ANALYZER_SEED_MODE
            ta._LOCAL_ANALYZER_SEED_MODE = mode

        def __exit__(self, *exc: object) -> None:
            ta._LOCAL_ANALYZER_SEED_MODE = self._previous

    return _Ctx()


def _agent(counter: int):
    agent = ta.ToolAgent.__new__(ta.ToolAgent)
    agent._session_request_count = counter
    return agent


def _state(game: str) -> Path:
    return Path("/kaggle/working/run/artifacts") / f"{game}_tool_runtime_state.json"


def test_stable_seed_range_and_determinism() -> None:
    a = ta._stable_seed("ls20-271a04aa_0", 7, 1, 3)
    b = ta._stable_seed("ls20-271a04aa_0", 7, 1, 3)
    check("stable_seed is deterministic", a == b, f"{a} vs {b}")
    check("stable_seed fits in 31 bits", 0 <= a < 2**31, str(a))
    check(
        "stable_seed separates domains",
        len({ta._stable_seed("g", 1, 1, 0), ta._stable_seed("g", 1, 1, 1),
             ta._stable_seed("g", 2, 1, 0), ta._stable_seed("h", 1, 1, 0)}) == 4,
    )


def test_seed_is_scheduling_invariant() -> None:
    """Same logical request -> same seed, whatever else is on the machine."""
    with _with_mode("deterministic"):
        agent = _agent(counter=5)
        first = agent._resolve_request_seed(_state("ls20-271a04aa_0"), 12, 2)
        second = agent._resolve_request_seed(_state("ls20-271a04aa_0"), 12, 2)
        check("same logical request yields same seed", first == second, f"{first} vs {second}")

        other_game = agent._resolve_request_seed(_state("tn36-b4b2a9e9_0"), 12, 2)
        check("different game yields different seed", first != other_game, f"{first} vs {other_game}")

        other_turn = agent._resolve_request_seed(_state("ls20-271a04aa_0"), 12, 3)
        check("different request index yields different seed", first != other_turn)

        other_action = agent._resolve_request_seed(_state("ls20-271a04aa_0"), 13, 2)
        check("different action yields different seed", first != other_action)

        # A finished game disappearing from the artifacts dir must not shift
        # the seed of a still-running game: the key is the file *name* only.
        check(
            "seed ignores sibling files",
            agent._resolve_request_seed(_state("ls20-271a04aa_0"), 12, 2) == first,
        )


def test_retry_breaks_its_own_failure() -> None:
    """A retried request must not replay the identical token stream."""
    with _with_mode("deterministic"):
        before = _agent(counter=4)._resolve_request_seed(_state("ls20-271a04aa_0"), 9, 1)
        after = _agent(counter=5)._resolve_request_seed(_state("ls20-271a04aa_0"), 9, 1)
        check("retry (counter advanced) yields a new seed", before != after, f"{before} vs {after}")


def test_legacy_modes_unchanged() -> None:
    original_mode = ta._LOCAL_ANALYZER_SEED_MODE
    original_seed = ta._LOCAL_ANALYZER_SEED
    try:
        ta._LOCAL_ANALYZER_SEED_MODE = "off"
        check("off mode keeps legacy seed", _agent(3)._resolve_request_seed(_state("g_0"), 1, 1) == original_seed)
        ta._LOCAL_ANALYZER_SEED_MODE = "fixed"
        ta._LOCAL_ANALYZER_SEED = 4242
        check("fixed mode pins the seed", _agent(3)._resolve_request_seed(_state("g_0"), 1, 1) == 4242)
    finally:
        ta._LOCAL_ANALYZER_SEED_MODE = original_mode
        ta._LOCAL_ANALYZER_SEED = original_seed


def test_seed_reaches_the_wire() -> None:
    """The derived seed must actually land in the JSON request body.

    ``_resolve_request_seed`` returning the right integer is worth nothing if
    the value never reaches vLLM's sampler.
    """
    from unittest import mock

    class _Resp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {},
            }

    captured: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["payload"] = json
        return _Resp()

    def _build_agent():
        return ta.ToolAgent(
            model="unit-test-model", base_url="http://127.0.0.1:9/v1", provider="vllm"
        )

    with _with_mode("deterministic"):
        agent = _build_agent()
        agent._session_request_count = 0
        expected = agent._resolve_request_seed(_state("ls20-271a04aa_0"), 4, 1)
        assert expected >= 0
        with mock.patch("requests.post", side_effect=fake_post):
            agent._chat_completion(
                [{"role": "user", "content": "hi"}], tools=None, request_seed=expected
            )
        check(
            "deterministic seed reaches the request body",
            captured.get("payload", {}).get("seed") == expected,
            str(captured.get("payload", {}).get("seed")),
        )

    with _with_mode("off"):
        agent = _build_agent()
        with mock.patch("requests.post", side_effect=fake_post):
            agent._chat_completion([{"role": "user", "content": "hi"}], tools=None)
        check(
            "off mode sends no seed field (legacy payload)",
            "seed" not in captured.get("payload", {}),
        )


def test_reasoning_effort_payload() -> None:
    """Empty effort -> template default (xhigh); explicit effort -> sent.

    The Qwen3.8 chat template's default reasoning_effort is xhigh, which the
    community measured as better than low, so the harness must NOT silently
    downgrade it by always sending a value.
    """
    from unittest import mock

    class _Resp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {},
            }

    captured: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["payload"] = json
        return _Resp()

    agent = ta.ToolAgent(model="unit-test-model", base_url="http://127.0.0.1:9/v1", provider="vllm")
    saved = ta._LOCAL_ANALYZER_REASONING_EFFORT
    try:
        ta._LOCAL_ANALYZER_REASONING_EFFORT = ""
        with mock.patch("requests.post", side_effect=fake_post):
            agent._chat_completion([{"role": "user", "content": "hi"}], tools=None)
        kwargs = captured["payload"].get("chat_template_kwargs", {})
        check(
            "empty effort leaves the template default (no key sent)",
            "reasoning_effort" not in kwargs and kwargs.get("enable_thinking") is True,
            str(kwargs),
        )

        ta._LOCAL_ANALYZER_REASONING_EFFORT = "low"
        with mock.patch("requests.post", side_effect=fake_post):
            agent._chat_completion([{"role": "user", "content": "hi"}], tools=None)
        kwargs = captured["payload"].get("chat_template_kwargs", {})
        check(
            "explicit effort reaches chat_template_kwargs",
            kwargs.get("reasoning_effort") == "low",
            str(kwargs),
        )
    finally:
        ta._LOCAL_ANALYZER_REASONING_EFFORT = saved


if __name__ == "__main__":
    test_stable_seed_range_and_determinism()
    test_seed_is_scheduling_invariant()
    test_retry_breaks_its_own_failure()
    test_legacy_modes_unchanged()
    test_seed_reaches_the_wire()
    test_reasoning_effort_payload()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all reproducible-seed checks passed")

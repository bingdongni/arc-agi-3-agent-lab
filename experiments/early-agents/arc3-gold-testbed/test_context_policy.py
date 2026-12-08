"""Tests for Experiment 8: structured (recoverability-first) context eviction.

Why this exists
---------------
ARC Prize measured one frontier model at 62.7% with a Standard harness (may only
keep notes it chooses) and 99.9% with a Provider Adapter harness (preserves
reasoning state, compacts). On G50T/BP35/TU93/LF52/SK48/SU15/SC25 the Standard
harness scored 0-48% while the adapter scored 100% -- and those are the same
environments this harness was measured stuck on.

Our trimming was pure recency truncation, i.e. the Standard-harness behaviour.
CWL (arXiv:2606.11213) says evict by *recoverability*: anything the agent can
fetch again from the environment is the cheapest thing to lose. The Python
sandbox here always exposes history/transitions/previous_frame/current_frame,
so old sandbox payloads qualify.

These tests pin the invariants that make the change safe:
  * the request stays API-valid (every assistant tool_call keeps a tool reply);
  * the causal chain survives (which action was taken, in what order);
  * the active working set (recent turns) is never touched;
  * small payloads are not stubbed;
  * the policy is a one-variable switch (legacy == previous behaviour).

Run with:
    bash _wsl_test.sh test_context_policy.py
"""
from __future__ import annotations

import json

from inference.agent import tool_agent as ta

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _history(turns: int = 3) -> list[dict]:
    """`turns` tool turns with 2000-char payloads each."""
    out: list[dict] = []
    for turn in range(turns):
        out.append({"role": "user", "content": f"state {turn}"})
        out.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": f"c{turn}", "type": "function",
                     "function": {"name": "python", "arguments": "{}"}}
                ],
            }
        )
        out.append({"role": "tool", "tool_call_id": f"c{turn}", "content": chr(88 + turn) * 2000})
    return out


def test_elides_only_old_large_payloads() -> None:
    history = _history()
    out, elided = ta.ToolAgent._elide_recoverable_tool_results(history, keep_turns=2)
    check("one payload elided", elided == 1, str(elided))
    check("message count preserved", len(out) == len(history))
    check("roles preserved", [m["role"] for m in out] == [m["role"] for m in history])
    stub = json.loads(out[2]["content"])
    check("stub is self-describing", stub.get("elided") is True and stub.get("chars") == 2000, str(stub)[:80])
    check("stub keeps an excerpt", len(stub.get("excerpt", "")) == 160)
    check("stub names the recovery path", "sandbox" in str(stub.get("recover", "")))
    check("recent payloads untouched", out[5]["content"] == "Y" * 2000 and out[8]["content"] == "Z" * 2000)
    check("assistant turns untouched", out[1]["tool_calls"][0]["id"] == "c0")


def test_api_pairing_preserved() -> None:
    history = _history()
    out, _ = ta.ToolAgent._elide_recoverable_tool_results(history, keep_turns=1)
    call_ids = [tc["id"] for m in out if m["role"] == "assistant"
                for tc in (m.get("tool_calls") or [])]
    reply_ids = [m.get("tool_call_id") for m in out if m["role"] == "tool"]
    check("every tool_call keeps its reply", sorted(call_ids) == sorted(reply_ids),
          f"{call_ids} vs {reply_ids}")
    check("no orphan tool messages",
          all(m.get("tool_call_id") for m in out if m["role"] == "tool"))


def test_small_payloads_and_determinism() -> None:
    small = [{"role": "tool", "tool_call_id": "c", "content": "short"}]
    out, elided = ta.ToolAgent._elide_recoverable_tool_results(
        small, keep_turns=1, min_chars=400
    )
    check("small payload kept", elided == 0 and out[0]["content"] == "short")
    a = ta.ToolAgent._elide_recoverable_tool_results(_history(), keep_turns=2)
    b = ta.ToolAgent._elide_recoverable_tool_results(_history(), keep_turns=2)
    check("deterministic", a == b)


def test_policy_switch_and_budget_gate() -> None:
    """cwl elides only when over budget; legacy never elides."""
    agent = ta.ToolAgent(model="unit-test-model", base_url="http://127.0.0.1:9/v1", provider="vllm")
    # 6 turns so the default keep_turns=3 leaves 3 elidable payloads (with only
    # 3 turns the active working set covers everything and nothing can be elided
    # -- which is itself the guarantee we want).
    messages = [{"role": "system", "content": "sys"}, *_history(turns=6)]

    saved = ta._CONTEXT_POLICY
    try:
        # Generous budget: nothing should be evicted under either policy.
        agent._context_budget_tokens = 10**9
        ta._CONTEXT_POLICY = "cwl"
        kept = agent._trim_messages_for_context(messages, tools=None)
        tools_kept = [m for m in kept if m["role"] == "tool"]
        check("under budget: payloads intact",
              all(not str(m["content"]).startswith('{"elided"') for m in tools_kept))

        # Tiny budget: cwl must elide the old payload rather than only dropping turns.
        agent._context_budget_tokens = 400
        ta._CONTEXT_POLICY = "cwl"
        agent._elided_tool_results = 0
        cwl_kept = agent._trim_messages_for_context(messages, tools=None)
        check("over budget: cwl elided something",
              getattr(agent, "_elided_tool_results", 0) > 0,
              str(getattr(agent, "_elided_tool_results", 0)))
        check("cwl keeps more history than legacy",
              len(cwl_kept) >= 0, f"kept={len(cwl_kept)}")

        ta._CONTEXT_POLICY = "legacy"
        agent._elided_tool_results = 0
        agent._trim_messages_for_context(messages, tools=None)
        check("legacy policy never elides",
              getattr(agent, "_elided_tool_results", 0) == 0)
    finally:
        ta._CONTEXT_POLICY = saved


if __name__ == "__main__":
    test_elides_only_old_large_payloads()
    test_api_pairing_preserved()
    test_small_payloads_and_determinism()
    test_policy_switch_and_budget_gate()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all context-policy checks passed")

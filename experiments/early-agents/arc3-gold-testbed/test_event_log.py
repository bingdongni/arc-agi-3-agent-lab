"""Tests for Experiment 16: the append-only, code-queryable event log.

Measured motivation
-------------------
The score charges every environment action and squares the penalty
(``s_k = min(1.15, h_k / a_k) ** 2``), so a fact the agent already has is worth
keeping: re-observing it costs a scored action, re-deriving it costs a request.
The harness used to answer that by *destroying* old sandbox payloads
(``_elide_recoverable_tool_results``) with the advice "re-run a query in the
sandbox: history / transitions / previous_frame still hold this data". That
advice is false for tool payloads -- those globals carry grids and actions only
-- so an elided analysis was unrecoverable.

PRO-LONG (arXiv:2607.20064) measured the alternative on this benchmark: append
every event to a log the agent searches *with code*, never inject the log into
the prompt -> +18 points over a paired baseline, 97.4% best@2. Prime Agent
(arXiv:2608.23552) reaches 95.5% RHAE on the same principle.

These tests pin the invariants that make the swap safe:
  * the log is append-only, monotonic, bounded, and survives a reader that
    misses the eviction window (file fallback);
  * a payload elided from the message history is byte-recoverable from the log
    through the id the stub advertises -- the whole point;
  * the sandbox `log` object round-trips over IPC, and is absent when disabled;
  * query results are capped, so a lookup cannot flood the context;
  * logging failures degrade to previous behaviour instead of aborting a turn.

Run with:
    bash _wsl_test.sh test_event_log.py
"""
from __future__ import annotations

import json
import pathlib
import tempfile

from inference.agent import tool_agent as ta
from inference.agent.event_log import EventLog
from inference.agent.python_tool_sandbox import run_sandboxed_python

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


# ─────────────────────────────────────────────────────────────── log itself


def test_append_and_get() -> None:
    log = EventLog(None)
    a = log.append("observation", "board at step 1")
    b = log.append("tool_result", "analysis output")
    check("seq is monotonic", b > a and a == 1)
    rec = log.get(a)
    check("get returns the record", rec is not None and rec["text"] == "board at step 1")
    check("get reports the kind", rec is not None and rec["kind"] == "observation")
    check("get on an unknown seq is None", log.get(9999) is None)
    check("get tolerates a non-numeric seq", log.get("nonsense") is None)


def test_search_and_recent() -> None:
    log = EventLog(None)
    log.append("observation", "the white key sits at (3,4)")
    log.append("tool_result", "object table: W#1 12px")
    log.append("observation", "the door opened")
    hits = log.search("key")
    check("search finds a substring", len(hits) == 1 and "key" in hits[0]["text"])
    check("search is newest-first", log.search("the")[0]["text"] == "the door opened")
    rx = log.search(r"W#\d+", regex=True)
    check("regex search works", len(rx) == 1 and "W#1" in rx[0]["text"])
    check(
        "an invalid regex falls back to literal",
        log.search("[unclosed", regex=True) == [],
    )
    only = log.search("", kind="observation")
    check("kind filter applies", all(r["kind"] == "observation" for r in only) and len(only) == 2)
    check("recent honours n", len(log.recent(1)) == 1)
    check("recent honours kind", len(log.recent(10, kind="tool_result")) == 1)


def test_bounds_and_file_fallback() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "events.jsonl"
        log = EventLog(path, max_entries=3)
        for i in range(6):
            log.append("observation", f"event {i}")
        check("index is bounded by max_entries", log.stats()["entries_indexed"] == 3)
        check("last_seq tracks everything", log.stats()["last_seq"] == 6)
        check("recent entry is present", log.get(6) is not None)
        # seq 1 fell out of the index; it must still be readable from the file,
        # otherwise a long game silently loses its early history.
        old = log.get(1)
        check(
            "evicted records are still readable from disk",
            old is not None and old["text"] == "event 0",
            f"got {old!r}",
        )


def test_query_caps_output() -> None:
    log = EventLog(None)
    for _ in range(30):
        log.append("tool_result", "x" * 5000)
    hits = log.query(limit=50, max_chars=12000)
    total = sum(len(str(h.get("text", ""))) for h in hits)
    check("total returned text respects the budget", total <= 12000 + 500, f"{total}")
    check("limit is honoured", len(log.query(limit=3)) == 3)


def test_handle_query_dispatch() -> None:
    log = EventLog(None)
    log.append("tool_result", "payload")
    ok = log.handle_query("get", {"seq": 1})
    check("get dispatch", ok.get("ok") and ok["record"]["text"] == "payload")
    search = log.handle_query("search", {"text": "payl"})
    check("search dispatch", search.get("ok") and len(search["records"]) == 1)
    check("recent dispatch", log.handle_query("recent", {"n": 1}).get("ok"))
    check("stats dispatch", "kinds" in log.handle_query("stats", {}).get("stats", {}))
    bad = log.handle_query("nonsense", {})
    check("unknown op is rejected, not raised", bad.get("ok") is False and "unknown" in bad["error"])


def test_log_failure_is_not_fatal() -> None:
    from inference.agent import tool_agent as mod

    agent = object.__new__(mod.ToolAgent)
    agent._event_log = None
    agent._event_log_queries = 0
    agent._event_log_disabled = True
    check("append with no log returns None", agent._log_append("x", "y") is None)
    check(
        "query with no log reports failure instead of raising",
        agent._event_log_query("get", {"seq": 1})["ok"] is False,
    )


# ────────────────────────────────────────── elision is now recoverable, not lossy


def test_elided_payload_is_recoverable() -> None:
    """The core invariant: compaction trades tokens for *retrieval*, not information."""
    log = EventLog(None)

    def recorder(content: str, message: dict) -> int | None:
        return log.append("tool_result_elided", content)

    original = "OBJECT TABLE\n" + "\n".join(f"obj_{i} 4px at (1,{i})" for i in range(400))
    history = [
        {"role": "user", "content": "prompt"},
        {"role": "assistant", "content": "call python"},
        {"role": "tool", "content": original, "tool_call_id": "call_1"},
        # keep_turns=1 means the newest assistant turn survives verbatim
        {"role": "assistant", "content": "next"},
        {"role": "tool", "content": "recent, left alone", "tool_call_id": "call_2"},
    ]
    out, elided = ta.ToolAgent._elide_recoverable_tool_results(
        history, keep_turns=1, min_chars=10, recorder=recorder
    )
    check("exactly the old payload is elided", elided == 1)
    check("the recent payload is untouched", out[4]["content"] == "recent, left alone")

    stub = json.loads(out[2]["content"])
    check("the stub is marked elided", stub.get("elided") is True)
    check("the stub advertises a log id", isinstance(stub.get("seq"), int))
    check(
        "the stub tells the model how to read it back",
        "log.get(" in str(stub.get("recover", "")),
    )
    check("the stub keeps the size for context", stub.get("chars") == len(original))

    recovered = log.get(stub["seq"])
    check("the full payload round-trips", recovered is not None and recovered["text"] == original)


def test_elision_without_a_recorder_stays_honest() -> None:
    """With logging off, the stub must not promise a recovery path that is not there."""
    history = [
        {"role": "assistant", "content": "a"},
        {"role": "tool", "content": "x" * 500, "tool_call_id": "c1"},
        {"role": "assistant", "content": "b"},
    ]
    out, elided = ta.ToolAgent._elide_recoverable_tool_results(
        history, keep_turns=1, min_chars=10, recorder=None
    )
    stub = json.loads(out[1]["content"])
    check("still elides", elided == 1)
    check("no seq when there is no log", "seq" not in stub)
    check(
        "and it says so rather than pointing at history",
        "do NOT hold it" in str(stub.get("recover", "")),
    )


# ──────────────────────────────────────────────────────── sandbox round trip


def test_sandbox_log_round_trip() -> None:
    """`log` must really reach the sandbox and really come back."""
    log = EventLog(None)
    log.append("tool_result", "the key is at (3,4)")

    def handler(op: str, args: dict) -> dict:
        return log.handle_query(op, args)

    code = (
        "hits = log.search('key')\n"
        "result = {'n': len(hits), 'text': hits[0]['text'], 'full': log.get(1)['text'],\n"
        "          'kinds': sorted(log.stats()['kinds'])}\n"
    )
    out = run_sandboxed_python(
        code=code,
        timeout_seconds=30,
        initial_state={"current_frame": None, "history": [], "valid_actions": []},
        action_handler=lambda actions: {},
        log_handler=handler,
    )
    result = out.get("result") or {}
    check("sandbox call succeeded", not out.get("error"), str(out.get("error"))[:120])
    check("search reached the sandbox", result.get("n") == 1)
    check("the text came back", result.get("text") == "the key is at (3,4)")
    check("get(seq) works in the sandbox", result.get("full") == "the key is at (3,4)")
    check("stats is reachable", result.get("kinds") == ["tool_result"])


def test_sandbox_without_log_hides_the_name() -> None:
    """A run with no log must see the same namespace as before, not a broken one."""
    out = run_sandboxed_python(
        code="result = {'has_log': 'log' in dir()}\n",
        timeout_seconds=30,
        initial_state={"current_frame": None, "history": [], "valid_actions": []},
        action_handler=lambda actions: {},
        log_handler=None,
    )
    result = out.get("result") or {}
    check("`log` is absent when disabled", result.get("has_log") is False)


def main() -> int:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n--- {name} ---")
            fn()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): " + ", ".join(FAILURES))
        return 1
    print("all event-log assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

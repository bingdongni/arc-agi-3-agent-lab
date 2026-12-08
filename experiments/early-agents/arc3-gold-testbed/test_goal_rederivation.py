"""Tests for Experiment 10: goal re-derivation at level boundaries.

Measured motivation
-------------------
On the 25 public games level 1 is solved in 16/25 games, level 2 in 3/25, and it
is the *same* 3 games in two runs that differ by 47% in compute. The transcripts
show ~20 requests spent on level 2, so the agent is not short of effort. What it
does is keep pursuing the previous level's goal, which survives the boundary
inside `cross_level_notes` -- the one block the harness deliberately preserves
(it is meant to carry *mechanics*).

These tests pin the invariants that make the fix safe:
  * goal-shaped lines are removed from cross-level notes, mechanics are kept;
  * a boundary retires the goal and arms the re-derivation protocol;
  * the protocol asks for two candidates plus one discriminating observation;
  * committing a real `Goal model:` line retires the protocol;
  * the protocol is time-boxed, not a permanent tax on the turn budget;
  * it is a one-variable switch (off == previous behaviour);
  * it is actually wired into the user prompt (implemented-and-not-wired is a
    failure mode this project has already hit once).

Run with:
    bash _wsl_test.sh test_goal_rederivation.py
"""
from __future__ import annotations

import pathlib
import re

from inference.agent import tool_agent as ta

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'ok  ' if condition else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def _with_enabled(flag: bool):
    class _Ctx:
        def __enter__(self) -> None:
            self._prev = ta._GOAL_REDERIVATION_ENABLED
            ta._GOAL_REDERIVATION_ENABLED = flag

        def __exit__(self, *exc: object) -> None:
            ta._GOAL_REDERIVATION_ENABLED = self._prev

    return _Ctx()


# The exact text measured in the ls20 transcript (level 1 -> 2).
LS20_NOTES = (
    "Player = 5x5 sprite (orange top 2 rows `O` + blue bottom 3 rows `b`); "
    "moves exactly 5 cells per directional key, no-op if blocked.\n"
    "Walkable: `G,W,w,b,O`; blocking: `c` (charcoal bg/obstacles).\n"
    "Goal: collect the white 3px key (`W`), then enter the black box -> level completes.\n"
    "HUD (ignore): bottom yellow bar (timer), red blocks (lives).\n"
    "The box interior is black until the key is taken."
)


def test_strip_removes_goals_keeps_mechanics() -> None:
    kept, removed = ta._strip_goal_assertions(LS20_NOTES)
    check("goal line removed", removed == 1, str(removed))
    check("mechanics line survives", "moves exactly 5 cells" in kept)
    check("walkable line survives", "Walkable" in kept)
    check("HUD line survives", "HUD" in kept)
    check("goal sentence is gone", "white 3px key" not in kept)
    check("flagship phrase gone", "level completes" not in kept)


def test_strip_is_safe_on_empty_and_goal_free_text() -> None:
    check("empty input", ta._strip_goal_assertions("") == ("", 0))
    plain = "Charcoal cells never move.\nThe blue bar is a status readout."
    kept, removed = ta._strip_goal_assertions(plain)
    check("goal-free text untouched", kept == plain and removed == 0, str(removed))


def test_transition_retires_goal_and_arms_protocol() -> None:
    with _with_enabled(True):
        agent = ta.ToolAgent(model="m", base_url="http://127.0.0.1:9/v1", provider="vllm")
        agent._summarized_knowledge["cross_level_notes"] = LS20_NOTES
        agent._summarized_knowledge["goal_model"] = "collect the white key"
        agent._last_step_summary = {"level_transition": True, "level": 2}
        agent._update_summarized_knowledge_from_step_summary()

        check("goal model cleared", agent._summarized_knowledge["goal_model"] == "")
        check(
            "cross-level notes keep the mechanics",
            "moves exactly 5 cells" in agent._summarized_knowledge["cross_level_notes"],
        )
        check(
            "cross-level notes lost the goal",
            "white 3px key" not in agent._summarized_knowledge["cross_level_notes"],
        )
        check("protocol armed", agent._goal_rederivation_turns > 0,
              str(agent._goal_rederivation_turns))
        check("no level owns the goal yet", agent._goal_model_level is None)


def test_protocol_text_asks_for_a_discriminating_hypothesis() -> None:
    with _with_enabled(True):
        agent = ta.ToolAgent(model="m", base_url="http://127.0.0.1:9/v1", provider="vllm")
        agent._summarized_knowledge["cross_level_notes"] = "moves 5 cells per key"
        agent._goal_rederivation_turns = 2
        lines = agent._goal_rederivation_lines()
        text = " ".join(lines)
        check("directive emitted", bool(lines))
        check("retires the previous goal", "retired" in text)
        check("demands >=2 candidates", ">=2 candidate goals" in text)
        check("demands a discriminating observation", "differs between them" in text)
        check("asks for a fresh goal model", "Goal model:" in text)
        check(
            "carried mechanics are quoted, not the goal",
            "moves 5 cells per key" in text and "white 3px key" not in text,
        )
        check("one turn consumed", agent._goal_rederivation_turns == 1,
              str(agent._goal_rederivation_turns))


def test_protocol_is_time_boxed() -> None:
    with _with_enabled(True):
        agent = ta.ToolAgent(model="m", base_url="http://127.0.0.1:9/v1", provider="vllm")
        agent._goal_rederivation_turns = ta._GOAL_REDERIVATION_TURNS
        emitted = 0
        for _ in range(ta._GOAL_REDERIVATION_TURNS + 3):
            if agent._goal_rederivation_lines():
                emitted += 1
        check("emits exactly the configured number of times",
              emitted == ta._GOAL_REDERIVATION_TURNS, f"{emitted}")
        check("never goes negative", agent._goal_rederivation_turns == 0)


def test_committing_a_goal_model_retires_the_protocol() -> None:
    with _with_enabled(True):
        agent = ta.ToolAgent(model="m", base_url="http://127.0.0.1:9/v1", provider="vllm")
        agent._goal_rederivation_turns = 3
        agent._last_step_summary = {"level": 3}
        agent._update_summarized_knowledge_from_assistant(
            "Goal model: drive the mirrored piece onto the yellow gamma.\n"
            "Plan: probe one DOWN move to see whether the mirror tracks."
        )
        check(
            "goal model stored",
            "mirrored piece" in agent._summarized_knowledge.get("goal_model", ""),
        )
        check("protocol retired", agent._goal_rederivation_turns == 0,
              str(agent._goal_rederivation_turns))
        check("goal is owned by level 3", agent._goal_model_level == 3,
              str(agent._goal_model_level))
        check("no directive after committing", agent._goal_rederivation_lines() == [])


def test_switch_off_reproduces_previous_behaviour() -> None:
    with _with_enabled(False):
        agent = ta.ToolAgent(model="m", base_url="http://127.0.0.1:9/v1", provider="vllm")
        agent._summarized_knowledge["cross_level_notes"] = LS20_NOTES
        agent._last_step_summary = {"level_transition": True, "level": 2}
        agent._update_summarized_knowledge_from_step_summary()
        check(
            "notes untouched when off",
            agent._summarized_knowledge["cross_level_notes"] == LS20_NOTES,
        )
        check("protocol not armed when off", agent._goal_rederivation_turns == 0)
        check("directive never emitted when off", agent._goal_rederivation_lines() == [])
        check(
            "carried block keeps its legacy label",
            any(
                "Cross-level notes" in line
                for line in agent._summarized_knowledge_lines()
            ),
        )


def test_directive_is_wired_into_the_user_prompt() -> None:
    """The directive must reach the request, not just exist.

    Implemented-but-unwired is a failure mode this project has already hit, and a
    prompt directive that is never appended is worth exactly zero. The prompt
    builder needs a live frame and sandbox to call directly, so this pins the
    call site structurally instead.
    """
    src = pathlib.Path(ta.__file__).read_text(encoding="utf-8")
    check(
        "prompt builder calls _goal_rederivation_lines",
        re.search(r"lines\.extend\(self\._goal_rederivation_lines\(\)\)", src) is not None,
    )
    check(
        "call sits right after the world-model block is closed",
        re.search(
            r'lines\.append\("end of world model\. "\)'
            r'(?:\s*\n\s*#[^\n]*)*'          # the explanatory comment may run
            r'\s*\n\s*lines\.extend\(self\._goal_rederivation_lines\(\)\)',
            src,
        )
        is not None,
    )


if __name__ == "__main__":
    test_strip_removes_goals_keeps_mechanics()
    test_strip_is_safe_on_empty_and_goal_free_text()
    test_transition_retires_goal_and_arms_protocol()
    test_protocol_text_asks_for_a_discriminating_hypothesis()
    test_protocol_is_time_boxed()
    test_committing_a_goal_model_retires_the_protocol()
    test_switch_off_reproduces_previous_behaviour()
    test_directive_is_wired_into_the_user_prompt()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("all goal-rederivation checks passed")

"""Exercise reviewed Fable hooks in an E-drive sandbox, without loading the agent.

The fixtures demonstrate coverage and semantic counterexamples, not gameplay
performance. Only the embedded standard-library patch/core and added methods
are executed; the original 7,000-line agent is parsed but never imported.
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT.parent / "gold26/notebook-fable/arc3-fable.ipynb"
AGENT = ROOT.parent / "arc3-oct6/taaf/src/ARC3-Inference/inference/agent/tool_agent.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources() -> dict[str, str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    matches = ["".join(c.get("source", [])) for c in notebook["cells"]
               if c.get("cell_type") == "code" and "_FABLE_PATCH_SRC =" in "".join(c.get("source", []))]
    if len(matches) != 1:
        raise ValueError("Expected one reviewed Fable cell")
    result = {}
    for node in ast.parse(matches[0]).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"_FABLE_CORE_SRC", "_FABLE_PATCH_SRC"}:
                result[name] = ast.literal_eval(node.value)
    if len(result) != 2 or any(not isinstance(s, str) for s in result.values()):
        raise ValueError("Fable source constants are missing")
    return result


def grid() -> list[list[int]]:
    return [[0] * 64 for _ in range(64)]


def square_frame(column: int, indicator_color: int) -> list[list[int]]:
    frame = grid()
    for r in range(20, 23):
        for c in range(column, column + 3):
            frame[r][c] = 8
    for r in range(40, 42):
        for c in range(45, 47):
            frame[r][c] = indicator_color
    return frame


def bar_frames(length: int, decrement: int) -> list[list[list[int]]]:
    result = []
    for step in range(4):
        frame = grid()
        frame[2][:length - step * decrement] = [1] * (length - step * decrement)
        result.append(frame)
    return result


def entry(frame, action="UP", level=1):
    return SimpleNamespace(frame=SimpleNamespace(grid=frame, level=level),
                           result={"action_display": action}, action=action)


def probe() -> dict:
    original_sha = sha(AGENT)
    embedded = sources()
    patch_ns = {"__name__": "isolated_fable_patch", "__file__": str(ROOT / "unused_patch.py")}
    core_ns = {"__name__": "isolated_fable_core"}
    exec(compile(embedded["_FABLE_PATCH_SRC"], "reviewed_fable_patch", "exec"), patch_ns)
    exec(compile(embedded["_FABLE_CORE_SRC"], "reviewed_fable_core", "exec"), core_ns)
    core = SimpleNamespace(**core_ns)

    with tempfile.TemporaryDirectory(prefix="fable-probe-", dir=ROOT) as folder:
        sandbox = Path(folder)
        shutil.copyfile(AGENT, sandbox / "tool_agent.py")
        installed = patch_ns["apply"](str(sandbox), embedded["_FABLE_CORE_SRC"])
        if installed != "applied":
            raise ValueError(f"Reviewed installation did not apply: {installed}")
        patched_sha = sha(sandbox / "tool_agent.py")
        repeated = patch_ns["apply"](str(sandbox), embedded["_FABLE_CORE_SRC"])
        if repeated != "already applied" or patched_sha != sha(sandbox / "tool_agent.py"):
            raise ValueError("Patch is not idempotent on a fully patched sandbox")

        tree = ast.parse((sandbox / "tool_agent.py").read_text(encoding="utf-8"))
        agent_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ToolAgent")
        methods = [n for n in agent_class.body if isinstance(n, ast.FunctionDef) and n.name.startswith("_fl_")]
        call_sites = {}
        for owner in agent_class.body:
            if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)) and not owner.name.startswith("_fl_"):
                for node in ast.walk(owner):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.startswith("_fl_"):
                        call_sites.setdefault(node.func.attr, []).append({"owner": owner.name, "line": node.lineno})
        expected = {"_fl_opener_lines", "_fl_forget_pin", "_fl_maybe_pin", "_fl_restore_pinned"}
        if set(call_sites) != expected:
            raise ValueError(f"Unexpected Fable hook call sites: {sorted(call_sites)}")

        selected = ast.Module(body=[ast.ClassDef(name="ProbeAgent", bases=[], keywords=[], body=methods,
                                                decorator_list=[])], type_ignores=[])
        ast.fix_missing_locations(selected)
        namespace = {
            "_get_env_bool": lambda key, default=False: os.environ.get(key, str(int(default))) == "1",
            "_get_env_int": lambda key, default=0: int(os.environ.get(key, default)),
            "os": os, "json": json, "time": time, "log": logging.getLogger("fable_probe"),
        }
        exec(compile(selected, "reviewed_fable_hooks", "exec"), namespace)

        def make_agent():
            agent = namespace["ProbeAgent"]()
            agent._fl_mod = core
            agent._session_runtime_dir = str(sandbox / "fixture_session")
            agent._session_generated_tokens = 50000
            agent._tokens_at_level_start = 0
            agent._history_messages = [{"role": "assistant", "content": "fixture"}]
            agent._current_valid_actions = ["UP"]
            return agent

        fixture_frames = [square_frame(10 + i, [0, 4, 6, 4][i]) for i in range(4)]
        history = [entry(frame, "RESET" if i == 0 else "UP") for i, frame in enumerate(fixture_frames)]
        current = history[-1].frame
        log_path = sandbox / "events.jsonl"
        flags = {"ARC3_FABLE_LAYER": "1", "ARC3_FABLE_EVENTS_AFTER_TOKENS": "15000",
                 "ARC3_FABLE_PIN_TOKENS": "30000", "ARC3_FABLE_PIN_REFRESH_TOKENS": "40000",
                 "ARC3_FABLE_BUDGET_ALERT": "1", "ARC3_FABLE_LAYER_LOG": str(log_path)}
        with patch.dict(os.environ, flags):
            agent = make_agent()
            lines = agent._fl_opener_lines(current, history)
            agent._fl_maybe_pin(current, history)
            restored = agent._fl_restore_pinned([])
            if not lines or len(restored) != 2 or not agent._fl_pinned:
                raise ValueError("Indicator/pin/restore fixtures did not activate")
            pin_text = restored[0]["content"]
            agent._fl_forget_pin()
            if agent._fl_restore_pinned([]):
                raise ValueError("Forget-pin fixture did not clear the pin")
            events = [json.loads(s) for s in log_path.read_text(encoding="utf-8").splitlines()]
            if {"note", "pin"} - {e["kind"] for e in events}:
                raise ValueError("Actual Fable event log lacks expected hook emissions")

            cache_agent = make_agent()
            cache_agent._fl_reset_session()
            first = [entry(f, "RESET" if i == 0 else "UP") for i, f in enumerate(bar_frames(20, 1))]
            second_frames = bar_frames(12, 2)
            second = [entry(f, "RESET" if i == 0 else "UP") for i, f in enumerate(second_frames)]
            old_budget = cache_agent._fl_budget(first, 1)
            cached_new = cache_agent._fl_budget(first + second, 1)
            recomputed_new = core.detect_budget(second_frames)
            stale_cache = cached_new == old_budget and cached_new != recomputed_new
            if not stale_cache:
                raise ValueError("Reset-cache witness no longer reproduces; re-audit this candidate")

            os.environ["ARC3_FABLE_LAYER"] = "0"
            off_agent = make_agent()
            off_lines = off_agent._fl_opener_lines(current, history)
            off_agent._fl_maybe_pin(current, history)
            if off_lines or hasattr(off_agent, "_fl_pinned"):
                raise ValueError("Disabled hooks emitted content in isolated fixture")

        before = grid()
        after = grid()
        after[0][10] = 8
        ledger = core.Ledger(1)
        ledger.feed("UP", {}, before, after)
        key_text = ledger.key_lines()[0]
        level_text = core.build_level_log(ledger, level_tokens=50000, valid_actions=["UP"],
                                          budget_text="", earlier=[])
        witnesses = {
            "edge_pixel_changed_but_counted_as_noop": before != after and ledger.keys["UP"]["noop"] == 1,
            "false_did_nothing_text": "did nothing 1" in key_text,
            "detector_miss_claims_no_indicator_changed": "no action of yours has moved it" in level_text,
            "shrinking_progress_bar_described_as_forced_reset": "the level then resets" in core.budget_alert(recomputed_new, first_time=False),
            "reset_reuses_previous_attempt_budget": stale_cache,
        }
        if not all(witnesses.values()):
            raise ValueError("A semantic witness no longer matches the source; re-audit before using this report")
        details = {"edge_action_summary": key_text,
                   "old_attempt_budget": old_budget, "after_reset_cached_budget": cached_new,
                   "after_reset_recomputed_budget": recomputed_new}

    if original_sha != sha(AGENT):
        raise ValueError("Original agent changed during sandbox probing")
    return {
        "notebook": str(NOTEBOOK), "notebook_sha256": sha(NOTEBOOK),
        "original_agent": str(AGENT), "original_agent_sha256": original_sha,
        "original_agent_unchanged": True,
        "embedded_sha256": {name: hashlib.sha256(src.encode()).hexdigest() for name, src in embedded.items()},
        "sandbox_installation": installed, "sandbox_second_installation": repeated,
        "added_methods": [n.name for n in methods], "static_call_sites": call_sites,
        "isolated_hooks": {"indicator_lines": len(lines), "pin_characters": len(pin_text),
                           "actual_log_kinds": sorted({e["kind"] for e in events}),
                           "restore_and_forget": True, "disabled_hook_no_content": True},
        "semantic_counterexamples": witnesses, "counterexample_details": details,
        "scope": "Reviewed methods with synthetic fixtures; no full agent import, model, GPU, official game, or hidden-mechanism test.",
        "candidate_gameplay_effectiveness": "UNVALIDATED",
        "candidate_eligible_for_submission": False,
    }


def main():
    result = probe()
    target = ROOT / "fable_probe_results.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()

"""CPU transcript-replay testbed for the arc3-gold harness fork.

Drives the *unmodified* solver loop (TAAF inline target -> HarnessSolver ->
ToolAgent -> sandbox -> real offline engine) with a scripted "model" that
replays the LLM responses recorded in a public Kaggle run.  Zero GPU.

What it verifies
----------------
* fidelity: with the Governor in shadow mode the live tool results must match
  the recorded ones (modulo wall-clock fields); any drift is a harness bug or
  a nondeterministic engine.
* governor triggers on real traces: shadow mode logs every decision the
  Governor *would* have made (soft/hard no-action, blind-action, host probe,
  consolidation) so the trigger statistics can be inspected before any GPU is
  spent.
* plumbing of active interventions: with ARC3_GOV_SHADOW=0 the host probes,
  batch caps, workspace and certification paths run for real against the
  engine (the replay diverges from the recording afterwards -- that is
  expected and reported as `drift_after_intervention`).

Usage (inside the venv, see run.sh):
    python replay.py --transcripts DIR --games ft09,tn36 --out RUNDIR [--shadow/--active]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------- transcript parsing
_HEADER_RE = re.compile(r"^--- (?:analysis_step=(\d+) \| )?action=(\d+) \| (\d\d:\d\d:\d\d) \| tool-agent ---$", re.M)
_SECTION_RE = re.compile(r"^\[([A-Z][A-Za-z _:-]+?)\]$", re.M)


@dataclass
class RecordedResponse:
    turn_index: int
    header_action: int
    reasoning: str = ""
    content: str = ""
    tool_codes: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    finish_reason: str = ""


def _split_sections(text: str) -> list[tuple[str, str]]:
    """[(label, body), ...] in order; the turn header is emitted as label '@HEADER'."""
    out: list[tuple[str, str]] = []
    # interleave headers and sections by position
    marks: list[tuple[int, int, str, str]] = []
    for m in _HEADER_RE.finditer(text):
        marks.append((m.start(), m.end(), "@HEADER", m.group(0)))
    for m in _SECTION_RE.finditer(text):
        marks.append((m.start(), m.end(), m.group(1), ""))
    marks.sort()
    for i, (start, end, label, header_text) in enumerate(marks):
        body_end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[end:body_end].strip("\n")
        out.append((label, header_text if label == "@HEADER" else body))
    return out


def _code_from_tool_call(body: str) -> str:
    lines = body.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == "<parameter=code>")
    except StopIteration:
        return ""
    end = None
    for j in range(len(lines) - 1, start, -1):
        if lines[j].strip() == "</parameter>":
            end = j
            break
    if end is None:
        return ""
    return "\n".join(lines[start + 1 : end])


def parse_transcript(path: Path) -> list[RecordedResponse]:
    text = path.read_text(encoding="utf-8", errors="replace")
    responses: list[RecordedResponse] = []
    current: RecordedResponse | None = None
    header_action = 0
    turn_index = 0
    for label, body in _split_sections(text):
        if label == "@HEADER":
            m = _HEADER_RE.match(body)
            header_action = int(m.group(2)) if m else header_action
            turn_index += 1
            continue
        if label == "MODEL RESPONSE META":
            current = RecordedResponse(turn_index=turn_index, header_action=header_action)
            fm = re.search(r"finish_reason:\s*(\S+)", body)
            current.finish_reason = fm.group(1) if fm else ""
            responses.append(current)
            continue
        if current is None:
            continue
        if label == "THINKING":
            current.reasoning = body
        elif label == "ASSISTANT":
            current.content = body
        elif label.startswith("TOOL CALL"):
            current.tool_codes.append(_code_from_tool_call(body))
        elif label.startswith("TOOL RESULT"):
            current.tool_results.append(body)
    return responses


# ----------------------------------------------------------------------------- replay model
_VOLATILE_RE = re.compile(r"^.*(run_elapsed_seconds|time_remaining_seconds).*$", re.M)


def _normalize_result(text: str) -> str:
    text = _VOLATILE_RE.sub("", text or "")
    return "\n".join(ln.rstrip() for ln in text.strip().splitlines() if ln.strip())


@dataclass
class ReplayScript:
    game_id: str
    responses: list[RecordedResponse]
    cursor: int = 0
    exhausted: bool = False
    compared: int = 0
    mismatches: int = 0
    first_mismatch: dict[str, Any] | None = None
    intervened_at: int | None = None
    pending_results: list[str] = field(default_factory=list)

    def next_response(self) -> RecordedResponse | None:
        if self.cursor >= len(self.responses):
            self.exhausted = True
            return None
        resp = self.responses[self.cursor]
        self.cursor += 1
        self.pending_results = list(resp.tool_results)
        return resp


def install(scripts: dict[str, ReplayScript], *, report: dict[str, Any]) -> None:
    """Monkeypatch the harness so the scripted responses drive the loop."""
    import requests

    from inference.agent import tool_agent as ta
    from inference.framework import solver as sv

    original_make_analyzer = sv.HarnessSolver._make_analyzer

    def make_analyzer(self, game, index, local_server=None):
        agent = original_make_analyzer(self, game, index, local_server)
        gid = str(game.game_run.game_id if game.game_run is not None else getattr(game, "env_name", ""))
        script = scripts.get(gid) or scripts.get(gid.split("-")[0])
        agent._replay = script  # noqa: SLF001
        return agent

    sv.HarnessSolver._make_analyzer = make_analyzer

    def chat_completion(self, messages, *, tools, request_timeout_seconds=None):
        script: ReplayScript | None = getattr(self, "_replay", None)
        if script is None:
            raise requests.RequestException("replay: no script for this agent")
        resp = script.next_response()
        if resp is None:
            return ta._ChatCompletionResult(
                message={"role": "assistant", "content": "replay exhausted", "tool_calls": []},
                finish_reason="stop",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
        tool_calls = [
            {
                "id": f"replay-{script.cursor}-{i}",
                "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": code})},
            }
            for i, code in enumerate(resp.tool_codes)
        ]
        message: dict[str, Any] = {"role": "assistant", "content": resp.content or None}
        if resp.reasoning:
            message["reasoning"] = resp.reasoning
        if tool_calls:
            message["tool_calls"] = tool_calls
        return ta._ChatCompletionResult(
            message=message,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )

    ta.ToolAgent._chat_completion = chat_completion

    original_dispatch = ta.ToolAgent._dispatch_tool

    def dispatch_tool(self, state_path, name, arguments):
        result = original_dispatch(self, state_path, name, arguments)
        script: ReplayScript | None = getattr(self, "_replay", None)
        if script is not None and script.pending_results:
            recorded = script.pending_results.pop(0)
            live = ta._render_tool_result_display(result.content)
            script.compared += 1
            if _normalize_result(recorded) != _normalize_result(live):
                script.mismatches += 1
                if script.first_mismatch is None:
                    script.first_mismatch = {
                        "response_index": script.cursor,
                        "turn_index": script.responses[script.cursor - 1].turn_index,
                        "recorded": _normalize_result(recorded)[:600],
                        "live": _normalize_result(live)[:600],
                    }
        return result

    ta.ToolAgent._dispatch_tool = dispatch_tool

    original_probe = ta.ToolAgent._governor_host_probe

    def governor_host_probe(self, state_path, *, append_transcript):
        executed = original_probe(self, state_path, append_transcript=append_transcript)
        script: ReplayScript | None = getattr(self, "_replay", None)
        if executed and script is not None and script.intervened_at is None:
            script.intervened_at = script.cursor
        return executed

    ta.ToolAgent._governor_host_probe = governor_host_probe

    original_should_stop = sv._HarnessGameSession.should_stop

    def should_stop(self):
        if original_should_stop(self):
            return True
        script: ReplayScript | None = getattr(self.analyzer, "_replay", None)
        return bool(script is not None and script.exhausted)

    sv._HarnessGameSession.should_stop = should_stop
    report["patched"] = True


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcripts", required=True, help="dir with <game>-<hash>_p0.txt transcripts")
    parser.add_argument("--games", default="", help="comma list of game id prefixes (default: all found)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--environments-dir", default=os.environ.get("ARC_AGI3_ENV_FILES", ""))
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-runtime-minutes", type=float, default=30.0)
    parser.add_argument("--shadow", action="store_true", help="governor observes only (fidelity run)")
    parser.add_argument("--active", action="store_true", help="governor intervenes (plumbing run)")
    args = parser.parse_args()

    transcripts_dir = Path(args.transcripts)
    files = sorted(transcripts_dir.glob("*_p0.txt")) or sorted(transcripts_dir.glob("*.txt"))
    wanted = [g.strip() for g in args.games.split(",") if g.strip()]
    scripts: dict[str, ReplayScript] = {}
    for path in files:
        gid_full = path.stem.rsplit("_p", 1)[0]
        prefix = gid_full.split("-")[0]
        if wanted and prefix not in wanted and gid_full not in wanted:
            continue
        responses = parse_transcript(path)
        scripts[gid_full] = ReplayScript(game_id=gid_full, responses=responses)
        scripts[prefix] = scripts[gid_full]
    game_ids = sorted({s.game_id for s in scripts.values()})
    if not game_ids:
        print("no transcripts matched", file=sys.stderr)
        sys.exit(2)

    os.environ.setdefault("LOCAL_ANALYZER_MODEL_ID", "replay-model")
    os.environ.setdefault("LOCAL_ANALYZER_BASE_URL", "http://127.0.0.1:9/v1")
    os.environ.setdefault("LOCAL_ANALYZER_YIELD_SECONDS", "0")
    os.environ.setdefault("MULTIMODAL_CONTEXT", "")
    if args.shadow and not args.active:
        os.environ["ARC3_GOV_SHADOW"] = "1"
    elif args.active:
        os.environ["ARC3_GOV_SHADOW"] = "0"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"games": {}, "mode": "active" if args.active else "shadow"}
    install(scripts, report=report)

    from inference.framework import run as harness_run

    argv = [
        "inference-taaf-run",
        "--deployment-target",
        "inline",
        "--environments-dir",
        args.environments_dir,
        "--game",
        ",".join(game_ids),
        "--experiment-dir",
        str(out_dir),
        "--model",
        os.environ["LOCAL_ANALYZER_MODEL_ID"],
        "--concurrent-jobs",
        str(args.concurrency),
        "--max-runtime-minutes",
        str(args.max_runtime_minutes),
        "--deployment-wait",
    ]
    started = time.time()
    saved_argv = sys.argv
    sys.argv = argv
    try:
        harness_run.main()
    finally:
        sys.argv = saved_argv
    elapsed = time.time() - started

    for gid in game_ids:
        script = scripts[gid]
        report["games"][gid] = {
            "responses_recorded": len(script.responses),
            "responses_replayed": script.cursor,
            "exhausted": script.exhausted,
            "tool_results_compared": script.compared,
            "mismatches": script.mismatches,
            "first_mismatch": script.first_mismatch,
            "intervened_at_response": script.intervened_at,
        }
    report["elapsed_seconds"] = round(elapsed, 1)
    (out_dir / "replay_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "games"}, indent=2))
    for gid, g in report["games"].items():
        print(
            f"{gid:16s} replayed {g['responses_replayed']:3d}/{g['responses_recorded']:3d} "
            f"compared={g['tool_results_compared']:3d} mismatches={g['mismatches']:3d} "
            f"intervened_at={g['intervened_at_response']}"
        )


if __name__ == "__main__":
    main()

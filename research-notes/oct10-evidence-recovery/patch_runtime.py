"""Install the evidence hooks atomically using exact, checked source anchors."""
import ast
import hashlib
from pathlib import Path


AGENT_METHOD = '''
    def _evidence_prompt_lines(self, current_frame, history_entries, action_num):
        from inference.agent.evidence_memory import EvidenceIndex, compact_record
        session = str(self._session_runtime_dir)
        if getattr(self, "_evidence_session", None) != session:
            self._evidence_session = session
            self._evidence_index = EvidenceIndex()
            self._evidence_last_turn = None
            self._evidence_no_action_turns = 0
            self._evidence_recovery_seen = set()
        index = self._evidence_index
        index.observe(history_entries)
        level = getattr(current_frame, "level", None)
        attempt = index.attempts.get(level, 0)
        turn = (level, attempt, action_num)
        self._evidence_no_action_turns = (
            self._evidence_no_action_turns + 1
            if turn == self._evidence_last_turn else 0
        )
        self._evidence_last_turn = turn
        lines = []
        if not getattr(self, "_evidence_intro_shown", False):
            lines.append(
                "Python also has evidence_find(action=None, level=None, attempt=None, "
                "outcome=None, bbox=None, color=None, same_visual=None, limit=6, offset=0). "
                "It searches all recorded history, including earlier attempts and levels; "
                "bbox=(r0,c0,r1,c1) is inclusive and color is a letter. Outcomes: changed, "
                "unchanged, reset, game_over, level_completed, run_complete. Each match "
                "includes history_index=i; history[i-1].frame and history[i].frame are "
                "the original before/after evidence. Identical frames can hide different "
                "internal states. Edge pixels are included without assuming HUD semantics."
            )
            self._evidence_intro_shown = True
        records = index.prompt_records(current_frame)
        if records:
            lines.append("Retrieved observations (pixel differences, not inferred rules):")
            lines.extend(compact_record(rec) for rec in records)
            lines.append("Older or regional evidence remains queryable with evidence_find(...).")
        recovery_key = (level, attempt, action_num)
        summary = self._last_step_summary or {}
        triggered = bool(summary.get("game_over")) or self._evidence_no_action_turns >= 3
        if triggered and recovery_key not in self._evidence_recovery_seen:
            self._evidence_recovery_seen.add(recovery_key)
            lines.append(
                "Recovery checkpoint: compare the current mechanism and goal hypothesis "
                "with the recorded before/after evidence. If rival explanations choose "
                "different actions, retrieve the relevant transitions first, then choose "
                "one affordable distinguishing probe with an explicit predicted observable "
                "outcome. Include a different goal interpretation when the old candidates "
                "all disagree with observations. A probe costs actions, state progress and "
                "inference time; a supported route can be executed directly. Reuse retained "
                "functions only after checking their assumptions on this level."
            )
        return lines

'''


SANDBOX_FUNCTION = '''
        evidence_index = EvidenceIndex()

        def evidence_find(**filters):
            evidence_index.observe(runtime_globals.get("history") or [])
            return evidence_index.find(**filters)

'''


def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected 1 anchor, observed {count}")
    return source.replace(old, new, 1)


def transform(agent, sandbox):
    agent = replace_once(agent, "    def _build_user_prompt(\n",
                         AGENT_METHOD + "    def _build_user_prompt(\n", "agent method")
    old = '        return "\\n".join(lines)\n\n    def _tools('
    new = ('        lines.extend(self._evidence_prompt_lines(current_frame, history_entries, action_num))\n'
           '        return "\\n".join(lines)\n\n    def _tools(')
    agent = replace_once(agent, old, new, "prompt hook")
    agent = replace_once(agent, '            self._priority_level_count_warned = False\n',
                         '            self._priority_level_count_warned = False\n'
                         '            self._evidence_intro_shown = False\n', "session hook")
    # Pixel locality is observed; HUD semantics and budget-death classification are hypotheses.
    agent = replace_once(agent,
        '"(usually a timer or remaining-steps bar) - nothing inside the "',
        '"(their meaning is not established) - nothing inside the "', "edge wording")
    start = agent.index('                    "GAME OVER occurred during the previous sequence.')
    end = agent.index('                if _animation_enabled():', start)
    agent = agent[:start] + '''                    "The previous sequence ended the attempt. The current level has "
                    "been automatically reset and previously completed levels are kept. "
                    "history[-1].action is RESET, history[-2].frame is the frame after "
                    "the fatal action, and history[-3].frame is the frame before it. "
                    "Inspect those frames and the last animation for evidence. A bar "
                    "may represent a resource, progress or a different variable; its "
                    "role and any death threshold need observed support. Reconcile "
                    "the fatal transition with the mechanism and goal candidates, "
                    "including unmodeled state and timing, before choosing the next route."
                )
''' + agent[end:]
    old_fatal = '''                        "Apply the BAR RULE above to decide: bar fully depleted in the "
                        "death frame means budget death (shorter route or bar restore "
                        "needed); bar with budget remaining means this action itself was "
                        "fatal and a DIFFERENT approach is required."
'''
    new_fatal = '''                        "This temporal association alone does not establish a cause. "
                        "Use the original transition and earlier comparable evidence "
                        "to distinguish hazard, resource, timing and mechanism hypotheses."
'''
    agent = replace_once(agent, old_fatal, new_fatal, "fatal-cause wording")
    sandbox = replace_once(sandbox, "from inference.utils.grid_utils import ARC_COLOR_CHARS\n",
                           "from inference.utils.grid_utils import ARC_COLOR_CHARS\n"
                           "from inference.agent import evidence_memory as _evidence_memory\n", "sandbox import")
    sandbox = replace_once(sandbox, "    def main():\n", "    __EVIDENCE_SOURCE__\n\n    def main():\n", "bootstrap source")
    sandbox = replace_once(sandbox, "        def _refresh_state(state_payload):\n",
                           SANDBOX_FUNCTION + "        def _refresh_state(state_payload):\n", "sandbox query")
    sandbox = replace_once(sandbox, '            runtime_globals["frame_diff"] = frame_diff\n',
                           '            runtime_globals["frame_diff"] = frame_diff\n'
                           '            runtime_globals["evidence_find"] = evidence_find\n', "query exposure")
    sandbox = replace_once(sandbox, '\n\nlog = logging.getLogger(__name__)\n',
                           '\n_SANDBOX_BOOTSTRAP = _SANDBOX_BOOTSTRAP.replace('
                           '"__EVIDENCE_SOURCE__\\n", inspect.getsource(_evidence_memory))\n'
                           '\nlog = logging.getLogger(__name__)\n', "source expansion")
    ast.parse(agent)
    ast.parse(sandbox)
    return agent, sandbox


def apply(source_root, core_source):
    folder = Path(source_root) / "ARC3-Inference/inference/agent"
    agent_path, sandbox_path = folder / "tool_agent.py", folder / "python_tool_sandbox.py"
    agent, sandbox = agent_path.read_text(encoding="utf-8"), sandbox_path.read_text(encoding="utf-8")
    agent, sandbox = transform(agent, sandbox)
    ast.parse(core_source)
    outputs = {agent_path: agent, sandbox_path: sandbox, folder / "evidence_memory.py": core_source}
    for path, source in outputs.items():
        path.write_text(source, encoding="utf-8")
    return {str(p.name): hashlib.sha256(s.encode("utf-8")).hexdigest() for p, s in outputs.items()}

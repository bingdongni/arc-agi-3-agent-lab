"""Bounded, observation-first memory for one ARC episode.

The notebook only records facts already present in the controller history.  It
never proposes or rejects an action, and model text is kept in a separately
labeled interpretation section so later observations can correct it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from inference.agent.runtime_state import HistoryEntry


@dataclass(frozen=True)
class SolvedLevel:
    level: int
    actions: tuple[str, ...]


@dataclass(frozen=True)
class Interpretation:
    level: int
    text: str


class EpisodeNotebook:
    """Build a bounded prompt snapshot from controller-owned episode history."""

    def __init__(
        self,
        *,
        max_chars: int = 4_000,
        max_action_tail: int = 24,
        max_solved_levels: int = 16,
        max_interpretations: int = 12,
    ) -> None:
        self.max_chars = max(1, int(max_chars))
        self.max_action_tail = max(1, int(max_action_tail))
        self.max_solved_levels = max(1, int(max_solved_levels))
        self.max_interpretations = max(1, int(max_interpretations))
        self._game_id: str | None = None
        self._snapshot = ""
        self._solved: list[SolvedLevel] = []
        self._interpretations: list[Interpretation] = []

    @property
    def snapshot(self) -> str:
        return self._snapshot

    @property
    def solved_levels(self) -> tuple[SolvedLevel, ...]:
        return tuple(self._solved)

    @property
    def interpretations(self) -> tuple[Interpretation, ...]:
        return tuple(self._interpretations)

    def clear(self) -> None:
        self._game_id = None
        self._snapshot = ""
        self._solved = []
        self._interpretations = []

    def sync(
        self,
        history: Iterable[HistoryEntry],
        *,
        current_level: int,
        previous_level: int | None = None,
        model_messages: Iterable[Any] | None = None,
        game_id: str | None = None,
    ) -> str:
        """Reconcile a complete bounded history and return the prompt snapshot."""
        if game_id is not None and self._game_id is not None and str(game_id) != self._game_id:
            self._solved = []
            self._interpretations = []
        if game_id is not None:
            self._game_id = str(game_id)

        entries = list(history or [])
        solved: list[SolvedLevel] = []
        tail: list[str] = []
        prior: HistoryEntry | None = None
        active_level = max(1, int(previous_level or current_level or 1))
        for entry in entries:
            result = dict(getattr(entry, "result", {}) or {})
            action = str(getattr(entry, "action", "") or "").strip()
            action_name = str(result.get("action_name") or "").strip()
            if not action and action_name:
                action = action_name
            upper_action = action.upper()
            automatic_reset = upper_action == "RESET" or (
                bool(result.get("automatic")) and action_name.upper() == "RESET"
            )
            if automatic_reset:
                tail = []
                active_level = max(1, int(getattr(entry.frame, "level", active_level) or active_level))
                prior = entry
                continue
            executed = result.get("executed", True)
            if executed is False or not action:
                prior = entry
                continue

            tail.append(action)
            tail = tail[-self.max_action_tail :]
            frame_level = max(1, int(getattr(entry.frame, "level", active_level) or active_level))
            completed = bool(result.get("level_completed"))
            terminal = bool(result.get("run_complete")) or str(result.get("state") or "").upper() == "WIN"
            if completed or terminal:
                # The frame is post-action.  Attribute the clear to the level
                # immediately before it, even when a terminal WIN keeps the same
                # level number.
                old_level = active_level
                if prior is not None and getattr(prior, "frame", None) is not None:
                    old_level = max(1, int(getattr(prior.frame, "level", old_level) or old_level))
                try:
                    old_level = max(1, int(result.get("level_before", old_level) or old_level))
                except (TypeError, ValueError):
                    pass
                solved.append(SolvedLevel(old_level, tuple(tail)))
                tail = []
                active_level = frame_level
            else:
                active_level = frame_level
            prior = entry

        self._solved = solved[-self.max_solved_levels :]
        self._interpretations = self._collect_interpretations(
            model_messages or (), current_level=max(1, int(current_level or active_level))
        )
        self._snapshot = self._render()
        return self._snapshot

    def _collect_interpretations(
        self, messages: Iterable[Any], *, current_level: int
    ) -> list[Interpretation]:
        found: list[Interpretation] = []
        seen: set[tuple[int, str]] = set()
        for message in messages:
            if isinstance(message, str):
                role, content, level = "assistant", message, current_level
            elif isinstance(message, dict):
                role = str(message.get("role") or "").strip().lower()
                content = message.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        str(part.get("text", "")) for part in content if isinstance(part, dict)
                    )
                try:
                    level = max(1, int(message.get("level", current_level) or current_level))
                except (TypeError, ValueError):
                    level = current_level
            else:
                continue
            if role != "assistant" or not str(content).strip():
                continue
            text = " ".join(str(content).split())
            key = (level, text)
            if key in seen:
                continue
            seen.add(key)
            found.append(Interpretation(level, text))
        return found[-self.max_interpretations :]

    def _render(self) -> str:
        lines: list[str] = []
        if self._solved:
            lines.append("Observed clears (controller history):")
            for record in self._solved:
                lines.append(
                    f"- Level {record.level}: {', '.join(record.actions)} "
                    f"(tail: {len(record.actions)} actions)."
                )
        if self._interpretations:
            lines.append("Model interpretations (hypotheses, not observed rules):")
            for note in self._interpretations:
                lines.append(f"- Level {note.level}: {note.text}")
        if not lines:
            return ""
        text = "\n".join(lines)
        if len(text) <= self.max_chars:
            return text
        # Remove oldest records first, retaining both headings and the newest
        # bounded records. If the headings alone exceed a very small caller cap,
        # the final slice still honors the hard character limit.
        kept = list(lines)
        while len("\n".join(kept)) > self.max_chars:
            removable = next(
                (index for index, line in enumerate(kept) if not line.endswith(":")),
                None,
            )
            if removable is None:
                break
            kept.pop(removable)
        return "\n".join(kept)[: self.max_chars]


__all__ = ["EpisodeNotebook", "Interpretation", "SolvedLevel"]

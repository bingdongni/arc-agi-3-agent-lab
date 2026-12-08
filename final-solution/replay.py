"""Bounded replay diagnostics for archived ARC3 logs and evidence SQLite files.

The log contains completion lines with a public game id but no pass id.  Pass
identity therefore comes only from each SQLite filename; completion order is
never used as a pass assignment.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator, TextIO


COUNTERFACTUAL_LIMITATION = (
    "Observed replay is descriptive only and cannot estimate a counterfactual policy score."
)


@dataclass(frozen=True)
class FinishedRecord:
    game_id: str
    state: str
    completed_levels: int
    total_levels: int
    score: float
    actions: int
    tokens: int | None
    per_level: tuple[tuple[int, int], ...]
    stream_name: str | None
    time: float | None
    pass_index: int | None = None
    identity_source: str = "log_game_only"


@dataclass(frozen=True)
class SessionIdentity:
    game_id: str
    pass_index: int
    filename: str


@dataclass(frozen=True)
class SQLiteSummary:
    identity: SessionIdentity
    counts: dict[str, int]
    levels: dict[str, int]
    actions: dict[str, int]
    status_counts: dict[str, int]
    attempts: int
    attempt_repeats: int
    failures: int
    failure_repeats: int
    coverage: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["identity"] = asdict(self.identity)
        return value


# This expression accepts the observed archive format while tolerating lines
# that omit token or per-level details.
_FINISHED_RE = re.compile(
    r"^\[finished\]\s+(?P<game>\S+)\s+state=(?P<state>\S+)\s+"
    r"level=(?P<completed>\d+)/(?P<total>\d+)\s+score=(?P<score>[-+]?\d+(?:\.\d+)?)\s+"
    r"actions=(?P<actions>\d+)(?:\s+tokens=(?P<tokens>\d+))?"
    r"(?:\s+per-level=(?P<per_level>\S+))?"
)


def _open_text(source: str | Path | TextIO | BinaryIO):
    if hasattr(source, "read"):
        return source, False
    return open(Path(source), "r", encoding="utf-8", newline=""), True


def _iter_json_values(stream: TextIO, chunk_size: int = 64 * 1024) -> Iterator[Any]:
    """Yield JSON values from an array, NDJSON, or concatenated JSON stream."""
    decoder = json.JSONDecoder()
    buffer = ""
    eof = False
    mode: str | None = None
    index = 0
    array_done = False
    array_expect_value = True
    array_has_value = False

    while True:
        if not eof:
            chunk = stream.read(chunk_size)
            if chunk:
                if isinstance(chunk, bytes):
                    chunk = chunk.decode("utf-8")
                buffer += chunk
            else:
                eof = True
        progressed = False
        while True:
            while index < len(buffer) and buffer[index].isspace():
                index += 1
            if mode is None:
                if index >= len(buffer):
                    break
                mode = "array" if buffer[index] == "[" else "stream"
                if mode == "array":
                    index += 1
                    progressed = True
                    continue
            if mode == "array":
                if array_done:
                    if index < len(buffer) and not buffer[index:].strip():
                        index = len(buffer)
                        progressed = True
                        break
                    if index < len(buffer):
                        raise ValueError("trailing content after JSON array log")
                while index < len(buffer) and buffer[index].isspace():
                    index += 1
                if index >= len(buffer):
                    break
                if array_expect_value:
                    if buffer[index] == "]":
                        if array_has_value:
                            raise ValueError("trailing comma in JSON array log")
                        index += 1
                        array_done = True
                        progressed = True
                        break
                    if buffer[index] == ",":
                        raise ValueError("unexpected comma in JSON array log")
                else:
                    if buffer[index] == "]":
                        index += 1
                        array_done = True
                        progressed = True
                        break
                    if buffer[index] != ",":
                        raise ValueError("expected comma in JSON array log")
                    index += 1
                    array_expect_value = True
                    progressed = True
                    continue
            if index >= len(buffer):
                break
            try:
                value, end = decoder.raw_decode(buffer, index)
            except json.JSONDecodeError:
                break
            yield value
            index = end
            progressed = True
            if mode == "array":
                array_expect_value = False
                array_has_value = True
            if mode == "stream":
                # Whitespace is consumed on the next iteration; values may be
                # newline-delimited or simply adjacent.
                continue
        if index:
            buffer = buffer[index:]
            index = 0
        if eof:
            if mode == "array" and not array_done:
                raise ValueError("truncated JSON array log")
            elif buffer.strip():
                raise ValueError("trailing or malformed JSON stream")
            return
        if not progressed:
            continue


def iter_log_objects(source: str | Path | TextIO | BinaryIO) -> Iterator[dict[str, Any]]:
    stream, close = _open_text(source)
    try:
        for value in _iter_json_values(stream):
            if isinstance(value, dict):
                yield value
    finally:
        if close:
            stream.close()


def _parse_finished_line(line: str, stream_name: str | None, timestamp: float | None) -> FinishedRecord | None:
    match = _FINISHED_RE.search(line.strip())
    if not match:
        return None
    groups = match.groupdict()
    per_level: list[tuple[int, int]] = []
    for item in (groups.get("per_level") or "").split(","):
        if "/" in item:
            left, right = item.split("/", 1)
            try:
                per_level.append((int(left), int(right)))
            except ValueError:
                pass
    return FinishedRecord(
        game_id=groups["game"], state=groups["state"],
        completed_levels=int(groups["completed"]), total_levels=int(groups["total"]),
        score=float(groups["score"]), actions=int(groups["actions"]),
        tokens=int(groups["tokens"]) if groups.get("tokens") else None,
        per_level=tuple(per_level), stream_name=stream_name, time=timestamp,
    )


def iter_finished_records(source: str | Path | TextIO | BinaryIO) -> Iterator[FinishedRecord]:
    for obj in iter_log_objects(source):
        data = obj.get("data", "")
        if isinstance(data, list):
            data = "".join(str(item) for item in data)
        if isinstance(data, bytes):
            data = data.decode("utf-8", "replace")
        if not isinstance(data, str) or "[finished]" not in data:
            continue
        for line in data.splitlines():
            record = _parse_finished_line(line, obj.get("stream_name"), obj.get("time"))
            if record is not None:
                yield record


def _identity(path: Path) -> SessionIdentity:
    match = re.match(r"(?P<game>.+?)_p(?P<pass>\d+)(?:_|$)", path.name)
    if not match:
        raise ValueError(f"SQLite filename does not encode game/pass identity: {path.name}")
    return SessionIdentity(match.group("game"), int(match.group("pass")), path.name)


def inspect_sqlite(path: str | Path) -> SQLiteSummary:
    """Read one SQLite DB at a time and retain only aggregate diagnostics."""
    db_path = Path(path)
    identity = _identity(db_path)
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        counts = {}
        for table in ("transitions", "frames", "occurrences", "events"):
            counts[table] = int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        rows = con.execute(
            "SELECT action, action_num, level_before, level_after, attempt_before, attempt_after, status_before, status_after FROM transitions ORDER BY id"
        )
        actions = Counter(); levels = Counter(); statuses = Counter(); attempts = 0; failures = 0
        for action, action_num, level_before, level_after, attempt_before, attempt_after, status_before, status_after in rows:
            if action is not None and str(action).upper() not in {"RESET", "NONE"}:
                actions[str(action)] += 1
            levels[str(level_after)] += 1
            statuses[str(status_after)] += 1
            attempts = max(attempts, int(attempt_after), int(attempt_before))
            if str(status_after).upper() in {"GAVE_UP", "GAME_OVER", "FAILED", "ERROR"}:
                failures += 1
        counts["actions"] = sum(actions.values())
        coverage = {
            "transition_frame_occurrence_ratio": (counts["occurrences"] / counts["transitions"] if counts["transitions"] else 0.0),
            "frame_reference_ratio": (counts["occurrences"] / counts["frames"] if counts["frames"] else 0.0),
        }
        if counts["transitions"]:
            attempts += 1
        return SQLiteSummary(
            identity, counts, dict(levels), dict(actions), dict(statuses),
            attempts, max(0, attempts - 1), failures, max(0, failures - 1), coverage,
        )
    finally:
        con.close()


def iter_sqlite_summaries(directory: str | Path) -> Iterator[SQLiteSummary]:
    for path in sorted(Path(directory).glob("*.sqlite")):
        yield inspect_sqlite(path)


def audit_replays(log_path: str | Path | None = None, sqlite_dir: str | Path | None = None) -> dict[str, Any]:
    finished = list(iter_finished_records(log_path)) if log_path is not None else []
    log_counts = Counter(record.game_id for record in finished)
    sessions = []
    sqlite_game_counts = Counter()
    aggregate = {
        "session_count": 0,
        "distinct_games": 0,
        "transitions": 0,
        "actions": 0,
        "attempts": 0,
        "failures": 0,
        "frames": 0,
        "occurrences": 0,
        "events": 0,
    }
    if sqlite_dir is not None:
        for summary in iter_sqlite_summaries(sqlite_dir):
            sessions.append(summary.to_dict())
            sqlite_game_counts[summary.identity.game_id] += 1
            aggregate["session_count"] += 1
            aggregate["transitions"] += summary.counts.get("transitions", 0)
            aggregate["actions"] += summary.counts.get("actions", 0)
            aggregate["attempts"] += summary.attempts
            aggregate["failures"] += summary.failures
            aggregate["frames"] += summary.counts.get("frames", 0)
            aggregate["occurrences"] += summary.counts.get("occurrences", 0)
            aggregate["events"] += summary.counts.get("events", 0)
    aggregate["distinct_games"] = len(sqlite_game_counts)
    aggregate["occurrence_frame_ratio"] = (
        aggregate["occurrences"] / aggregate["frames"] if aggregate["frames"] else 0.0
    )
    log_games = set(log_counts)
    sqlite_games = set(sqlite_game_counts)
    game_alignment = []
    for game_id in sorted(log_games | sqlite_games):
        log_count = log_counts.get(game_id, 0)
        pass_ids = sorted(
            int(session["identity"]["pass_index"])
            for session in sessions
            if session["identity"]["game_id"] == game_id
        )
        session_count = len(pass_ids)
        if log_count and session_count:
            status = "matched_game_ambiguous_pass"
        elif log_count:
            status = "unmatched_log"
        else:
            status = "unmatched_sqlite"
        game_alignment.append({
            "game_id": game_id,
            "log_record_count": log_count,
            "sqlite_session_count": session_count,
            "pass_ids": pass_ids,
            "status": status,
        })
    return {
        "finished_records": [asdict(record) for record in finished],
        "sessions": sessions,
        "counts": {"finished_records": len(finished), "sqlite_sessions": len(sessions)},
        "alignment": {
            "log_game_ids": sorted(log_games),
            "sqlite_game_ids": sorted(sqlite_games),
            "unmatched_log_games": sorted(log_games - sqlite_games),
            "unmatched_sqlite_games": sorted(sqlite_games - log_games),
            "ambiguous_log_games": sorted(game for game, count in log_counts.items() if count > 1),
        },
        "game_alignment": game_alignment,
        "coverage": aggregate,
        "identity": "Log records expose game id only; exact game/pass identity comes from SQLite filenames. Completion order is not pass identity.",
        "limitation": COUNTERFACTUAL_LIMITATION,
    }


parse_log = iter_finished_records
summarize_sqlite = inspect_sqlite

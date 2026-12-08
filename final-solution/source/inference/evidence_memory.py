from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import struct
import threading
import zlib
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable, Sequence

Grid = tuple[tuple[int, ...], ...]

_VERSION = 1
_MAX_SIDE = 64
_HEADER = struct.Struct(">BHH")
_RUN = struct.Struct(">BH")
_MAX_RAW_SIZE = _HEADER.size + 3 * _MAX_SIDE * _MAX_SIDE
_CHANNELS = {"initial", "before", "response", "after"}


def evidence_memory_enabled() -> bool:
    return os.environ.get("ARC3_EVIDENCE_MEMORY", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class EvidenceError(RuntimeError):
    pass


class EvidenceValidationError(EvidenceError, ValueError):
    pass


class EvidenceCapacityError(EvidenceError):
    pass


@dataclass(frozen=True)
class FrameRef:
    transition_id: int
    channel: str
    ordinal: int
    frame_hash: str


def normalize_grid(raw: Sequence[Sequence[int]]) -> Grid:
    if not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= _MAX_SIDE:
        raise EvidenceValidationError("grid must contain 1..64 rows")
    width: int | None = None
    rows: list[tuple[int, ...]] = []
    for raw_row in raw:
        if not isinstance(raw_row, (list, tuple)):
            raise EvidenceValidationError("grid rows must be sequences")
        if width is None:
            width = len(raw_row)
            if not 1 <= width <= _MAX_SIDE:
                raise EvidenceValidationError("grid must contain 1..64 columns")
        if len(raw_row) != width:
            raise EvidenceValidationError("grid must be rectangular")
        row: list[int] = []
        for value in raw_row:
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise EvidenceValidationError("grid values must be integers")
            color = int(value)
            if not 0 <= color <= 15:
                raise EvidenceValidationError("grid colors must be in 0..15")
            row.append(color)
        rows.append(tuple(row))
    return tuple(rows)


def _encode_rle(grid: Grid) -> bytes:
    height = len(grid)
    width = len(grid[0])
    output = bytearray(_HEADER.pack(_VERSION, width, height))
    flat = [value for row in grid for value in row]
    start = 0
    while start < len(flat):
        value = flat[start]
        end = start + 1
        while end < len(flat) and flat[end] == value:
            end += 1
        output.extend(_RUN.pack(value, end - start))
        start = end
    return bytes(output)


def encode_frame(grid: Grid) -> bytes:
    return zlib.compress(_encode_rle(normalize_grid(grid)), level=6)


def _decompress_strict(payload: bytes) -> bytes:
    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(payload, _MAX_RAW_SIZE + 1)
        if len(raw) > _MAX_RAW_SIZE or decompressor.unconsumed_tail:
            raise EvidenceValidationError("encoded frame exceeds size bound")
        raw += decompressor.flush()
    except zlib.error as exc:
        raise EvidenceValidationError("invalid compressed frame") from exc
    if not decompressor.eof or decompressor.unused_data:
        raise EvidenceValidationError("compressed frame is truncated or has trailing data")
    if len(raw) > _MAX_RAW_SIZE:
        raise EvidenceValidationError("decoded frame exceeds size bound")
    return raw


def _decode_rle(raw: bytes) -> Grid:
    if len(raw) < _HEADER.size + _RUN.size:
        raise EvidenceValidationError("encoded frame is too short")
    version, width, height = _HEADER.unpack_from(raw)
    if version != _VERSION:
        raise EvidenceValidationError("unsupported frame encoding")
    if not 1 <= width <= _MAX_SIDE or not 1 <= height <= _MAX_SIDE:
        raise EvidenceValidationError("invalid frame dimensions")
    expected = width * height
    values: list[int] = []
    offset = _HEADER.size
    previous = -1
    while offset < len(raw):
        if offset + _RUN.size > len(raw):
            raise EvidenceValidationError("truncated frame run")
        value, count = _RUN.unpack_from(raw, offset)
        offset += _RUN.size
        if value > 15 or count == 0:
            raise EvidenceValidationError("invalid frame run")
        if value == previous:
            raise EvidenceValidationError("non-canonical adjacent frame runs")
        if len(values) + count > expected:
            raise EvidenceValidationError("frame runs exceed dimensions")
        values.extend([value] * count)
        previous = value
    if len(values) != expected:
        raise EvidenceValidationError("frame runs do not match dimensions")
    return tuple(
        tuple(values[row * width : (row + 1) * width])
        for row in range(height)
    )


def frame_digest(grid: Grid) -> str:
    return hashlib.sha256(_encode_rle(grid)).hexdigest()


def decode_frame(
    payload: bytes,
    *,
    width: int,
    height: int,
    expected_hash: str,
) -> Grid:
    grid = _decode_rle(_decompress_strict(payload))
    if (len(grid[0]), len(grid)) != (width, height):
        raise EvidenceValidationError("stored frame dimensions disagree")
    if frame_digest(grid) != expected_hash:
        raise EvidenceValidationError("stored frame hash disagrees")
    return grid


def crop_grid(grid: Grid, crop: Sequence[int] | None) -> Grid:
    normalized = normalize_grid(grid)
    if crop is None:
        return normalized
    if not isinstance(crop, (list, tuple)) or len(crop) != 4:
        raise EvidenceValidationError("crop must be [top, left, bottom, right]")
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in crop):
        raise EvidenceValidationError("crop coordinates must be integers")
    top, left, bottom, right = (int(value) for value in crop)
    if not 0 <= top <= bottom < len(normalized):
        raise EvidenceValidationError("crop rows are out of bounds")
    if not 0 <= left <= right < len(normalized[0]):
        raise EvidenceValidationError("crop columns are out of bounds")
    return tuple(row[left : right + 1] for row in normalized[top : bottom + 1])


def _json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _diff(before: Grid, after: Grid) -> dict[str, Any]:
    before_height = len(before)
    before_width = len(before[0])
    after_height = len(after)
    after_width = len(after[0])
    changed: list[tuple[int, int]] = []
    for row in range(max(before_height, after_height)):
        for col in range(max(before_width, after_width)):
            old = before[row][col] if row < before_height and col < before_width else None
            new = after[row][col] if row < after_height and col < after_width else None
            if old != new:
                changed.append((row, col))
    bbox = None
    if changed:
        rows = [point[0] for point in changed]
        cols = [point[1] for point in changed]
        bbox = [min(rows), min(cols), max(rows), max(cols)]
    return {
        "after_shape": [after_width, after_height],
        "before_shape": [before_width, before_height],
        "bbox": bbox,
        "changed_cells": len(changed),
    }


class EvidenceMemory:
    _storage_lock = threading.Lock()

    def __init__(
        self,
        path: Path,
        *,
        max_db_bytes: int = 512 * 1024 * 1024,
        min_free_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if max_db_bytes <= 0 or min_free_bytes < 0:
            raise ValueError("invalid storage limits")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._max_db_bytes = max_db_bytes
        self._min_free_bytes = min_free_bytes
        self._closed = False
        self._conn = sqlite3.connect(self.path, timeout=30.0)
        try:
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA recursive_triggers=ON")
            self._conn.execute("PRAGMA journal_mode=DELETE")
            self._conn.execute("PRAGMA synchronous=FULL")
            with self._storage_lock:
                self._create_schema()
        except BaseException:
            self._conn.close()
            self._closed = True
            raise

    def _create_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                hash TEXT PRIMARY KEY,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                payload BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS transitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT,
                action_data TEXT,
                action_num INTEGER NOT NULL,
                automatic INTEGER NOT NULL,
                level_before INTEGER NOT NULL,
                level_after INTEGER NOT NULL,
                attempt_before INTEGER NOT NULL,
                attempt_after INTEGER NOT NULL,
                status_before TEXT NOT NULL,
                status_after TEXT NOT NULL,
                available_actions TEXT NOT NULL,
                before_hash TEXT,
                after_hash TEXT NOT NULL,
                diff TEXT NOT NULL,
                created_ns INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS occurrences (
                transition_id INTEGER NOT NULL REFERENCES transitions(id),
                channel TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                frame_hash TEXT NOT NULL REFERENCES frames(hash),
                PRIMARY KEY (transition_id, channel, ordinal)
            );
            CREATE INDEX IF NOT EXISTS transitions_lookup
                ON transitions(id, level_before, action, before_hash);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_ns INTEGER NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS frames_no_update
                BEFORE UPDATE ON frames BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS frames_no_delete
                BEFORE DELETE ON frames BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS transitions_no_update
                BEFORE UPDATE ON transitions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS transitions_no_delete
                BEFORE DELETE ON transitions BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS occurrences_no_update
                BEFORE UPDATE ON occurrences BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS occurrences_no_delete
                BEFORE DELETE ON occurrences BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS events_no_update
                BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            CREATE TRIGGER IF NOT EXISTS events_no_delete
                BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
            """
        )
        self._conn.commit()

    def __enter__(self) -> EvidenceMemory:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise EvidenceError("evidence memory is closed")

    def _check_writable(self) -> None:
        self._check_open()
        if self._conn.in_transaction:
            raise EvidenceError("nested evidence transactions are not supported")

    def close(self) -> None:
        if not self._closed:
            self._conn.close()
            self._closed = True

    def _check_capacity(self, incoming_bytes: int) -> None:
        required = max(64 * 1024, 2 * incoming_bytes + 16 * 1024)
        current = self.path.stat().st_size if self.path.exists() else 0
        if current + required > self._max_db_bytes:
            raise EvidenceCapacityError("evidence database quota exceeded")
        if shutil.disk_usage(self.path.parent).free - required < self._min_free_bytes:
            raise EvidenceCapacityError("insufficient free space for evidence")

    def _insert_frame(self, grid: Grid) -> tuple[str, int]:
        digest = frame_digest(grid)
        payload = encode_frame(grid)
        self._conn.execute(
            "INSERT OR IGNORE INTO frames(hash, width, height, payload) VALUES (?, ?, ?, ?)",
            (digest, len(grid[0]), len(grid), payload),
        )
        return digest, len(payload)

    def _insert_occurrences(
        self,
        transition_id: int,
        channel: str,
        frames: Iterable[Grid],
    ) -> None:
        if channel not in _CHANNELS:
            raise EvidenceValidationError("unknown frame channel")
        self._conn.executemany(
            "INSERT INTO occurrences(transition_id, channel, ordinal, frame_hash) VALUES (?, ?, ?, ?)",
            (
                (transition_id, channel, ordinal, frame_digest(grid))
                for ordinal, grid in enumerate(frames)
            ),
        )

    def record_initial(
        self,
        *,
        frames: Sequence[Sequence[Sequence[int]]],
        level: int,
        attempt: int,
        status: str,
        available_actions: Sequence[str],
        created_ns: int,
    ) -> int:
        self._check_writable()
        normalized = [normalize_grid(frame) for frame in frames]
        if not normalized:
            raise EvidenceValidationError("initial evidence requires frames")
        if level < 1 or attempt < 0:
            raise EvidenceValidationError("invalid level or attempt")
        payloads = [encode_frame(frame) for frame in normalized]
        after_hash = frame_digest(normalized[-1])
        with self._storage_lock:
            self._check_capacity(sum(map(len, payloads)))
            with self._conn:
                cursor = self._conn.execute(
                    """
                    INSERT INTO transitions(
                        action, action_data, action_num, automatic,
                        level_before, level_after, attempt_before, attempt_after,
                        status_before, status_after, available_actions,
                        before_hash, after_hash, diff, created_ns
                    ) VALUES (NULL, NULL, 0, 1, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                    """,
                    (
                        level,
                        level,
                        attempt,
                        attempt,
                        status,
                        status,
                        _json(list(available_actions)),
                        after_hash,
                        _json({"initial": True}),
                        created_ns,
                    ),
                )
                transition_id = int(cursor.lastrowid)
                for frame in normalized:
                    self._insert_frame(frame)
                self._insert_occurrences(transition_id, "initial", normalized)
        return transition_id

    def append_transition(
        self,
        *,
        before: Sequence[Sequence[int]],
        response_frames: Sequence[Sequence[Sequence[int]]],
        after: Sequence[Sequence[int]],
        action: str,
        action_data: Any,
        action_num: int,
        automatic: bool,
        level_before: int,
        level_after: int,
        attempt_before: int,
        attempt_after: int,
        status_before: str,
        status_after: str,
        available_actions: Sequence[str],
        created_ns: int,
    ) -> int:
        self._check_writable()
        before_grid = normalize_grid(before)
        response = [normalize_grid(frame) for frame in response_frames]
        after_grid = normalize_grid(after)
        if not response:
            raise EvidenceValidationError("transition requires response frames")
        if not action or action_num < 0:
            raise EvidenceValidationError("invalid action")
        if min(level_before, level_after) < 1 or min(attempt_before, attempt_after) < 0:
            raise EvidenceValidationError("invalid level or attempt")
        payloads = [encode_frame(frame) for frame in [before_grid, *response, after_grid]]
        with self._storage_lock:
            self._check_capacity(sum(map(len, payloads)))
            with self._conn:
                cursor = self._conn.execute(
                    """
                    INSERT INTO transitions(
                        action, action_data, action_num, automatic,
                        level_before, level_after, attempt_before, attempt_after,
                        status_before, status_after, available_actions,
                        before_hash, after_hash, diff, created_ns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        action,
                        _json(action_data),
                        action_num,
                        int(automatic),
                        level_before,
                        level_after,
                        attempt_before,
                        attempt_after,
                        status_before,
                        status_after,
                        _json(list(available_actions)),
                        frame_digest(before_grid),
                        frame_digest(after_grid),
                        _json(_diff(before_grid, after_grid)),
                        created_ns,
                    ),
                )
                transition_id = int(cursor.lastrowid)
                for frame in [before_grid, *response, after_grid]:
                    self._insert_frame(frame)
                self._insert_occurrences(transition_id, "before", [before_grid])
                self._insert_occurrences(transition_id, "response", response)
                self._insert_occurrences(transition_id, "after", [after_grid])
        return transition_id

    def latest_id(self) -> int:
        self._check_open()
        row = self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM transitions").fetchone()
        return int(row[0])

    def _validate_visibility(self, transition_id: int, visible_through: int) -> None:
        if transition_id < 1 or visible_through < 0:
            raise EvidenceValidationError("invalid evidence identifier")
        if transition_id > visible_through:
            raise EvidenceValidationError("future evidence requested")
        if visible_through > self.latest_id():
            raise EvidenceValidationError("visibility exceeds recorded evidence")

    def inspect_transition(self, transition_id: int, *, visible_through: int) -> dict[str, Any]:
        self._check_open()
        self._validate_visibility(transition_id, visible_through)
        row = self._conn.execute(
            "SELECT * FROM transitions WHERE id=?",
            (transition_id,),
        ).fetchone()
        if row is None:
            raise EvidenceValidationError("unknown transition")
        columns = [item[0] for item in self._conn.execute("SELECT * FROM transitions LIMIT 0").description]
        record = dict(zip(columns, row, strict=True))
        for key in ("action_data", "available_actions", "diff"):
            raw_value = record[key]
            record[key] = json.loads(raw_value) if raw_value is not None else None
        record["automatic"] = bool(record["automatic"])
        occurrences = self._conn.execute(
            """
            SELECT channel, ordinal, frame_hash FROM occurrences
            WHERE transition_id=? ORDER BY channel, ordinal
            """,
            (transition_id,),
        ).fetchall()
        record["frames"] = [
            {"channel": channel, "ordinal": ordinal, "hash": digest}
            for channel, ordinal, digest in occurrences
        ]
        return record

    def search(
        self,
        *,
        visible_through: int,
        action: str | None = None,
        level: int | None = None,
        before_hash: str | None = None,
        status: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        self._check_open()
        if not 0 <= visible_through <= self.latest_id():
            raise EvidenceValidationError("invalid visibility boundary")
        if not 1 <= limit <= 20:
            raise EvidenceValidationError("search limit must be in 1..20")
        if visible_through == 0:
            return []
        clauses = ["id <= ?"]
        parameters: list[Any] = [visible_through]
        for column, value in (
            ("action", action),
            ("level_before", level),
            ("before_hash", before_hash),
            ("status_after", status),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                parameters.append(value)
        rows = self._conn.execute(
            f"SELECT id FROM transitions WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?",
            (*parameters, limit),
        ).fetchall()
        return [self.inspect_transition(int(row[0]), visible_through=visible_through) for row in rows]

    def get_frame(
        self,
        transition_id: int,
        *,
        channel: str,
        ordinal: int,
        visible_through: int,
    ) -> Grid:
        self._check_open()
        self._validate_visibility(transition_id, visible_through)
        if channel not in _CHANNELS or ordinal < 0:
            raise EvidenceValidationError("invalid frame reference")
        row = self._conn.execute(
            """
            SELECT f.width, f.height, f.payload, f.hash
            FROM occurrences o JOIN frames f ON f.hash=o.frame_hash
            WHERE o.transition_id=? AND o.channel=? AND o.ordinal=?
            """,
            (transition_id, channel, ordinal),
        ).fetchone()
        if row is None:
            raise EvidenceValidationError("unknown frame")
        width, height, payload, digest = row
        return decode_frame(payload, width=width, height=height, expected_hash=digest)

    def read_pixels(
        self,
        transition_id: int,
        *,
        channel: str,
        ordinal: int,
        points: Sequence[tuple[int, int]],
        visible_through: int,
    ) -> list[int]:
        grid = self.get_frame(
            transition_id,
            channel=channel,
            ordinal=ordinal,
            visible_through=visible_through,
        )
        values: list[int] = []
        for row, col in points:
            if not 0 <= row < len(grid) or not 0 <= col < len(grid[0]):
                raise EvidenceValidationError("pixel coordinate out of bounds")
            values.append(grid[row][col])
        return values

    def record_event(self, kind: str, payload: Any, *, created_ns: int) -> int:
        self._check_writable()
        if not kind:
            raise EvidenceValidationError("event kind is required")
        encoded = _json(payload)
        with self._storage_lock:
            self._check_capacity(len(encoded))
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO events(kind, payload, created_ns) VALUES (?, ?, ?)",
                    (kind, encoded, created_ns),
                )
                return int(cursor.lastrowid)

    def list_events(self, *, limit: int = 1000) -> list[dict[str, Any]]:
        self._check_open()
        if not 1 <= limit <= 10000:
            raise EvidenceValidationError("event limit must be in 1..10000")
        rows = self._conn.execute(
            "SELECT id, kind, payload, created_ns FROM events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": int(event_id),
                "kind": kind,
                "payload": json.loads(payload),
                "created_ns": int(created_ns),
            }
            for event_id, kind, payload, created_ns in rows
        ]

    def verify_integrity(self) -> None:
        self._check_open()
        violations = self._conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise EvidenceError("evidence foreign key violation")
        rows = self._conn.execute(
            "SELECT hash, width, height, payload FROM frames ORDER BY hash"
        ).fetchall()
        for digest, width, height, payload in rows:
            decode_frame(payload, width=width, height=height, expected_hash=digest)

    def semantic_digest(self) -> str:
        self._check_open()
        digest = hashlib.sha256()
        for transition_id in range(1, self.latest_id() + 1):
            record = self.inspect_transition(transition_id, visible_through=self.latest_id())
            record.pop("created_ns", None)
            digest.update(_json(record).encode("utf-8"))
        return digest.hexdigest()

    def stats(self) -> dict[str, int]:
        self._check_open()
        transitions = self._conn.execute("SELECT COUNT(*) FROM transitions").fetchone()[0]
        frames = self._conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
        occurrences = self._conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
        return {
            "bytes": self.path.stat().st_size,
            "frames": int(frames),
            "occurrences": int(occurrences),
            "transitions": int(transitions),
        }

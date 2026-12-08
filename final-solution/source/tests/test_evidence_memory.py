from __future__ import annotations

import os
import random
import sqlite3
import struct
import tempfile
import threading
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from inference.evidence_memory import (
    EvidenceCapacityError,
    EvidenceError,
    EvidenceMemory,
    EvidenceValidationError,
    crop_grid,
    decode_frame,
    encode_frame,
    evidence_memory_enabled,
    frame_digest,
    normalize_grid,
)


def grid(width: int = 4, height: int = 4, offset: int = 0) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple((row * width + col + offset) % 16 for col in range(width))
        for row in range(height)
    )


def append(
    memory: EvidenceMemory,
    action: str,
    before: tuple[tuple[int, ...], ...],
    after: tuple[tuple[int, ...], ...],
    response: list[tuple[tuple[int, ...], ...]] | None = None,
) -> int:
    return memory.append_transition(
        before=before,
        response_frames=response or [after],
        after=after,
        action=action,
        action_data={"x": 1} if action == "ACTION6" else None,
        action_num=memory.latest_id(),
        automatic=action == "RESET",
        level_before=1,
        level_after=1,
        attempt_before=0,
        attempt_after=1 if action == "RESET" else 0,
        status_before="NOT_FINISHED",
        status_after="NOT_FINISHED",
        available_actions=["ACTION1", "ACTION6"],
        created_ns=123456789,
    )


class EvidenceMemoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def path(self, name: str = "evidence.sqlite") -> Path:
        return self.root / name

    def initial(self, memory: EvidenceMemory, frames: list | None = None) -> int:
        return memory.record_initial(
            frames=frames or [grid()],
            level=1,
            attempt=0,
            status="NOT_FINISHED",
            available_actions=["ACTION1", "ACTION6"],
            created_ns=123456780,
        )

    def test_memory_is_opt_in(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(evidence_memory_enabled())
        with mock.patch.dict(os.environ, {"ARC3_EVIDENCE_MEMORY": "on"}, clear=True):
            self.assertTrue(evidence_memory_enabled())

    def test_random_frame_roundtrip(self) -> None:
        rng = random.Random(17)
        for width, height in ((1, 1), (64, 64), (7, 3), (3, 7)):
            for _ in range(10):
                raw = tuple(
                    tuple(rng.randrange(16) for _ in range(width))
                    for _ in range(height)
                )
                decoded = decode_frame(
                    encode_frame(raw),
                    width=width,
                    height=height,
                    expected_hash=frame_digest(raw),
                )
                self.assertEqual(decoded, raw)

    def test_frame_boundaries_and_compressed_stream_edges(self) -> None:
        uniform = ((7,) * 64,) * 64
        encoded = encode_frame(uniform)
        self.assertEqual(
            decode_frame(encoded, width=64, height=64, expected_hash=frame_digest(uniform)),
            uniform,
        )
        for payload in (encoded[:-1], encoded + encoded, zlib.compress(b"\0" * 20000)):
            with self.subTest(payload_length=len(payload)):
                with self.assertRaises(EvidenceValidationError):
                    decode_frame(payload, width=64, height=64, expected_hash=frame_digest(uniform))
        for width, height in ((0, 1), (65, 1), (1, 0), (1, 65)):
            payload = zlib.compress(struct.pack(">BHH", 1, width, height) + b"\0\1")
            with self.subTest(width=width, height=height):
                with self.assertRaises(EvidenceValidationError):
                    decode_frame(payload, width=1, height=1, expected_hash=frame_digest(((0,),)))
        valid_run = struct.pack(">BHH", 1, 1, 1) + struct.pack(">BH", 0, 1)
        for tail in (b"\0", b"\0\1"):
            payload = zlib.compress(valid_run + tail)
            with self.assertRaises(EvidenceValidationError):
                decode_frame(payload, width=1, height=1, expected_hash=frame_digest(((0,),)))

    def test_invalid_grid_and_rle_are_rejected(self) -> None:
        with self.assertRaises(EvidenceValidationError):
            normalize_grid([[0, 1], [2]])
        with self.assertRaises(EvidenceValidationError):
            normalize_grid([[16]])
        valid = grid(2, 2)
        digest = frame_digest(valid)
        with self.assertRaises(EvidenceValidationError):
            decode_frame(encode_frame(valid) + b"x", width=2, height=2, expected_hash=digest)
        with self.assertRaises(EvidenceValidationError):
            decode_frame(b"broken", width=2, height=2, expected_hash=digest)
        header = struct.pack(">BHH", 1, 2, 2)
        invalid_payloads = [
            header + struct.pack(">BH", 0, 0),
            header + struct.pack(">BH", 16, 4),
            header + struct.pack(">BH", 0, 3),
            header + struct.pack(">BH", 0, 5),
            header + struct.pack(">BH", 0, 2) + struct.pack(">BH", 0, 2),
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(EvidenceValidationError):
                    decode_frame(zlib.compress(payload), width=2, height=2, expected_hash=digest)

    def test_full_history_and_duplicate_animation_order_survive_reopen(self) -> None:
        first = grid()
        second = grid(offset=3)
        path = self.path()
        with EvidenceMemory(path, min_free_bytes=0) as memory:
            self.assertEqual(self.initial(memory, [first, first]), 1)
            transition_id = append(memory, "ACTION1", first, second, [second, first, second])
            self.assertEqual(transition_id, 2)
            expected_digest = memory.semantic_digest()
            stats = memory.stats()
            self.assertEqual(stats["frames"], 2)
            self.assertEqual(stats["transitions"], 2)
        with EvidenceMemory(path, min_free_bytes=0) as reopened:
            self.assertEqual(reopened.semantic_digest(), expected_digest)
            frames = [
                reopened.get_frame(2, channel="response", ordinal=index, visible_through=2)
                for index in range(3)
            ]
            self.assertEqual(frames, [second, first, second])
            initial = [
                reopened.get_frame(1, channel="initial", ordinal=index, visible_through=2)
                for index in range(2)
            ]
            self.assertEqual(initial, [first, first])
            record = reopened.inspect_transition(2, visible_through=2)
            self.assertGreater(record["diff"]["changed_cells"], 0)

    def test_future_evidence_is_inaccessible(self) -> None:
        with EvidenceMemory(self.path(), min_free_bytes=0) as memory:
            self.initial(memory)
            append(memory, "ACTION1", grid(), grid(offset=1))
            append(memory, "ACTION6", grid(offset=1), grid(offset=2))
            with self.assertRaises(EvidenceValidationError):
                memory.inspect_transition(3, visible_through=2)
            with self.assertRaises(EvidenceValidationError):
                memory.get_frame(2, channel="after", ordinal=0, visible_through=1)
            with self.assertRaises(EvidenceValidationError):
                memory.search(visible_through=4)
            self.assertEqual(memory.search(visible_through=0), [])
            visible = memory.search(visible_through=2, action="ACTION1")
            self.assertEqual([item["id"] for item in visible], [2])
        with EvidenceMemory(self.path("empty.sqlite"), min_free_bytes=0) as empty:
            self.assertEqual(empty.search(visible_through=0), [])

    def test_audit_events_are_append_only_and_listed(self) -> None:
        with EvidenceMemory(self.path(), min_free_bytes=0) as memory:
            first = memory.record_event("inspect", {"transition_id": 1}, created_ns=1)
            second = memory.record_event("pixels", {"transition_id": 1}, created_ns=2)
            self.assertEqual((first, second), (1, 2))
            self.assertEqual(
                [item["kind"] for item in memory.list_events()],
                ["pixels", "inspect"],
            )
            with self.assertRaises(sqlite3.DatabaseError):
                with memory._conn:
                    memory._conn.execute("DELETE FROM events WHERE id=1")

    def test_crop_is_exact_and_bounds_checked(self) -> None:
        cropped = crop_grid(grid(), [1, 1, 2, 3])
        self.assertEqual(cropped, ((5, 6, 7), (9, 10, 11)))
        self.assertEqual(crop_grid(grid(), None), grid())
        for crop in ([0, 0, 4, 1], [0, 0, 1], [-1, 0, 1, 1], [2, 0, 1, 1], [0, 0, 1, True]):
            with self.subTest(crop=crop):
                with self.assertRaises(EvidenceValidationError):
                    crop_grid(grid(), crop)

    def test_pixels_and_metadata_queries(self) -> None:
        with EvidenceMemory(self.path(), min_free_bytes=0) as memory:
            self.initial(memory)
            append(memory, "ACTION6", grid(), grid(offset=1))
            values = memory.read_pixels(
                2,
                channel="after",
                ordinal=0,
                points=[(0, 0), (1, 1)],
                visible_through=2,
            )
            self.assertEqual(values, [1, 6])
            with self.assertRaises(EvidenceValidationError):
                memory.read_pixels(
                    2,
                    channel="after",
                    ordinal=0,
                    points=[(4, 0)],
                    visible_through=2,
                )
            self.assertEqual(len(memory.search(visible_through=2, level=1)), 2)
            self.assertEqual(memory.search(visible_through=2, status="WIN"), [])

    def test_tables_are_append_only_and_close_is_explicit(self) -> None:
        path = self.path()
        memory = EvidenceMemory(path, min_free_bytes=0)
        self.initial(memory)
        with self.assertRaises(sqlite3.DatabaseError):
            memory._conn.execute("DELETE FROM transitions WHERE id=1")
        with self.assertRaises(sqlite3.DatabaseError):
            memory._conn.execute("UPDATE frames SET width=3")
        memory.close()
        memory.close()
        with self.assertRaises(EvidenceError):
            memory.latest_id()

    def test_replace_cannot_bypass_append_only(self) -> None:
        with EvidenceMemory(self.path(), min_free_bytes=0) as memory:
            self.initial(memory)
            append(memory, "ACTION1", grid(), grid(offset=1))
            statements = [
                "INSERT OR REPLACE INTO frames(hash, width, height, payload) "
                "SELECT hash, width, height, payload FROM frames LIMIT 1",
                "INSERT OR REPLACE INTO occurrences(transition_id, channel, ordinal, frame_hash) "
                "SELECT 1, 'initial', 0, after_hash FROM transitions WHERE id=2",
                "INSERT OR REPLACE INTO transitions(id, action, action_data, action_num, automatic, "
                "level_before, level_after, attempt_before, attempt_after, status_before, "
                "status_after, available_actions, before_hash, after_hash, diff, created_ns) "
                "SELECT 1, action, action_data, action_num, automatic, level_before, level_after, "
                "attempt_before, attempt_after, status_before, status_after, available_actions, "
                "before_hash, after_hash, diff, created_ns FROM transitions WHERE id=2",
            ]
            for statement in statements:
                with self.subTest(statement=statement):
                    with self.assertRaises(sqlite3.DatabaseError):
                        with memory._conn:
                            memory._conn.execute(statement)
            self.assertEqual(
                memory.read_pixels(
                    1,
                    channel="initial",
                    ordinal=0,
                    points=[(0, 0)],
                    visible_through=2,
                ),
                [0],
            )

    def test_nested_write_is_rejected_before_commit(self) -> None:
        with EvidenceMemory(self.path(), min_free_bytes=0) as memory:
            memory._conn.execute("BEGIN")
            with self.assertRaises(EvidenceError):
                self.initial(memory)
            memory._conn.rollback()
            self.assertEqual(memory.latest_id(), 0)

    def test_constructor_failure_closes_connection(self) -> None:
        connection = mock.Mock()
        connection.execute.side_effect = sqlite3.OperationalError("injected")
        with mock.patch(
            "inference.evidence_memory.sqlite3.connect",
            return_value=connection,
        ):
            with self.assertRaises(sqlite3.OperationalError):
                EvidenceMemory(self.path(), min_free_bytes=0)
        connection.close.assert_called_once_with()

    def test_integrity_check_detects_frame_payload_corruption(self) -> None:
        with EvidenceMemory(self.path(), min_free_bytes=0) as memory:
            self.initial(memory)
            memory._conn.execute("DROP TRIGGER frames_no_update")
            memory._conn.execute(
                "UPDATE frames SET payload=?",
                (encode_frame(grid(offset=1)),),
            )
            with self.assertRaises(EvidenceValidationError):
                memory.verify_integrity()

    def test_capacity_lock_covers_check_and_commit_across_connections(self) -> None:
        path = self.path("shared.sqlite")
        ready = threading.Barrier(2)
        first_checked = threading.Event()
        start_second = threading.Event()
        second_checked = threading.Event()
        release_first = threading.Event()
        errors: list[BaseException] = []

        def run_session(second: bool) -> None:
            try:
                with EvidenceMemory(path, min_free_bytes=0) as memory:
                    ready.wait(timeout=5)
                    original_check = memory._check_capacity
                    if second:
                        start_second.wait(timeout=5)

                        def checked(incoming_bytes):
                            second_checked.set()
                            original_check(incoming_bytes)

                    else:
                        def checked(incoming_bytes):
                            first_checked.set()
                            if not release_first.wait(timeout=5):
                                raise TimeoutError("test did not release capacity check")
                            original_check(incoming_bytes)

                    memory._check_capacity = checked
                    self.initial(memory)
            except BaseException as exc:
                errors.append(exc)

        first = threading.Thread(target=run_session, args=(False,))
        second = threading.Thread(target=run_session, args=(True,))
        first.start()
        second.start()
        try:
            self.assertTrue(first_checked.wait(timeout=5))
            start_second.set()
            self.assertFalse(second_checked.wait(timeout=0.1))
        finally:
            release_first.set()
        first.join(timeout=5)
        second.join(timeout=5)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(second_checked.is_set())
        with EvidenceMemory(path, min_free_bytes=0) as memory:
            self.assertEqual(memory.latest_id(), 2)
            memory.verify_integrity()

    def test_capacity_failure_preserves_semantic_history(self) -> None:
        rng = random.Random(23)
        path = self.path()
        with EvidenceMemory(path, max_db_bytes=256 * 1024, min_free_bytes=0) as memory:
            self.initial(memory)
            before = grid()
            with self.assertRaises(EvidenceCapacityError):
                for index in range(100):
                    after = tuple(
                        tuple(rng.randrange(16) for _ in range(64)) for _ in range(64)
                    )
                    append(memory, "ACTION1", before, after)
                    before = after
            expected = memory.semantic_digest()
            memory.verify_integrity()
        with EvidenceMemory(path, max_db_bytes=256 * 1024, min_free_bytes=0) as memory:
            self.assertEqual(memory.semantic_digest(), expected)
            memory.verify_integrity()

    def test_110_independent_single_writer_sessions(self) -> None:
        def session_grid(session: int, action: int) -> tuple[tuple[int, ...], ...]:
            rows = [list(row) for row in grid()]
            rows[0][0] = session // 16
            rows[0][1] = session % 16
            rows[0][2] = action
            return tuple(tuple(row) for row in rows)

        def run_session(session: int) -> tuple[int, int, str]:
            path = self.path(f"session-{session}.sqlite")
            with EvidenceMemory(path, min_free_bytes=0) as memory:
                self.initial(memory, [session_grid(session, 0)])
                before = session_grid(session, 0)
                for action in range(5):
                    after = session_grid(session, action + 1)
                    append(memory, "ACTION1", before, after, [before, after])
                    before = after
                return session, memory.stats()["transitions"], memory.semantic_digest()

        with ThreadPoolExecutor(max_workers=16) as executor:
            results = list(executor.map(run_session, range(110)))
        self.assertEqual(len(results), 110)
        self.assertTrue(all(transitions == 6 for _, transitions, _ in results))
        self.assertEqual(len({digest for _, _, digest in results}), 110)


if __name__ == "__main__":
    unittest.main()

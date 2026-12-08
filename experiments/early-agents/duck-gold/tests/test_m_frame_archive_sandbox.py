"""POSIX-only integration check for VISTA-style host frame recall."""
from __future__ import annotations

import os

import pytest

import _stage_guard  # noqa: F401

from inference.agent import frame_archive
from inference.agent.python_tool_sandbox import run_sandboxed_python

_NEEDS_POSIX = pytest.mark.skipif(
    os.name == "nt", reason="sandbox bootstrap exceeds native Windows command-line limit"
)


def _handler(payload):
    return {"action_result": {}, "state": payload.get("state") or {}}


@_NEEDS_POSIX
def test_sandbox_inspect_frame_round_trip(tmp_path):
    path = tmp_path / frame_archive.FRAME_ARCHIVE_FILENAME
    frame_archive.append_response_frames(
        path,
        [[[0, 1], [2, 3]], [[0, 1], [2, 4]]],
        step=5,
        level=2,
        action="UP",
    )

    def inspect_handler(message):
        return frame_archive.inspect_archived_frame(
            path,
            index=int(message.get("index", -1)),
            step=message.get("step"),
            animation_index=message.get("animation_index"),
        )

    state = {
        "current_frame": {"grid": [[0, 1], [2, 4]], "step": 5, "level": 2},
        "history": [],
        "valid_actions": ["UP"],
        "last_action_result": {},
    }
    result = run_sandboxed_python(
        code=(
            "item = inspect_frame(step=5, animation_index=0)\n"
            "print('INSPECT:', item['action'], item['animation_index'], item['is_final'])\n"
        ),
        initial_state=state,
        action_handler=_handler,
        inspect_frame_handler=inspect_handler,
        timeout_seconds=20,
    )
    assert not result.get("error"), result
    assert "INSPECT: UP 0 False" in result["stdout"]

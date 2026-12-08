"""Exactly-once safeguards around ambiguous remote ARC action writes."""

from __future__ import annotations

import arcengine
import pytest

from taaf.game_api import AmbiguousActionOutcomeError, GameAPI


class _AmbiguousEnvironment:
    def __init__(self) -> None:
        self.calls = 0

    def step(self, _action, data):
        assert data == {}
        self.calls += 1
        return None


def test_ambiguous_remote_write_latches_and_is_never_retried():
    game = GameAPI(env_name="test")
    environment = _AmbiguousEnvironment()
    game.env = environment
    action = arcengine.ActionInput(id=arcengine.GameAction.ACTION1, data={})

    with pytest.raises(AmbiguousActionOutcomeError, match="write-locked"):
        game._execute_action(action)
    assert game.action_outcome_unknown
    assert environment.calls == 1

    with pytest.raises(AmbiguousActionOutcomeError, match="refusing every"):
        game._execute_action(action)
    assert environment.calls == 1

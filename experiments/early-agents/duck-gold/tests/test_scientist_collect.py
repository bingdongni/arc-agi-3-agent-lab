from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import arcengine

from inference.tools.scientist_collect import _choose_action


def _raw(state: str, actions: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        state=SimpleNamespace(name=state),
        available_actions=actions,
    )


def test_game_over_forces_reset_when_sdk_omits_it() -> None:
    raw = _raw("GAME_OVER", [arcengine.GameAction.ACTION1.value])

    action, data = _choose_action(
        raw,
        ((0,),),
        seed=0,
        no_progress=0,
        state_action_attempts=Counter(),
        global_attempts=Counter(),
    )

    assert action == arcengine.GameAction.RESET
    assert data == {}


def test_no_progress_reset_still_requires_sdk_availability() -> None:
    raw = _raw(
        "NOT_FINISHED",
        [arcengine.GameAction.RESET.value, arcengine.GameAction.ACTION1.value],
    )

    action, data = _choose_action(
        raw,
        ((0,),),
        seed=0,
        no_progress=12,
        state_action_attempts=Counter(),
        global_attempts=Counter(),
    )

    assert action == arcengine.GameAction.RESET
    assert data == {}

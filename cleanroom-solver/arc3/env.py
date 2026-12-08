"""Offline access to the 25 demo games, with the observed quirks encoded once.

Everything here is pinned to measurements made against `arc_agi` 0.1.0 /
`arcengine` 0.1.0 on 2026-09-19:

* `Arcade(operation_mode=OFFLINE, environments_dir=...)` enumerates the 25 demo
  games from `<dir>/<game>/<hash>/<game>.py`; `available_environments` returns
  `EnvironmentInfo` objects carrying `game_id` and the **real per-level human
  baseline** in `baseline_actions` (e.g. vc33 `[7,18,44,61,131,34,152]`).
* `arcade.make(game_id, seed=...)` returns a `LocalEnvironmentWrapper` with
  `reset()` and `step(action, data, reasoning)` -> `FrameDataRaw | None`.
* `FrameDataRaw` fields are `game_id, state, levels_completed, win_levels,
  action_input, guid, full_reset, available_actions`, and **`frame` is a list of
  64x64 grids (animation frames), not a single grid**. `np.asarray(obs.frame)`
  has shape `(n_frames, 64, 64)`.
* **`GameAction` cannot be constructed from its int value**: `GameAction(1)`
  raises `ValueError` even though `GameAction.ACTION1.value == 1`. The only safe
  route is `GameAction.__members__[name]`, or a value->member dict built by
  iterating the enum, which is what `action_from_int` does.
* **`available_actions` is the authority on legality** and varies per level; on
  vc33's first level it is `[6]`, i.e. click-only.
* **Action counts must be maintained by us.** All 25 games keep engine-side
  hidden counters/timers (20 of them override `_get_hidden_state`), and the API
  does not expose them. The official score divides by the action count, so we
  would be scoring against a number we never see unless we count locally.

Stepping speed measured at ~3,090 steps/s, so a full 25-game sweep is seconds.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

import arc_agi
from arcengine import GameAction, GameState

DEFAULT_ENVIRONMENTS_DIR = Path(
    "e:/Kaggle/arc-prize-2026-arc-agi-3/environment_files"
)

# int -> member, built by iteration because `GameAction(int)` is broken upstream.
_ACTION_BY_VALUE: dict[int, GameAction] = {m.value: m for m in GameAction}
_ACTION_BY_NAME: dict[str, GameAction] = dict(GameAction.__members__)


def action_from_name(name: str) -> GameAction:
    """`"ACTION6"` / `"RESET"` -> the enum member.

    Accepts surrounding whitespace and is case-sensitive on purpose: silently
    accepting `"action6"` would hide a typo that changes which action is played.
    """
    key = str(name).strip()
    try:
        return _ACTION_BY_NAME[key]
    except KeyError as exc:
        raise KeyError(
            f"{name!r} is not a GameAction; valid names are "
            f"{sorted(_ACTION_BY_NAME)}"
        ) from exc


def action_from_int(value: int) -> GameAction:
    """The announced action id -> the enum member.

    Exists because `GameAction(value)` raises in this build; see the module
    docstring. Raises `KeyError` (not a silent default) on an unknown id.
    """
    try:
        return _ACTION_BY_VALUE[int(value)]
    except (KeyError, TypeError, ValueError) as exc:
        raise KeyError(
            f"action id {value!r} is not a known GameAction value; valid ids are "
            f"{sorted(_ACTION_BY_VALUE)}"
        ) from exc


@dataclass(frozen=True)
class GameSpec:
    """Static facts about one game, taken from the arcade, not from source reading."""

    game_id: str
    title: str
    baseline_actions: tuple[int, ...]
    tags: tuple[str, ...]

    @property
    def n_levels(self) -> int:
        return len(self.baseline_actions)


@dataclass
class Observation:
    """One observation, normalised.

    `grid` is the **last** animation frame as a uint8 array of shape (64, 64);
    `n_frames` records how many frames the engine produced, because multi-frame
    output means something was animating and a policy may want to use the extra
    frames rather than discard them.
    """

    grid: np.ndarray
    n_frames: int
    # False when the engine returned no frame, meaning the board is unchanged and
    # `grid` was carried forward from the previous observation. A click that hits
    # nothing does this, and a policy must be able to tell it apart from a change
    # that happened to reproduce the same picture.
    frame_returned: bool
    state: Any
    levels_completed: int
    win_levels: int
    available_actions: tuple[int, ...]
    full_reset: bool
    raw: Any = field(repr=False, default=None)

    @property
    def legal_actions(self) -> tuple[GameAction, ...]:
        return tuple(action_from_int(v) for v in self.available_actions)

    @property
    def ended(self) -> bool:
        return self.state in (GameState.WIN, GameState.GAME_OVER)


def set_competition_reset_mode(enabled: bool = True) -> None:
    """Match the competition's reset semantics when running locally.

    The engine's `handle_reset` chooses between two different behaviours:

        if os.getenv("ONLY_RESET_LEVELS") == "true" and self._state != WIN:
            self.level_reset()                 # rewind this level only
        elif self._action_count == 0 or self._state == WIN:
            self.full_reset()                  # wipe every completed level
        else:
            self.level_reset()

    Competition runs set `ONLY_RESET_LEVELS=true`. A local run that leaves it unset
    therefore gets a **full** reset whenever the engine's action count happens to be
    zero, which silently discards completed levels and makes local results
    unrepresentative. Every local experiment must call this first, otherwise a
    measurement can look correct while describing the wrong game.
    """
    os.environ["ONLY_RESET_LEVELS"] = "true" if enabled else "false"


def _grid_from_obs(obs: Any) -> tuple[np.ndarray | None, int]:
    """(last 64x64 grid or None, frame count) from a FrameDataRaw.

    Measured behaviour: the engine returns an **empty** `frame` list for some
    transitions — a click on empty space on vc33 does exactly this. That is not an
    error condition and must not raise: a transition with no new frame means the
    board did not change, so the caller carries the previous grid forward.

    A frame whose shape is neither (n, 64, 64) nor (64, 64) *is* an error and
    raises, because a wrong observation shape would corrupt every downstream hash
    silently rather than loudly.
    """
    frames = getattr(obs, "frame", None)
    if frames is None:
        raise ValueError("observation has no `frame`")
    arr = np.asarray(frames)
    if arr.size == 0:
        return None, 0
    if arr.ndim == 3:
        n = int(arr.shape[0])
        last = arr[-1]
    elif arr.ndim == 2:
        n = 1
        last = arr
    else:
        raise ValueError(f"unexpected frame shape {arr.shape}")
    last = np.asarray(last, dtype=np.uint8)
    if last.shape != (64, 64):
        raise ValueError(f"expected a 64x64 grid, got {last.shape}")
    return last, n


class LocalArcade:
    """Offline arcade over the bundled demo games."""

    def __init__(self, environments_dir: str | Path = DEFAULT_ENVIRONMENTS_DIR) -> None:
        self.environments_dir = Path(environments_dir)
        if not self.environments_dir.is_dir():
            raise FileNotFoundError(
                f"environments_dir does not exist: {self.environments_dir}"
            )
        self._arcade = arc_agi.Arcade(
            arc_api_key="offline",
            arc_base_url="http://localhost:8001/",
            operation_mode=arc_agi.OperationMode.OFFLINE,
            environments_dir=str(self.environments_dir),
            recordings_dir="",
        )
        self._specs: list[GameSpec] = []
        for info in self._arcade.available_environments:
            baseline = getattr(info, "baseline_actions", None) or []
            if not baseline:
                # A game without baselines cannot be scored, so it is skipped
                # loudly rather than silently contributing zeros.
                raise RuntimeError(
                    f"{info.game_id}: no baseline_actions; cannot score this game"
                )
            self._specs.append(
                GameSpec(
                    game_id=str(info.game_id),
                    title=str(getattr(info, "title", info.game_id)),
                    baseline_actions=tuple(int(b) for b in baseline),
                    tags=tuple(getattr(info, "tags", ()) or ()),
                )
            )

    @property
    def specs(self) -> list[GameSpec]:
        return list(self._specs)

    def spec(self, game_id: str) -> GameSpec:
        for s in self._specs:
            if s.game_id == game_id:
                return s
        raise KeyError(f"unknown game_id {game_id!r}")

    def make(self, game_id: str, seed: int = 0):
        game = self._arcade.make(game_id, seed=seed)
        if game is None:
            raise RuntimeError(f"arcade.make({game_id!r}) returned None")
        return game

    def session(self, game_id: str, seed: int = 0) -> "GameSession":
        return GameSession(self, self.spec(game_id), seed=seed)


class GameSession:
    """One game being played, with the local action accounting the API omits.

    `actions_spent` is the count the official score divides by: it is incremented
    once per `step()` and is **deliberately not reset on level transition**, so it
    matches the package's cumulative `card.actions[idx]` that
    `_raw_scores_from_card` differences per level.
    """

    def __init__(self, arcade: LocalArcade, spec: GameSpec, seed: int = 0) -> None:
        self.arcade = arcade
        self.spec = spec
        self.seed = seed
        self._game = arcade.make(spec.game_id, seed=seed)
        self.actions_spent = 0
        # Actions spent on each completed level, in order. Level k's cost is the
        # difference of the cumulative counter at the two transitions.
        self._transitions: list[int] = []
        self._obs: Observation | None = None

    # ------------------------------------------------------------------ play
    def reset(self) -> Observation:
        obs = self._game.reset()
        self.actions_spent = 0
        self._transitions = []
        self._obs = self._wrap(obs)
        return self._obs

    def step(
        self,
        action: GameAction | str,
        data: dict[str, Any] | None = None,
    ) -> Observation | None:
        """Play one action. Returns None when the engine reports the game over.

        Raises `RuntimeError` when called before `reset()` so a missing reset can
        never be mistaken for a legitimate no-op.
        """
        if self._obs is None:
            raise RuntimeError("call reset() before step()")
        act = action_from_name(action) if isinstance(action, str) else action
        if not isinstance(act, GameAction):
            raise TypeError(f"action must be a GameAction or a name, got {action!r}")
        prev_completed = self._obs.levels_completed
        obs = self._game.step(act, dict(data or {}))
        self.actions_spent += 1
        if obs is None:
            # The engine still consumed the action; the level bookkeeping is
            # closed out so a partial level is not double counted.
            self._obs = None
            return None
        self._obs = self._wrap(obs)
        if self._obs.levels_completed > prev_completed:
            self._transitions.extend(
                [self.actions_spent] * (self._obs.levels_completed - prev_completed)
            )
        return self._obs

    # --------------------------------------------------------------- reading
    @property
    def observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("no observation; call reset() first")
        return self._obs

    @property
    def levels_completed(self) -> int:
        return self.observation.levels_completed

    @property
    def n_levels(self) -> int:
        """Total levels in this game, read from the engine (`win_levels`)."""
        return int(self.observation.win_levels)

    def actions_per_level(self) -> list[int]:
        """Actions spent per completed level, as deltas of the cumulative count.

        A level that was reached but not finished contributes nothing: the official
        scorer appends such levels with `actions_taken = 0` and score 0.0, which
        `scoring.game_score` reproduces by leaving the list short.
        """
        out: list[int] = []
        prev = 0
        for t in self._transitions:
            out.append(t - prev)
            prev = t
        return out

    def _wrap(self, obs: Any) -> Observation:
        grid, n_frames = _grid_from_obs(obs)
        fresh = grid is not None
        if grid is None:
            # No new frame means the board did not change (measured: vc33 returns
            # an empty frame list for a click on empty space). Carrying the last
            # grid forward is the correct reading, and `frame_returned=False`
            # records it so a policy can tell "unchanged" from "changed to the
            # same picture".
            if self._obs is None:
                raise ValueError(
                    "the engine returned no frame for the first observation of "
                    f"{self.spec.game_id}; there is no previous grid to carry"
                )
            grid = self._obs.grid
        return Observation(
            grid=grid,
            n_frames=n_frames,
            frame_returned=fresh,
            state=obs.state,
            levels_completed=int(obs.levels_completed),
            win_levels=int(obs.win_levels),
            available_actions=tuple(int(v) for v in (obs.available_actions or ())),
            full_reset=bool(getattr(obs, "full_reset", False)),
            raw=obs,
        )


def sweep(
    arcade: LocalArcade,
    policy,
    *,
    seeds: Sequence[int] = (0,),
    max_steps: int = 5000,
    game_ids: Sequence[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Run `policy` over games x seeds and yield one record per run.

    `policy` is called as `policy(obs, session) -> (action, data)`. The record
    carries everything the scorer needs plus the per-level action counts, so
    results can be re-scored later without replaying.
    """
    ids = list(game_ids) if game_ids is not None else [s.game_id for s in arcade.specs]
    for game_id in ids:
        for seed in seeds:
            session = arcade.session(game_id, seed=seed)
            obs = session.reset()
            steps = 0
            while steps < max_steps and not obs.ended:
                action, data = policy(obs, session)
                out = session.step(action, data)
                steps += 1
                if out is None:
                    break
                obs = out
            yield {
                "game_id": game_id,
                "seed": seed,
                "n_levels": session.n_levels,
                "levels_completed": session.levels_completed,
                "actions_total": session.actions_spent,
                "actions_per_level": session.actions_per_level(),
                "baseline_actions": list(session.spec.baseline_actions),
                "state": str(obs.state),
            }


__all__ = [
    "DEFAULT_ENVIRONMENTS_DIR",
    "GameSession",
    "GameSpec",
    "LocalArcade",
    "Observation",
    "action_from_int",
    "action_from_name",
    "sweep",
]

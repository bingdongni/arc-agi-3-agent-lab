"""Kaggle / ARC-AGI-3 Engine Adapter for the EME Architecture.

This module is the single bridge between :class:`~eme.src.eme_agent.EMEAgent`
and the real ARC-AGI-3 game engine. It hides every difference between the
local development environment and the Kaggle competition runtime behind one
small, stable interface that the agent already knows how to consume:

    env.reset()                -> dict(frame-like)
    env.step(action, x=, y=)   -> dict(frame-like)
    env.is_done                -> bool
    env.get_scorecard()        -> dict

Two concrete back-ends are provided:

* :class:`LocalGameEnvironment` — wraps ``arc_agi.Arcade(operation_mode=OFFLINE)``
  pointed at ``environment_files``. Used for development and the local test
  runner. Falls back transparently to the test-suite's :class:`MockGame` when
  the ``arc_agi`` package is not installed, so a laptop with no GPU and no
  wheels can still exercise the whole pipeline end-to-end.

* :class:`OnlineGameEnvironment` — wraps ``arc_agi.Arcade(operation_mode=COMPETITION)``
  pointed at ``http://gateway:8001/``. This is what the Kaggle submission
  notebook uses. When the SDK is unavailable (extremely rare, but possible
  during a botched wheel install) the adapter degrades to a raw-HTTP client
  that speaks the same gateway protocol the SDK speaks internally.

Competition-mode constraints (must be honoured by the caller):

* Each environment can only be ``make()``'d **once** per scorecard. The
  adapter therefore builds its engine handle lazily on the first ``reset()``
  and never re-creates it.
* Only ``RESET`` (level reset) is allowed; ``Game Reset`` is not.
* All 110 games run sequentially inside a single Kaggle notebook.
* 9 hour wall-clock limit.
* No internet access; the only reachable host is ``gateway:8001``.

Pure standard-library Python. The optional third-party imports (``arc_agi``,
``arcengine``) are done lazily inside the constructors so that importing this
module never fails on a machine without the wheels installed.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import ALL_ACTIONS, COORDINATE_ACTION
from .types import GameState

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# Frame normalisation
# ──────────────────────────────────────────────────────────────────────────


def _last_2d_grid(raw: Any) -> Optional[list]:
    """Reduce any engine frame payload to the last 2-D grid (nested lists).

    The engine exposes several frame shapes depending on the back-end:

    * a bare 2-D grid — ``list[list[int]]`` or a single ``ndarray`` (MockGame);
    * a layered stack — ``list[list[list[int]]]`` (``FrameData``, one layer per
      animation step the engine rendered for the action);
    * a list of arrays — ``List[ndarray]`` (``FrameDataRaw``, what the local /
      competition wrappers actually return via ``perform_action(..., raw=True)``).

    In every case the *last* layer is the settled board the agent should
    perceive, so this peels down to it and returns plain nested lists (or
    ``None`` when the payload is not interpretable as a 2-D grid).
    """
    if raw is None:
        return None
    # Unwrap a top-level ndarray (a bare 2-D grid or a 3-D layered stack).
    tolist = getattr(raw, "tolist", None)
    if callable(tolist):
        try:
            raw = tolist()
        except Exception:  # pragma: no cover - defensive
            return None
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        return None
    last = raw[-1]
    # ``List[ndarray]`` (FrameDataRaw): unwrap the final layer directly.
    last_tolist = getattr(last, "tolist", None)
    if callable(last_tolist):
        try:
            return last_tolist()
        except Exception:  # pragma: no cover - defensive
            return None
    if isinstance(last, (list, tuple)) and len(last) > 0:
        first_of_last = last[0]
        # ``last`` holds sequences -> layered stack, so ``last`` is the grid.
        if isinstance(first_of_last, (list, tuple)) or hasattr(first_of_last, "tolist"):
            return last
        # ``last`` holds scalars -> ``raw`` is already a bare 2-D grid.
        return raw
    return raw


def _grid_from_frame(frame: Any) -> Optional[list[list[int]]]:
    """Extract the visible 64x64 grid from an engine frame object.

    ``arc_agi`` returns a ``FrameData``/``FrameDataRaw`` whose ``.frame`` is a
    *list of layers* (one per animation step the engine rendered for this
    action); ``FrameDataRaw`` keeps each layer as a numpy ``ndarray``. The last
    layer is the settled board the agent should perceive. MockGame, by
    contrast, exposes ``.frame`` directly as a 2-D grid. Every shape is handled
    by :func:`_last_2d_grid` so the rest of the adapter only ever sees a plain
    ``list[list[int]]``.
    """
    raw = getattr(frame, "frame", None)
    if raw is None:
        raw = getattr(frame, "grid", None)
    grid = _last_2d_grid(raw)
    if grid is None:
        return None
    try:
        return [[int(cell) for cell in row] for row in grid]
    except (TypeError, ValueError):
        return None


def _game_state_int(frame: Any) -> int:
    """Coerce the engine's state field into our :class:`GameState` int."""
    state = getattr(frame, "state", None)
    if state is None:
        state = getattr(frame, "game_state", None)
    if state is None:
        return int(GameState.NOT_FINISHED)
    # arcengine.GameState is an IntEnum-like; str() ends with WIN/GAME_OVER.
    name = str(state).split(".")[-1].upper()
    if name.endswith("WIN"):
        return int(GameState.WIN)
    if name.endswith("GAME_OVER"):
        return int(GameState.GAME_OVER)
    if name.endswith("NOT_PLAYED"):
        return int(GameState.NOT_PLAYED)
    try:
        return int(state)
    except (TypeError, ValueError):
        return int(GameState.NOT_FINISHED)


def _available_actions(frame: Any) -> list[int]:
    """Normalise ``available_actions`` into a plain ``list[int]``."""
    actions = getattr(frame, "available_actions", None)
    if actions is None:
        return list(ALL_ACTIONS)
    out: list[int] = []
    for a in actions:
        try:
            out.append(int(a))
        except (TypeError, ValueError):
            continue
    return out or list(ALL_ACTIONS)


def _frame_to_dict(frame: Any) -> dict:
    """Convert any engine frame object into the adapter's canonical dict."""
    return {
        "grid": _grid_from_frame(frame),
        "game_state": _game_state_int(frame),
        "levels_completed": int(getattr(frame, "levels_completed", 0) or 0),
        "available_actions": _available_actions(frame),
        "win_levels": int(getattr(frame, "win_levels", 0) or 0),
        "won": bool(getattr(frame, "won", False)),
        "just_won_level": bool(getattr(frame, "just_won_level", False)),
    }


# ──────────────────────────────────────────────────────────────────────────
# GameEnvironment — public interface
# ──────────────────────────────────────────────────────────────────────────


class GameEnvironment:
    """Unified game-engine handle consumed by :class:`EMEAgent`.

    The agent only ever calls ``reset()``, ``step(action, x=, y=)`` and reads
    ``is_done`` / ``game_id`` / ``total_levels``. Every back-end (local SDK,
    online SDK, raw HTTP, MockGame) is normalised to that surface here.

    Parameters
    ----------
    game_id:
        Engine identifier (e.g. ``"ar25-0c556536"``).
    mode:
        ``"local"`` or ``"online"``. Selects the concrete back-end.
    env_dir:
        ``environment_files`` directory for local mode.
    gateway_url:
        Gateway base URL for online mode.
    """

    def __init__(
        self,
        game_id: str,
        mode: str = "local",
        env_dir: Optional[str] = None,
        gateway_url: str = "http://gateway:8001",
    ) -> None:
        self.game_id = str(game_id)
        self.mode = str(mode).lower()
        self.env_dir = env_dir
        self.gateway_url = gateway_url.rstrip("/")
        self._impl: Optional[GameEnvironment] = None
        self._last_frame: Optional[dict] = None
        self._action_count = 0
        self._start_time = 0.0
        self.total_levels = 0
        # Factory dispatch: build the right concrete back-end on first use so
        # that constructing a GameEnvironment is always cheap and never raises.
        if self.mode == "online":
            self._impl = OnlineGameEnvironment(self.game_id, self.gateway_url)
        else:
            self._impl = LocalGameEnvironment(self.game_id, env_dir or "")
        # The back-end discovers the real level count from the engine at
        # construction time; adopt it so callers see it before the first frame.
        self.total_levels = int(getattr(self._impl, "total_levels", 0) or 0)

    # ── public API ────────────────────────────────────────────────────

    def reset(self) -> dict:
        """Return the initial frame as a canonical dict.

        In competition mode each environment can only be ``make()``'d once, so
        ``reset()`` is the *only* opportunity to obtain the starting board. The
        adapter therefore caches it and replays the cache on any subsequent
        call rather than touching the engine twice.
        """
        if self._last_frame is not None:
            return self._last_frame
        self._start_time = time.time()
        self._action_count = 0
        assert self._impl is not None
        frame = self._impl.reset()
        self._last_frame = frame
        self._sync_total_levels(frame)
        return frame

    def step(self, action: int, x: Optional[int] = None,
             y: Optional[int] = None) -> dict:
        """Execute one action and return the resulting frame dict.

        ``action`` is an int in ``0..7`` (RESET, ACTION1..ACTION7). ``x``/``y``
        are required for ACTION6 only and are clamped to ``0..63``.
        """
        assert self._impl is not None
        action_int = int(action)
        if action_int == COORDINATE_ACTION and x is not None and y is not None:
            x = max(0, min(63, int(x)))
            y = max(0, min(63, int(y)))
            frame = self._impl.step(action_int, x=x, y=y)
        else:
            frame = self._impl.step(action_int)
        self._action_count += 1
        self._last_frame = frame
        self._sync_total_levels(frame)
        return frame

    def _sync_total_levels(self, frame: Optional[dict]) -> None:
        """Adopt ``win_levels`` from a frame once the engine reports it."""
        if not frame:
            return
        wl = int(frame.get("win_levels", 0) or 0)
        if wl > 0:
            self.total_levels = wl

    def get_scorecard(self) -> dict:
        """Best-effort scorecard snapshot for telemetry / submission writing."""
        base = {
            "game_id": self.game_id,
            "actions_taken": self._action_count,
            "elapsed_s": round(time.time() - self._start_time, 3)
            if self._start_time else 0.0,
        }
        if self._last_frame is not None:
            base["levels_completed"] = self._last_frame.get("levels_completed", 0)
            base["game_state"] = self._last_frame.get("game_state", 0)
            base["win_levels"] = self._last_frame.get("win_levels", 0)
        if self._impl is not None:
            try:
                base.update(self._impl.get_scorecard())
            except Exception:  # pragma: no cover - telemetry only
                logger.debug("get_scorecard impl failed for %s", self.game_id,
                             exc_info=True)
        return base

    @property
    def is_done(self) -> bool:
        """True once the game has reached WIN or GAME_OVER."""
        if self._last_frame is None:
            return False
        return int(self._last_frame.get("game_state", 0)) in (
            int(GameState.WIN), int(GameState.GAME_OVER)
        )


# ──────────────────────────────────────────────────────────────────────────
# LocalGameEnvironment — arc_agi OFFLINE, with MockGame fallback
# ──────────────────────────────────────────────────────────────────────────


class LocalGameEnvironment(GameEnvironment):
    """Local back-end: ``arc_agi.Arcade(operation_mode=OFFLINE)``.

    Used by :mod:`eme.run_local` and the test-suite. When the ``arc_agi``
    package is not importable (typical on a dev laptop without the competition
    wheels) the constructor silently swaps in the test-suite's
    :class:`MockGame`, so the rest of the pipeline behaves identically.
    """

    def __init__(self, game_id: str, env_dir: str) -> None:
        # Bypass the parent factory: this IS the concrete impl.
        self.game_id = str(game_id)
        self.mode = "local"
        self.env_dir = str(env_dir or "")
        self.gateway_url = ""
        self._impl = None
        self._last_frame = None
        self._action_count = 0
        self._start_time = 0.0
        self._engine: Any = None
        self._using_mock = False
        self.total_levels = 0
        self._open_engine()

    # ── engine setup ──────────────────────────────────────────────────

    def _open_engine(self) -> None:
        """Try the real SDK first; fall back to MockGame on any failure."""
        try:
            import arc_agi  # type: ignore
            from arcengine import GameAction  # type: ignore  # noqa: F401
            if not self.env_dir or not os.path.isdir(self.env_dir):
                raise FileNotFoundError(
                    f"environment_files directory not found: {self.env_dir!r}"
                )
            arcade = arc_agi.Arcade(
                operation_mode=arc_agi.OperationMode.OFFLINE,
                environments_dir=self.env_dir,
            )
            self._engine = arcade.make(self.game_id, seed=0)
            self.total_levels = int(
                getattr(self._engine, "number_of_levels", 0) or 0
            )
            logger.info("LocalGameEnvironment(%s): arc_agi OFFLINE engine ready",
                        self.game_id)
            return
        except Exception as exc:
            logger.info(
                "LocalGameEnvironment(%s): arc_agi unavailable (%s); "
                "falling back to MockGame", self.game_id, exc,
            )
        # Fallback: import the test-suite mock. This keeps run_local.py usable
        # on a bare laptop and makes the integration tests trivially runnable.
        try:
            from tests.mock_env import MockGame  # type: ignore
            game_type = "maze"
            for token in ("key", "pattern", "maze"):
                if token in self.game_id.lower():
                    game_type = {"key": "key_door", "pattern": "pattern",
                                 "maze": "maze"}[token]
                    break
            self._engine = MockGame(game_type, num_levels=3)
            self.total_levels = int(self._engine.total_levels)
            self._using_mock = True
        except Exception:  # pragma: no cover
            logger.exception("MockGame fallback also failed for %s", self.game_id)
            self._engine = None

    # ── frame plumbing ────────────────────────────────────────────────

    def reset(self) -> dict:
        if self._engine is None:
            return {"grid": None, "game_state": int(GameState.NOT_FINISHED),
                    "levels_completed": 0, "available_actions": list(ALL_ACTIONS),
                    "win_levels": 0, "won": False, "just_won_level": False}
        frame = self._engine.reset()
        out = _frame_to_dict(frame)
        if not out.get("win_levels") and self.total_levels:
            out["win_levels"] = self.total_levels
        return out

    def step(self, action: int, x: Optional[int] = None,
             y: Optional[int] = None) -> dict:
        if self._engine is None:
            return {"grid": None, "game_state": int(GameState.NOT_FINISHED),
                    "levels_completed": 0, "available_actions": list(ALL_ACTIONS),
                    "win_levels": 0, "won": False, "just_won_level": False}
        try:
            if self._using_mock:
                frame = self._engine.step(int(action), x=x, y=y)
            else:
                from arcengine import GameAction  # type: ignore
                ga = GameAction.from_id(int(action)) if hasattr(GameAction, "from_id") \
                    else GameAction(int(action))
                if int(action) == COORDINATE_ACTION and x is not None and y is not None:
                    frame = self._engine.step(ga, data={"x": int(x), "y": int(y)})
                else:
                    frame = self._engine.step(ga)
        except Exception:
            logger.exception("LocalGameEnvironment(%s).step failed", self.game_id)
            return {"grid": None, "game_state": int(GameState.NOT_FINISHED),
                    "levels_completed": 0, "available_actions": list(ALL_ACTIONS),
                    "win_levels": 0, "won": False, "just_won_level": False}
        out = _frame_to_dict(frame)
        if not out.get("win_levels") and self.total_levels:
            out["win_levels"] = self.total_levels
        return out

    def get_scorecard(self) -> dict:
        return {"backend": "mock" if self._using_mock else "arc_agi_offline"}


# ──────────────────────────────────────────────────────────────────────────
# OnlineGameEnvironment — arc_agi COMPETITION, with raw-HTTP fallback
# ──────────────────────────────────────────────────────────────────────────


class OnlineGameEnvironment(GameEnvironment):
    """Competition back-end: ``arc_agi.Arcade(operation_mode=COMPETITION)``.

    The Kaggle gateway is reachable at ``http://gateway:8001`` only from
    inside the competition rerun container. The SDK handles the HTTP protocol
    (scorecard binding, action encoding, frame decoding) internally; this
    class is therefore a thin shim that keeps one engine handle alive for the
    whole game and normalises its frames.

    If the SDK is unavailable the adapter falls back to a minimal raw-HTTP
    client that speaks the same ``/api/games/{id}/reset`` and
    ``/api/games/{id}/step`` endpoints. This path is a safety net, not the
    primary route — the SDK is always preferred because it also manages the
    scorecard lifecycle.
    """

    def __init__(self, game_id: str, gateway_url: str = "http://gateway:8001") -> None:
        self.game_id = str(game_id)
        self.mode = "online"
        self.env_dir = ""
        self.gateway_url = str(gateway_url).rstrip("/")
        self._impl = None
        self._last_frame = None
        self._action_count = 0
        self._start_time = 0.0
        self._engine: Any = None
        self._arcade: Any = None
        self._using_http = False
        self._http_session_guid: str = ""
        self.total_levels = 0
        self._open_engine()

    # ── engine setup ──────────────────────────────────────────────────

    def _open_engine(self) -> None:
        try:
            import arc_agi  # type: ignore
            self._arcade = arc_agi.Arcade(
                operation_mode=arc_agi.OperationMode.COMPETITION,
                arc_base_url=self.gateway_url + "/",
                environments_dir="",
            )
            self._engine = self._arcade.make(self.game_id)
            self.total_levels = int(
                getattr(self._engine, "number_of_levels", 0) or 0
            )
            logger.info("OnlineGameEnvironment(%s): arc_agi COMPETITION engine ready",
                        self.game_id)
            return
        except Exception as exc:
            logger.warning(
                "OnlineGameEnvironment(%s): arc_agi SDK unavailable (%s); "
                "falling back to raw HTTP gateway client", self.game_id, exc,
            )
        self._using_http = True

    # ── raw HTTP fallback ─────────────────────────────────────────────

    def _http_post(self, path: str, payload: Optional[dict] = None,
                   timeout: int = 30) -> dict:
        url = f"{self.gateway_url}{path}"
        data = json.dumps(payload or {}).encode("utf-8")
        req = Request(url, data=data,
                      headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except (HTTPError, URLError, TimeoutError) as exc:
            logger.error("HTTP POST %s failed: %s", url, exc)
            return {}

    def _http_reset(self) -> dict:
        resp = self._http_post(f"/api/games/{self.game_id}/reset")
        self._http_session_guid = str(resp.get("guid", ""))
        return self._http_normalize(resp)

    def _http_step(self, action: int, x: Optional[int] = None,
                   y: Optional[int] = None) -> dict:
        payload: dict[str, Any] = {"action": int(action)}
        if int(action) == COORDINATE_ACTION and x is not None and y is not None:
            payload["x"] = int(x)
            payload["y"] = int(y)
        if self._http_session_guid:
            payload["guid"] = self._http_session_guid
        resp = self._http_post(f"/api/games/{self.game_id}/step", payload)
        return self._http_normalize(resp)

    def _http_normalize(self, resp: dict) -> dict:
        """Map a raw gateway JSON response onto the canonical frame dict."""
        if not resp:
            return {"grid": None, "game_state": int(GameState.NOT_FINISHED),
                    "levels_completed": 0, "available_actions": list(ALL_ACTIONS),
                    "win_levels": 0, "won": False, "just_won_level": False}
        grid = resp.get("frame", resp.get("grid"))
        if isinstance(grid, list) and grid and isinstance(grid[0], list) \
                and grid[0] and isinstance(grid[0][0], list):
            grid = grid[-1]
        state_raw = resp.get("state", resp.get("game_state", 1))
        state_name = str(state_raw).split(".")[-1].upper()
        if state_name.endswith("WIN"):
            gs = int(GameState.WIN)
        elif state_name.endswith("GAME_OVER"):
            gs = int(GameState.GAME_OVER)
        else:
            try:
                gs = int(state_raw)
            except (TypeError, ValueError):
                gs = int(GameState.NOT_FINISHED)
        return {
            "grid": [[int(c) for c in row] for row in grid] if grid else None,
            "game_state": gs,
            "levels_completed": int(resp.get("levels_completed", 0) or 0),
            "available_actions": [int(a) for a in
                                  (resp.get("available_actions") or ALL_ACTIONS)],
            "win_levels": int(resp.get("win_levels", 0) or 0),
            "won": bool(resp.get("won", False)),
            "just_won_level": bool(resp.get("just_won_level", False)),
        }

    # ── frame plumbing ────────────────────────────────────────────────

    def reset(self) -> dict:
        if self._using_http:
            return self._http_reset()
        if self._engine is None:
            return {"grid": None, "game_state": int(GameState.NOT_FINISHED),
                    "levels_completed": 0, "available_actions": list(ALL_ACTIONS),
                    "win_levels": 0, "won": False, "just_won_level": False}
        frame = self._engine.reset()
        out = _frame_to_dict(frame)
        if not out.get("win_levels") and self.total_levels:
            out["win_levels"] = self.total_levels
        return out

    def step(self, action: int, x: Optional[int] = None,
             y: Optional[int] = None) -> dict:
        if self._using_http:
            return self._http_step(int(action), x, y)
        if self._engine is None:
            return {"grid": None, "game_state": int(GameState.NOT_FINISHED),
                    "levels_completed": 0, "available_actions": list(ALL_ACTIONS),
                    "win_levels": 0, "won": False, "just_won_level": False}
        try:
            from arcengine import GameAction  # type: ignore
            ga = GameAction.from_id(int(action)) if hasattr(GameAction, "from_id") \
                else GameAction(int(action))
            if int(action) == COORDINATE_ACTION and x is not None and y is not None:
                frame = self._engine.step(ga, data={"x": int(x), "y": int(y)})
            else:
                frame = self._engine.step(ga)
        except Exception:
            logger.exception("OnlineGameEnvironment(%s).step failed", self.game_id)
            return {"grid": None, "game_state": int(GameState.NOT_FINISHED),
                    "levels_completed": 0, "available_actions": list(ALL_ACTIONS),
                    "win_levels": 0, "won": False, "just_won_level": False}
        out = _frame_to_dict(frame)
        if not out.get("win_levels") and self.total_levels:
            out["win_levels"] = self.total_levels
        return out

    def get_scorecard(self) -> dict:
        info: dict[str, Any] = {
            "backend": "raw_http" if self._using_http else "arc_agi_competition",
        }
        if self._using_http:
            try:
                resp = self._http_post(f"/api/games/{self.game_id}/scorecard",
                                       timeout=10)
                if resp:
                    info["gateway_scorecard"] = resp
            except Exception:  # pragma: no cover
                pass
        return info


# ──────────────────────────────────────────────────────────────────────────
# CompetitionRunner — full-run orchestration
# ──────────────────────────────────────────────────────────────────────────


class CompetitionRunner:
    """Drives a complete competition run: discover → play → score → submit.

    The runner is deliberately thin. All of the per-game intelligence lives in
    :class:`EMEAgent`; this class only owns the *run-level* concerns:

    1. enumerate the games the gateway / environment_files expose,
    2. build one :class:`GameEnvironment` per game,
    3. hand the whole list to :meth:`EMEAgent.run`,
    4. collect the per-game scorecards,
    5. write ``submission.parquet`` in the format Kaggle expects.

    Parameters
    ----------
    mode:
        ``"local"`` or ``"online"``.
    env_dir:
        ``environment_files`` directory for local mode.
    gateway_url:
        Gateway base URL for online mode.
    """

    def __init__(
        self,
        mode: str = "online",
        env_dir: Optional[str] = None,
        gateway_url: str = "http://gateway:8001",
    ) -> None:
        self.mode = str(mode).lower()
        self.env_dir = env_dir
        self.gateway_url = gateway_url.rstrip("/")
        self._arcade: Any = None

    # ── discovery ─────────────────────────────────────────────────────

    def discover_games(self) -> list[str]:
        """Return the list of game IDs to play this run.

        Local mode scans ``env_dir`` for sub-directories (each one is a game).
        Online mode asks the gateway via the SDK's ``available_environments``;
        if the SDK is missing it falls back to ``GET /api/games``.
        """
        if self.mode == "local":
            return self._discover_local()
        return self._discover_online()

    def _discover_local(self) -> list[str]:
        if not self.env_dir or not os.path.isdir(self.env_dir):
            logger.warning("discover_games: env_dir %r is not a directory",
                           self.env_dir)
            return []
        try:
            import arc_agi  # type: ignore
            arcade = arc_agi.Arcade(
                operation_mode=arc_agi.OperationMode.OFFLINE,
                environments_dir=self.env_dir,
            )
            ids = sorted(e.game_id for e in arcade.available_environments)
            if ids:
                return ids
        except Exception as exc:
            logger.info("arc_agi discovery unavailable (%s); scanning directory",
                        exc)
        # Directory-scan fallback: every immediate sub-directory is a game.
        ids = []
        for entry in sorted(os.listdir(self.env_dir)):
            full = os.path.join(self.env_dir, entry)
            if os.path.isdir(full):
                ids.append(entry)
        return ids

    def _discover_online(self) -> list[str]:
        try:
            import arc_agi  # type: ignore
            self._arcade = arc_agi.Arcade(
                operation_mode=arc_agi.OperationMode.COMPETITION,
                arc_base_url=self.gateway_url + "/",
                environments_dir="",
            )
            ids = sorted(e.game_id for e in self._arcade.available_environments)
            if ids:
                logger.info("discover_games: gateway exposed %d game(s)", len(ids))
                return ids
        except Exception as exc:
            logger.warning("arc_agi online discovery failed (%s); trying raw HTTP",
                           exc)
        # Raw-HTTP fallback: GET /api/games.
        try:
            url = f"{self.gateway_url}/api/games"
            with urlopen(Request(url), timeout=15) as resp:
                body = resp.read().decode("utf-8")
            data = json.loads(body) if body else []
            if isinstance(data, dict):
                data = data.get("games", data.get("environments", []))
            ids = []
            for item in data:
                if isinstance(item, str):
                    ids.append(item)
                elif isinstance(item, dict):
                    gid = item.get("game_id") or item.get("id") or item.get("name")
                    if gid:
                        ids.append(str(gid))
            return sorted(ids)
        except Exception:
            logger.exception("raw HTTP game discovery also failed")
            return []

    # ── run ───────────────────────────────────────────────────────────

    def run(
        self,
        llm_url: str = "http://localhost:8000/v1",
        model_name: str = "qwen3.8-27b-fp8",
        agent_config: Optional[dict] = None,
        game_ids: Optional[list[str]] = None,
    ) -> dict:
        """Execute the full competition run.

        Returns a summary dict::

            {
                "games_attempted": int,
                "games_completed": int,
                "total_levels": int,
                "mean_score": float,
                "elapsed_s": float,
                "per_game": {game_id: {...}},
                "scorecard": {...},
                "summary": {...},
            }
        """
        # Imported lazily so that ``import kaggle_adapter`` never pulls the
        # whole agent stack (and its optional deps) at module load time.
        from .eme_agent import EMEAgent

        ids = list(game_ids) if game_ids else self.discover_games()
        if not ids:
            logger.error("CompetitionRunner.run: no games discovered — aborting")
            return {"games_attempted": 0, "games_completed": 0,
                    "total_levels": 0, "mean_score": 0.0, "elapsed_s": 0.0,
                    "per_game": {}, "scorecard": {}, "summary": {}}

        logger.info("CompetitionRunner: %d game(s) to play in %s mode",
                    len(ids), self.mode)
        envs = [
            GameEnvironment(gid, mode=self.mode, env_dir=self.env_dir,
                            gateway_url=self.gateway_url)
            for gid in ids
        ]

        agent = EMEAgent(llm_base_url=llm_url, model_name=model_name,
                         config=agent_config)
        t0 = time.time()
        results = agent.run(envs)
        elapsed = time.time() - t0

        per_game: dict[str, dict] = {}
        total_levels = 0
        score_sum = 0.0
        completed = 0
        for gid, r in results.items():
            per_game[gid] = {
                "levels_completed": int(r.levels_completed),
                "total_levels": int(r.total_levels),
                "time_spent": round(float(r.time_spent), 3),
                "model_confidence": round(float(r.model_confidence), 4),
                "score_estimate": round(float(r.score_estimate), 4),
                "actions_per_level": dict(r.actions_per_level),
            }
            total_levels += int(r.levels_completed)
            score_sum += float(r.score_estimate)
            if r.levels_completed > 0:
                completed += 1

        # Enrich each environment's scorecard with the agent's own result so
        # write_submission() has a score_estimate even when the gateway does
        # not expose one (competition mode scores server-side).
        scorecard: dict[str, dict] = {}
        for gid, env in zip(ids, envs):
            card = env.get_scorecard()
            r = results.get(gid)
            if r is not None:
                card["levels_completed"] = int(r.levels_completed)
                card["total_levels"] = int(r.total_levels)
                card["score_estimate"] = round(float(r.score_estimate), 4)
                card["model_confidence"] = round(float(r.model_confidence), 4)
                card["time_spent"] = round(float(r.time_spent), 3)
                card["actions_per_level"] = dict(r.actions_per_level)
            scorecard[gid] = card
        summary = agent.get_run_summary()
        summary["games_attempted"] = len(ids)
        summary["games_completed"] = completed
        summary["total_levels"] = total_levels
        summary["mean_score"] = round(score_sum / max(1, len(ids)), 4)
        summary["elapsed_s"] = round(elapsed, 3)

        return {
            "games_attempted": len(ids),
            "games_completed": completed,
            "total_levels": total_levels,
            "mean_score": round(score_sum / max(1, len(ids)), 4),
            "elapsed_s": round(elapsed, 3),
            "per_game": per_game,
            "scorecard": scorecard,
            "summary": summary,
            "results": results,
        }

    # ── submission ────────────────────────────────────────────────────

    def write_submission(
        self,
        scorecard_data: dict,
        path: str = "/kaggle/working/submission.parquet",
    ) -> Optional[str]:
        """Write ``submission.parquet`` in the format Kaggle expects.

        The scored artefact is a one-row-per-game parquet with columns
        ``row_id`` (``"{game_id}_{level}"``), ``game_id`` and ``score``. The
        competition actually re-scores from the gateway's own scorecard, so
        this file is mostly a formality — but a malformed parquet silently
        scores 0.00, so we write it carefully and fall back to JSON when
        ``pandas``/``pyarrow`` are unavailable.
        """
        rows: list[dict] = []
        for gid, card in (scorecard_data or {}).items():
            levels = int((card or {}).get("levels_completed", 0) or 0)
            score = float((card or {}).get("score_estimate",
                                           (card or {}).get("score", 0.0)) or 0.0)
            rows.append({
                "row_id": f"{gid}_{levels}",
                "game_id": str(gid),
                "score": score,
            })
        if not rows:
            rows = [{"row_id": "1_0", "game_id": "1", "score": 0.0}]

        try:
            import pandas as pd  # type: ignore
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            pd.DataFrame(rows).to_parquet(path, index=False)
            logger.info("Wrote submission parquet: %s (%d rows)", path, len(rows))
            return path
        except Exception:
            logger.warning("parquet write unavailable; falling back to JSON",
                           exc_info=True)
        json_path = path.rsplit(".", 1)[0] + ".json"
        try:
            os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(rows, fh, indent=2)
            logger.info("Wrote submission JSON: %s (%d rows)", json_path, len(rows))
            return json_path
        except Exception:  # pragma: no cover
            logger.exception("JSON submission write also failed")
            return None

"""Unit tests for the request-budget scheduler (HarnessSolver._run_games_budget).

The engine, gateway and LLM are replaced by a fake session that consumes
requests at a fixed pace and completes a level every ``level_every``
requests. The scheduler itself (grants, parking, priority, deadline,
adaptive base) runs unmodified.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import pytest

from inference.framework import solver as sv


@dataclass
class _Run:
    game_id: str
    state: str = "playing"
    final_score: float | None = None
    solver_note: str | None = None
    levels_completed: int = 0
    number_of_levels: int = 4


@dataclass
class _Game:
    game_run: _Run
    finished: bool = False

    def finish_game(self) -> None:
        self.finished = True
        if self.game_run.final_score is None:
            self.game_run.final_score = float(self.game_run.levels_completed)
        if self.game_run.state == "playing":
            self.game_run.state = "finished"


@dataclass
class FakeSession:
    """Mimics the _HarnessGameSession surface the scheduler touches."""

    solver: Any
    game: _Game
    game_index: int
    level_every: int  # requests needed per level (0 = never progresses)
    request_seconds: float = 0.002
    request_cap: int | None = None
    grants: int = 0
    parked: bool = False
    requests: int = 0
    requests_at_last_level: int = 0
    finalized: bool = False
    grant_log: list[int] = field(default_factory=list)

    # --- surface used by the scheduler -------------------------------
    @property
    def request_count(self) -> int:
        return self.requests

    @property
    def levels_completed(self) -> int:
        return self.game.game_run.levels_completed

    @property
    def total_levels(self) -> int:
        return self.game.game_run.number_of_levels

    def requests_since_last_level(self) -> int:
        return self.requests - self.requests_at_last_level

    def is_finished(self) -> bool:
        run = self.game.game_run
        return run.state != "playing" or run.final_score is not None

    def budget_exhausted(self) -> bool:
        return self.request_cap is not None and self.requests >= self.request_cap

    def grant(self, requests: int) -> None:
        self.request_cap = self.requests + max(1, int(requests))
        self.grants += 1
        self.parked = False
        self.grant_log.append(int(requests))

    def play(self) -> None:
        run = self.game.game_run
        stop = self.solver._stop_event
        while not stop.is_set() and not self.budget_exhausted() and run.state == "playing":
            time.sleep(self.request_seconds)
            self.requests += 1
            if self.level_every and self.requests_since_last_level() >= self.level_every:
                run.levels_completed += 1
                self.requests_at_last_level = self.requests
                if run.levels_completed >= run.number_of_levels:
                    run.state = "won"
                    self.game.finish_game()
        if run.state == "playing" and self.budget_exhausted() and not stop.is_set():
            self.parked = True
        else:
            self.finalize()

    def finalize(self) -> None:
        self.finalized = True
        self.parked = False
        if self.game.game_run.final_score is None:
            if self.solver._stop_event.is_set() and self.game.game_run.state == "playing":
                self.game.game_run.state = "cancelled"
            self.game.finish_game()


def _solver(
    monkeypatch, sessions_spec: list[int], request_seconds: float = 0.002, **overrides
) -> tuple[sv.HarnessSolver, list[_Game], list[FakeSession]]:
    games = [_Game(_Run(game_id=f"g{i:02d}")) for i in range(len(sessions_spec))]
    kwargs: dict[str, Any] = dict(
        label="t",
        model="fake",
        concurrency=3,
        schedule_mode="budget",
        base_requests_per_game=10,
        grant_requests=4,
        max_requests_per_game=60,
        min_base_requests_per_game=3,
        end_buffer_s=0.0,
    )
    kwargs.update(overrides)
    solver = sv.HarnessSolver(**kwargs)
    made: list[FakeSession] = []

    def make_session(self, game, index, pass_index, local_server):
        s = FakeSession(
            solver=self, game=game, game_index=index, level_every=sessions_spec[index], request_seconds=request_seconds
        )
        made.append(s)
        return s

    monkeypatch.setattr(sv.HarnessSolver, "_make_session", make_session)
    monkeypatch.setattr(sv.HarnessSolver, "_process_start_epoch", staticmethod(lambda: time.time()))
    monkeypatch.setattr(sv.HarnessSolver, "_schedule_log", lambda self, msg: None)
    return solver, games, made


def test_phase1_floor_then_priority_regrants(monkeypatch):
    # g0 never progresses, g1 completes a level every 5 requests, g2 every 12
    solver, games, made = _solver(monkeypatch, [0, 5, 12], max_requests_per_game=40)
    asyncio.run(solver._run_games_budget(games))
    by_id = {s.game.game_run.game_id: s for s in made}
    # every game got exactly the base grant first
    assert all(s.grant_log[0] == 10 for s in made)
    # all games end closed with a score
    assert all(g.game_run.final_score is not None for g in games)
    # the progressing game won (4 levels x 5 requests = 20 < cap)
    assert by_id["g01"].game.game_run.state == "won"
    # the stale game hit the per-game cap and was finalized (never left open)
    assert by_id["g00"].finalized and by_id["g00"].requests <= 40
    # the progressing game was re-granted before the stale one exhausted its cap:
    # it needed 20 requests = base + >=3 chunks, all issued while g00 still had budget
    assert by_id["g01"].grants >= 3
    assert all(s.finalized for s in made)


def test_priority_prefers_later_levels_and_only_slowly_discounts_staleness():
    solver = sv.HarnessSolver(label="t", model="fake", level_hazard_per_request=0.02, level_solvable_prior=0.9)

    class S:
        def __init__(self, done, total, stale):
            self.levels_completed = done
            self.total_levels = total
            self._stale = stale

        def requests_since_last_level(self):
            return self._stale

    fresh_deep = solver._session_priority(S(3, 6, 2))
    fresh_shallow = solver._session_priority(S(0, 6, 2))
    stale_deep = solver._session_priority(S(3, 6, 60))
    very_stale_deep = solver._session_priority(S(3, 6, 400))
    finished = solver._session_priority(S(6, 6, 0))
    # later levels weigh more (metric), and 60 stale requests are still well
    # inside the flat region of the hazard model: a deep game that has gone
    # 60 requests without a level must still outrank a fresh shallow one
    assert fresh_deep > stale_deep > fresh_shallow
    # ...but an endless sink is eventually discounted below the fresh shallow game
    assert very_stale_deep < fresh_shallow
    assert finished == 0.0
    # posterior shape: flat then logistic decay with scale 1/h
    assert solver.level_still_solvable(0) == pytest.approx(0.9)
    assert solver.level_still_solvable(40) > 0.8
    assert solver.level_still_solvable(110) == pytest.approx(0.5, abs=0.02)
    assert solver.level_still_solvable(300) < 0.03


def test_deadline_stops_everything_and_closes_games(monkeypatch):
    # 6 slow games, tiny total runtime: the deadline must fire, every game
    # must still be closed (scored) and none may stay parked or running.
    solver, games, made = _solver(
        monkeypatch,
        [0] * 6,
        concurrency=2,
        total_runtime_s=0.6,
        base_requests_per_game=50,
        min_base_requests_per_game=5,
        max_requests_per_game=1000,
        request_seconds=0.05,
    )
    monkeypatch.setenv("ARC3_EXPECTED_REQUEST_S", "0.05")
    t0 = time.monotonic()
    asyncio.run(solver._run_games_budget(games))
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0
    assert all(g.game_run.final_score is not None for g in games)
    assert not any(s.parked for s in made)
    assert solver._stop_event.is_set()


def test_adaptive_base_shrinks_when_capacity_is_short(monkeypatch):
    # 8 games, 2 slots, each request 20ms, 1.0s total: capacity ~100 requests,
    # nominal base 50 x 8 = 400 will not fit -> base must shrink towards the
    # floor so every game still gets a turn before the deadline.
    solver, games, made = _solver(
        monkeypatch,
        [0] * 8,
        concurrency=2,
        total_runtime_s=1.0,
        base_requests_per_game=50,
        min_base_requests_per_game=4,
        max_requests_per_game=1000,
        request_seconds=0.02,
    )
    monkeypatch.setenv("ARC3_EXPECTED_REQUEST_S", "0.02")
    asyncio.run(solver._run_games_budget(games))
    started = [s for s in made if s.grants > 0]
    assert len(started) >= 6, [s.grants for s in made]
    # the early base grants were shrunk (capacity ~100 spread over 8 games);
    # the very last game in phase 1 may legitimately get the full base
    assert all(s.grant_log[0] < 50 for s in started[:-1]), [s.grant_log for s in made]
    assert all(s.grant_log[0] >= 4 for s in started)
    assert sum(s.requests for s in made) <= 140  # ~capacity, not runaway


def test_wallclock_mode_untouched(monkeypatch):
    solver = sv.HarnessSolver(label="t", model="fake", schedule_mode="wallclock", max_runtime_s_per_game=10.0)
    assert not solver.is_budget_mode
    assert solver.global_deadline_epoch() is None


class _RawState:
    state = "NOT_FINISHED"


class _CurState:
    raw = _RawState()
    levels_completed = 0
    available_actions = [1, 2, 3, 4]


def _real_session_with_exhausted_grant() -> sv._HarnessGameSession:
    """A real _HarnessGameSession whose request grant is exactly used up."""
    import threading

    class _Analyzer:
        request_count = 12

    class _RunObj:
        state = "playing"
        final_score = None
        history: list = []

    class _GameObj:
        game_run = _RunObj()
        current_state = _CurState()
        number_of_levels = 6

    session = sv._HarnessGameSession.__new__(sv._HarnessGameSession)
    session.solver = sv.HarnessSolver(label="t", model="fake", schedule_mode="budget", end_buffer_s=0.0)
    session.game = _GameObj()
    session.analyzer = _Analyzer()
    session.stop_event = threading.Event()
    session.request_cap = 12
    return session


def test_exhausted_grant_pauses_new_requests_but_does_not_block_actions():
    # Regression: the request that uses the last unit of a grant must still be
    # allowed to execute the actions its tool call chose. Before the fix,
    # step_env consulted the same predicate as the request loop and returned a
    # fake "stopped" no-op for the last request of every grant (25-game replay
    # went 34 -> 17 levels from that alone).
    session = _real_session_with_exhausted_grant()
    assert session.budget_exhausted()
    assert session.should_pause()  # no new LLM request may start
    assert not session.should_stop()  # ...but actions are still executable
    session.request_cap = 13
    assert not session.should_pause()

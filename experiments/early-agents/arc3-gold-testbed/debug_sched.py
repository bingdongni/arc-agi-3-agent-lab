import asyncio
import os
import time

import pytest

import test_scheduler as ts
from inference.framework import solver as sv


class MP:
    def setattr(self, obj, name, value):
        setattr(obj, name, value)

    def setenv(self, k, v):
        os.environ[k] = v


mp = MP()
solver, games, made = ts._solver(
    mp, [0] * 8, concurrency=2, total_runtime_s=1.0, base_requests_per_game=50,
    min_base_requests_per_game=4, max_requests_per_game=1000, request_seconds=0.02,
)
sv.HarnessSolver._schedule_log = lambda self, msg: print("[schedule]", msg, flush=True)
os.environ["ARC3_EXPECTED_REQUEST_S"] = "0.02"
print("deadline_in", solver.global_time_remaining_seconds())
t0 = time.monotonic()
asyncio.run(solver._run_games_budget(games))
print("elapsed", time.monotonic() - t0, [s.grants for s in made], [s.requests for s in made])

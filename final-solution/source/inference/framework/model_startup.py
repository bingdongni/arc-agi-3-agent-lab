"""One shared startup barrier; model requests never serve as readiness probes."""
from __future__ import annotations

import math
import threading
import time
from typing import Callable
from urllib.parse import urlparse
from urllib.request import urlopen


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return value


class ModelStartupGate:
    """Wait only before the first inference request, sharing health across games.

    The caller owns its game. The sole warmup owner may RESET it while waiting;
    no background thread touches a game or runs concurrently with its policy.
    """

    def __init__(self, health_url: str, *, timeout_s: float = 7200,
                 poll_s: float = 3, reset_s: float = 420,
                 probe: Callable[[], bool] | None = None):
        parsed = urlparse(health_url)
        if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
            raise ValueError('Model health URL must be absolute HTTP(S)')
        self.health_url = health_url
        self.timeout_s = _positive(timeout_s, 'timeout_s')
        self.poll_s = _positive(poll_s, 'poll_s')
        self.reset_s = _positive(reset_s, 'reset_s')
        self._started = time.monotonic()
        self._last_probe = -math.inf
        self._ready = False
        self._lock = threading.Lock()
        self._probe = probe or self._http_probe

    def _http_probe(self) -> bool:
        try:
            with urlopen(self.health_url, timeout=min(2.0, self.poll_s)) as response:
                return response.status == 200
        except (OSError, ValueError):
            return False

    def _is_ready(self) -> bool:
        with self._lock:
            if self._ready:
                return True
            now = time.monotonic()
            if now - self._last_probe >= self.poll_s:
                self._last_probe = now
                self._ready = bool(self._probe())
            return self._ready

    def wait(self, *, should_stop: Callable[[], bool], stop_event: threading.Event,
             reset: Callable[[], None] | None = None) -> bool:
        next_reset = time.monotonic() + self.reset_s
        while not should_stop():
            if self._is_ready():
                return True
            now = time.monotonic()
            remaining = self.timeout_s - (now - self._started)
            if remaining <= 0:
                raise TimeoutError(f'Model startup health did not become ready within {self.timeout_s:g}s')
            if reset is not None and now >= next_reset:
                reset()
                next_reset = time.monotonic() + self.reset_s
                continue
            until_reset = max(0.0, next_reset - now) if reset is not None else self.poll_s
            stop_event.wait(min(self.poll_s, remaining, until_reset))
        return False

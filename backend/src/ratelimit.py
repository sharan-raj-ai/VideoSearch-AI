"""Client-side rate limiting for provider calls."""

import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_SECONDS = 60.0


class LimiterBusy(Exception):
    """The required wait exceeds the caller's `max_wait`."""


class RateLimiter:
    """
    Sliding-window limiter: at most `rpm` acquires in any 60 s window.

    `acquire()` blocks until a slot is free. `rpm <= 0` means unlimited.
    With `max_wait`, it raises `LimiterBusy` instead of sleeping longer than that.
    Thread-safe (the lock is not held while sleeping); `clock` and `sleep` can be injected.
    """

    def __init__(
        self,
        rpm: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, max_wait: float | None = None) -> None:
        if self.rpm <= 0:
            return
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= WINDOW_SECONDS:
                    self._stamps.popleft()
                if len(self._stamps) < self.rpm:
                    self._stamps.append(now)
                    return
                wait = max(0.0, self._stamps[0] + WINDOW_SECONDS - now)
                if max_wait is not None and wait > max_wait:
                    raise LimiterBusy(f"rate limit busy, would wait {wait:.1f}s")
            self._sleep(wait)

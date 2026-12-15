"""Client-side rate limiting for provider calls."""

import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_SECONDS = 60.0


class RateLimiter:
    """
    Sliding-window limiter: at most `rpm` acquires in any 60 s window.

    `acquire()` blocks until a slot is free. `rpm <= 0` means unlimited.
    Thread-safe; `clock` and `sleep` can be injected for tests.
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

    def acquire(self) -> None:
        if self.rpm <= 0:
            return
        with self._lock:
            while True:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= WINDOW_SECONDS:
                    self._stamps.popleft()
                if len(self._stamps) < self.rpm:
                    self._stamps.append(now)
                    return
                self._sleep(max(0.0, self._stamps[0] + WINDOW_SECONDS - now))

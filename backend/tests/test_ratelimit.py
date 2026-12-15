"""RateLimiter: sliding 60 s window with an injectable clock."""

from src.ratelimit import RateLimiter


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_spaces_calls():
    t = FakeTime()
    limiter = RateLimiter(60, clock=t.clock, sleep=t.sleep)
    for _ in range(60):
        limiter.acquire()
    assert t.sleeps == []
    limiter.acquire()  # the 61st within 60 s must wait
    assert len(t.sleeps) == 1
    assert 59.0 <= sum(t.sleeps) <= 60.5


def test_rate_limiter_frees_slots_after_window():
    t = FakeTime()
    limiter = RateLimiter(2, clock=t.clock, sleep=t.sleep)
    limiter.acquire()
    limiter.acquire()
    t.now += 61
    limiter.acquire()
    assert t.sleeps == []


def test_rate_limiter_zero_is_unlimited():
    t = FakeTime()
    limiter = RateLimiter(0, clock=t.clock, sleep=t.sleep)
    for _ in range(500):
        limiter.acquire()
    assert t.sleeps == []

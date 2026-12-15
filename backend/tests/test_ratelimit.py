"""RateLimiter: sliding 60 s window with an injectable clock."""

import threading

import pytest

from src.ratelimit import LimiterBusy, RateLimiter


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


def test_max_wait_raises_busy_without_sleeping():
    t = FakeTime()
    limiter = RateLimiter(1, clock=t.clock, sleep=t.sleep)
    limiter.acquire(max_wait=2.0)
    with pytest.raises(LimiterBusy):
        limiter.acquire(max_wait=2.0)
    assert t.sleeps == []


def test_max_wait_allows_short_waits():
    t = FakeTime()
    limiter = RateLimiter(1, clock=t.clock, sleep=t.sleep)
    limiter.acquire()
    t.now += 59
    limiter.acquire(max_wait=2.0)  # needs ~1 s
    assert len(t.sleeps) == 1


def test_threads_do_not_serialize_behind_sleeper_and_respect_rpm():
    lock = threading.Lock()
    state = {"now": 1000.0}
    stamps: list[float] = []
    sleeping = threading.Event()
    release = threading.Event()

    def clock():
        with lock:
            return state["now"]

    def sleep(seconds):
        sleeping.set()
        release.wait(5)  # block: the other thread must still be able to run
        with lock:
            state["now"] += seconds

    limiter = RateLimiter(2, clock=clock, sleep=sleep)
    limiter.acquire()
    limiter.acquire()

    def worker():
        limiter.acquire()
        stamps.append(clock())

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for th in threads:
        th.start()
    assert sleeping.wait(5)
    # While a waiter sleeps, the lock is free: a max_wait caller gets its answer immediately.
    with pytest.raises(LimiterBusy):
        limiter.acquire(max_wait=0.0)
    release.set()
    for th in threads:
        th.join(5)
    assert len(stamps) == 2
    # Both got in (after the window moved), and no window of 60 s holds more than rpm=2 stamps.
    all_stamps = sorted([1000.0, 1000.0, *stamps])
    for i, first in enumerate(all_stamps):
        assert len([x for x in all_stamps[i:] if x - first < 60]) <= 2

"""Thread-safe per-host publisher pacing with shared Retry-After backoff."""
import math
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

from requests.adapters import HTTPAdapter


class FetchError(Exception):
    pass


class RateLimited(FetchError):
    pass


def retry_after(value):
    if not value:
        return 0
    try:
        if value.strip().isdigit():
            return int(value)
        dt = parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, dt.timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        return 0


@dataclass
class Host:
    interval: float
    next_at: float = 0.0
    successes: int = 0
    _queue_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _state_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


class CircuitBreaker:
    def __init__(self, threshold=None, cooldown=None):
        self.threshold = max(1, int(threshold or os.getenv("PUBLISHER_BREAKER_THRESHOLD") or 3))
        self.cooldown = float(cooldown or os.getenv("PUBLISHER_BREAKER_COOLDOWN_SEC") or 600)
        self._lock = threading.Lock()
        self._failures = defaultdict(int)
        self._open_until = {}

    def check(self, host):
        with self._lock:
            remaining = self._open_until.get(host, 0) - time.monotonic()
        if remaining > 0:
            raise RateLimited(f"publisher_direct circuit open on {host} ({remaining:.0f}s left)")

    def record(self, host, status):
        with self._lock:
            if status in (429, 503):
                self._failures[host] += 1
                if self._failures[host] >= self.threshold:
                    self._open_until[host] = time.monotonic() + self.cooldown
            else:
                self._failures.pop(host, None)
                self._open_until.pop(host, None)

    def reset(self):
        with self._lock:
            self._failures.clear()
            self._open_until.clear()


BREAKER = CircuitBreaker()


class HostPacer:
    def __init__(self, minimum=2.5, maximum=30.0):
        if not 0 < minimum <= maximum or not math.isfinite(maximum):
            raise ValueError("expected 0 < min interval <= max interval")
        self.minimum = minimum
        self.maximum = maximum
        self._lock = threading.Lock()
        self.hosts = defaultdict(lambda: Host(minimum))
        self.throttles = 0

    def _host(self, host):
        key = (host or "").lower()
        with self._lock:
            return self.hosts[key]

    def wait(self, host):
        state = self._host(host)
        # Serialize waiters per host while keeping _state_lock unheld during sleep
        # so concurrent record() calls immediately propagate 429 / Retry-After backoff.
        with state._queue_lock:
            while True:
                with state._state_lock:
                    now = time.monotonic()
                    delay = state.next_at - now
                    if delay <= 0:
                        state.next_at = now + state.interval
                        return
                time.sleep(delay)

    def record(self, host, status, header=None):
        state = self._host(host)
        with state._state_lock:
            state.successes = state.successes + 1 if status == 200 else 0
            if status in (429, 503):
                state.interval = min(self.maximum, 2 * state.interval)
                cooldown = max(state.interval, retry_after(header))
                state.next_at = max(state.next_at, time.monotonic() + cooldown)
            elif state.successes == 20:
                state.interval = max(self.minimum, state.interval * 0.9)
                state.successes = 0
        if status == 429:
            with self._lock:
                self.throttles += 1

    def snapshot(self):
        with self._lock:
            throttles = self.throttles
            items = list(self.hosts.items())
        intervals = {}
        for host, state in items:
            with state._state_lock:
                intervals[host] = round(state.interval, 3)
        return throttles, intervals


class PublisherAdapter(HTTPAdapter):
    # No hidden urllib3 retries. Requests dispatches redirects through send again.
    def __init__(self, pacer, *, staging):
        super().__init__(max_retries=0)
        self.pacer = pacer
        self.staging = staging

    def send(self, request, **kwargs):
        host = (urlparse(request.url).hostname or "").lower()
        breaker = None if self.staging else BREAKER
        for attempt in range(4):
            if breaker:
                breaker.check(host)
            self.pacer.wait(host)
            response = super().send(request, **kwargs)
            status = response.status_code
            self.pacer.record(host, status, response.headers.get("Retry-After"))
            if breaker:
                breaker.record(host, status)
            if status in (429, 503):
                response.close()
                if breaker:
                    breaker.check(host)
                if attempt == 3:
                    # Respect the last cooldown even if the caller exits immediately.
                    self.pacer.wait(host)
                    raise RateLimited(f"publisher_direct HTTP {status} on {host}")
                continue
            if self.staging and status != 200 and not response.is_redirect:
                response.close()
                raise FetchError(f"publisher_direct HTTP {status}")
            return response

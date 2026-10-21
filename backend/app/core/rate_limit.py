"""In-memory, per-account rate limits.

Keyed by account (email for login attempts, user id for heavy work), not by
IP address: behind the Hugging Face proxy every request can arrive from the
same address, so an IP limit would throttle all users together.

In-memory is enough here: the backend runs as one process, and a restart
clearing the counters is harmless. A multi-process deployment would need a
shared store (e.g. Redis) instead.

Limits come from settings (app/core/config.py), so they can be raised on the
deployed Space without a code change:

    LOGIN_MAX_FAILURES / LOGIN_WINDOW_MINUTES   failed logins per email
    PIPELINE_RUNS_PER_HOUR                      recommendation runs per user
    RESUME_UPLOADS_PER_HOUR                     resume uploads per user
"""

import math
import threading
import time
from collections import deque
from typing import Callable, Hashable

from fastapi import Depends, HTTPException, status

from app.core.config import settings
from app.core.security import get_current_user
from app.models.models import User


class SlidingWindowLimiter:
    """At most `max_events` events per key in any `window_seconds` window."""

    def __init__(self, max_events: int, window_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.max_events = max_events
        self.window_seconds = window_seconds
        self._clock = clock
        self._events: dict[Hashable, deque[float]] = {}
        self._lock = threading.Lock()

    def _prune(self, key: Hashable, now: float) -> deque[float]:
        events = self._events.setdefault(key, deque())
        while events and now - events[0] >= self.window_seconds:
            events.popleft()
        return events

    def is_limited(self, key: Hashable) -> bool:
        with self._lock:
            return len(self._prune(key, self._clock())) >= self.max_events

    def record(self, key: Hashable) -> None:
        with self._lock:
            now = self._clock()
            self._prune(key, now).append(now)

    def try_acquire(self, key: Hashable) -> bool:
        """Record an event if under the limit; False (nothing recorded) if not."""
        with self._lock:
            now = self._clock()
            events = self._prune(key, now)
            if len(events) >= self.max_events:
                return False
            events.append(now)
            return True

    def retry_after_seconds(self, key: Hashable) -> int:
        with self._lock:
            now = self._clock()
            events = self._prune(key, now)
            if len(events) < self.max_events:
                return 0
            return max(1, math.ceil(self.window_seconds - (now - events[0])))

    def reset(self, key: Hashable) -> None:
        with self._lock:
            self._events.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


login_failures = SlidingWindowLimiter(settings.LOGIN_MAX_FAILURES, settings.LOGIN_WINDOW_MINUTES * 60)
pipeline_runs = SlidingWindowLimiter(settings.PIPELINE_RUNS_PER_HOUR, 3600)
resume_uploads = SlidingWindowLimiter(settings.RESUME_UPLOADS_PER_HOUR, 3600)

ALL_LIMITERS = (login_failures, pipeline_runs, resume_uploads)


def too_many_requests(limiter: SlidingWindowLimiter, key: Hashable, what: str) -> HTTPException:
    seconds = limiter.retry_after_seconds(key)
    minutes = max(1, math.ceil(seconds / 60))
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=f"Too many {what}. Please try again in {minutes} minute{'s' if minutes != 1 else ''}.",
        headers={"Retry-After": str(seconds)},
    )


def limit_pipeline_runs(current_user: User = Depends(get_current_user)) -> None:
    """Route dependency for the /agent/* pipeline routes. Each run is ~30 s of
    CPU plus a Groq call; on a 2-vCPU Space a few in parallel slow everyone."""
    if not pipeline_runs.try_acquire(current_user.id):
        raise too_many_requests(pipeline_runs, current_user.id, "recommendation runs")


def limit_resume_uploads(current_user: User = Depends(get_current_user)) -> None:
    """Route dependency for POST /resume/upload (full extraction: spaCy,
    SkillNER, the certification model)."""
    if not resume_uploads.try_acquire(current_user.id):
        raise too_many_requests(resume_uploads, current_user.id, "resume uploads")

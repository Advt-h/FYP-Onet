"""Per-account rate limits on login attempts, pipeline runs and uploads."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core import rate_limit
from app.core.rate_limit import SlidingWindowLimiter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# ---------------------------------------------------------------------------
# The limiter itself
# ---------------------------------------------------------------------------


def test_allows_up_to_the_limit_then_blocks_until_the_window_passes():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(max_events=3, window_seconds=60, clock=clock)

    assert [limiter.try_acquire("a") for _ in range(4)] == [True, True, True, False]
    assert limiter.retry_after_seconds("a") == 60

    clock.now += 30
    assert limiter.try_acquire("a") is False
    assert limiter.retry_after_seconds("a") == 30

    clock.now += 30
    assert limiter.try_acquire("a") is True


def test_keys_are_independent_and_reset_clears_one():
    limiter = SlidingWindowLimiter(max_events=1, window_seconds=60, clock=FakeClock())

    assert limiter.try_acquire("a") and limiter.try_acquire("b")
    assert not limiter.try_acquire("a")

    limiter.reset("a")
    assert limiter.try_acquire("a")


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------


def _login(client, email, password):
    return client.post("/auth/login", data={"username": email, "password": password})


def test_login_locks_after_repeated_failures_even_with_the_right_password(client, register_user):
    register_user("victim@example.com", "correct-horse-battery")

    for _ in range(rate_limit.login_failures.max_events):
        assert _login(client, "victim@example.com", "wrong-password").status_code == 401

    locked = _login(client, "victim@example.com", "correct-horse-battery")
    assert locked.status_code == 429
    assert int(locked.headers["Retry-After"]) > 0

    # Another account is unaffected.
    register_user("other@example.com", "correct-horse-battery")
    assert _login(client, "other@example.com", "correct-horse-battery").status_code == 200


def test_the_lock_is_per_email_whatever_the_capitalisation(client, register_user):
    register_user("victim@example.com", "correct-horse-battery")
    for _ in range(rate_limit.login_failures.max_events):
        _login(client, "Victim@Example.com", "wrong-password")

    assert _login(client, "victim@example.com", "correct-horse-battery").status_code == 429


def test_a_successful_login_clears_earlier_failures(client, register_user):
    register_user("typo@example.com", "correct-horse-battery")
    limit = rate_limit.login_failures.max_events

    for _ in range(limit - 1):
        _login(client, "typo@example.com", "wrong-password")
    assert _login(client, "typo@example.com", "correct-horse-battery").status_code == 200

    for _ in range(limit - 1):
        assert _login(client, "typo@example.com", "wrong-password").status_code == 401


def test_unknown_emails_are_limited_the_same_way(client):
    """Same behaviour as a real account, so the limit can't be used to find
    out which emails are registered."""
    for _ in range(rate_limit.login_failures.max_events):
        assert _login(client, "ghost@example.com", "whatever-pw").status_code == 401
    assert _login(client, "ghost@example.com", "whatever-pw").status_code == 429


# ---------------------------------------------------------------------------
# Pipeline runs and uploads
# ---------------------------------------------------------------------------


@pytest.fixture()
def heavy_client(db_session):
    from app.api.agent import router as agent_router
    from app.api.auth import router as auth_router
    from app.api.resume import router as resume_router
    from app.db.database import get_db

    app = FastAPI()
    for router in (auth_router, agent_router, resume_router):
        app.include_router(router)
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        client.post("/auth/register", json={"email": "heavy@example.com", "password": "long-enough-pw"})
        token = _login(client, "heavy@example.com", "long-enough-pw").json()["access_token"]
        client.headers["Authorization"] = f"Bearer {token}"
        yield client


def test_pipeline_runs_are_limited_per_user(heavy_client, monkeypatch):
    monkeypatch.setattr(rate_limit.pipeline_runs, "max_events", 2)

    # No resume on file, so each allowed run stops early with a 400 -- cheap,
    # and still counted.
    statuses = [
        heavy_client.post("/agent/run-pipeline-cached", data={"target_role": "Software Developers"}).status_code
        for _ in range(3)
    ]
    assert statuses == [400, 400, 429]


def test_resume_uploads_are_limited_per_user(heavy_client, monkeypatch):
    from app.pipeline import pipeline

    def fake_extraction(state):
        state["extracted_skills"] = []
        state["extracted_certifications"] = []
        state["extracted_education"] = []
        return state

    monkeypatch.setattr(pipeline, "_extract_resume_into", fake_extraction)
    monkeypatch.setattr(rate_limit.resume_uploads, "max_events", 1)

    pdf = {"file": ("cv.pdf", b"%PDF-1.4 x", "application/pdf")}
    assert heavy_client.post("/resume/upload", files=pdf).status_code == 200
    assert heavy_client.post("/resume/upload", files=pdf).status_code == 429

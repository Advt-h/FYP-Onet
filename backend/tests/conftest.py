"""Shared pytest fixtures for the backend test suite.

Three things worth knowing before adding tests here.

1. The ``*_standalone.py`` files in this directory are NOT tests. Each is an
   investigation script with a ``main()`` and print output, kept as the
   record of how reg/tau/thresholds and extraction heuristics were chosen.
   Pytest would import all of them (pulling in spaCy, en_cv_info_extr and the
   full vocabulary build) and collect almost nothing, so they are excluded
   below via ``collect_ignore_glob``. Run one directly when you want its
   report:  ``python tests/test_sinkhorn_standalone.py``

2. Tests that need the CareerBERT embedding model are marked
   ``@pytest.mark.embeddings``. They are slow and need the model cached
   locally. For a fast loop:  ``pytest -m "not embeddings"``

3. The ``golden`` fixture captures a baseline from the CURRENT code the first
   time it runs, then asserts against it on every run after. That is what
   makes it safe to refactor the scoring path: capture the baseline before
   you start, and any change in output fails the test instead of silently
   changing the numbers your paper reports. Re-baseline deliberately with
   ``pytest --update-golden``.
"""

import json
import os
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Environment, set before anything imports app.*
# ---------------------------------------------------------------------------

# app.core.config's Settings has no default for SECRET_KEY, so importing it
# without a .env present (a fresh clone, or CI) would fail at collection.
os.environ.setdefault("SECRET_KEY", "test-secret-key-never-used-outside-tests")

# No PYTHONHASHSEED here. app/main.py used to require it; extraction no longer
# depends on the hash seed, and test_extraction_determinism.py checks that
# across fresh processes.


collect_ignore_glob = ["*_standalone.py"]


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    """The rate limiters (app/core/rate_limit.py) are process-wide, so one
    test's failed logins would otherwise count against the next test."""
    from app.core.rate_limit import ALL_LIMITERS

    for limiter in ALL_LIMITERS:
        limiter.clear()
    yield
    for limiter in ALL_LIMITERS:
        limiter.clear()


# ---------------------------------------------------------------------------
# Golden baselines
# ---------------------------------------------------------------------------

GOLDEN_DIR = Path(__file__).parent / "golden"


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Rewrite golden baselines from this run instead of asserting against them.",
    )


def assert_close(current, expected, path="", tolerance=1e-9):
    """Recursively compare JSON-shaped structures, with a tolerance on floats.

    Reports the full key path on the first mismatch -- comparing two 42-role
    rankings with a bare == tells you only that something moved.
    """
    if isinstance(expected, dict):
        assert isinstance(current, dict), f"{path or 'root'}: expected a dict, got {type(current).__name__}"
        assert set(current) == set(expected), (
            f"{path or 'root'}: keys differ.\n"
            f"  only in current:  {sorted(set(current) - set(expected))}\n"
            f"  only in baseline: {sorted(set(expected) - set(current))}"
        )
        for key in expected:
            assert_close(current[key], expected[key], f"{path}.{key}" if path else str(key), tolerance)

    elif isinstance(expected, list):
        assert isinstance(current, list), f"{path}: expected a list, got {type(current).__name__}"
        assert len(current) == len(expected), (
            f"{path}: length differs -- baseline {len(expected)}, current {len(current)}"
        )
        for i, item in enumerate(expected):
            assert_close(current[i], item, f"{path}[{i}]", tolerance)

    elif isinstance(expected, float) or isinstance(current, float):
        assert current == pytest.approx(expected, abs=tolerance, rel=tolerance), (
            f"{path}: {current!r} != baseline {expected!r} (tolerance {tolerance})"
        )

    else:
        assert current == expected, f"{path}: {current!r} != baseline {expected!r}"


@pytest.fixture()
def golden(request):
    """Return a callable: ``golden(name, value)`` asserts ``value`` against the
    stored baseline ``tests/golden/<name>.json``.

    On the very first run (or with --update-golden) the baseline is written
    and the test is skipped with a message telling you to re-run. Capture your
    baselines BEFORE a refactor, while the code is still known-good.
    """

    def _golden(name: str, value, tolerance: float = 1e-9) -> None:
        path = GOLDEN_DIR / f"{name}.json"
        # Round-trip through JSON so the comparison sees exactly what was
        # stored (tuples become lists, numpy floats become floats).
        current = json.loads(json.dumps(value, sort_keys=True, default=float))

        if request.config.getoption("--update-golden") or not path.exists():
            GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            pytest.skip(f"golden baseline written to tests/golden/{name}.json -- re-run to assert against it")

        expected = json.loads(path.read_text(encoding="utf-8"))
        assert_close(current, expected, tolerance=tolerance)

    return _golden


# ---------------------------------------------------------------------------
# Database + API client
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_session():
    """A fresh in-memory SQLite database per test.

    StaticPool keeps every connection pointed at the same in-memory database
    (the default pool would hand out a new, empty one per connection), and
    check_same_thread=False matches how app/db/database.py builds the real
    engine, so TestClient's threadpool can use it.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db.database import Base
    from app.models import models  # noqa: F401 -- registers the tables on Base

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSession()

    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(db_session):
    """TestClient over the auth + profile routers.

    Deliberately assembled here rather than importing ``app.main.app``: main
    pulls in the pipeline, which imports spaCy, en_cv_info_extr and torch and
    adds ~10s to collection. These routers are what the profile/metadata work
    touches, so this is the surface worth covering fast. Add a router here
    when you start testing it.
    """
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.auth import router as auth_router
    from app.api.profile import router as profile_router
    from app.db.database import get_db

    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(profile_router)
    app.dependency_overrides[get_db] = lambda: db_session

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def register_user(client):
    """Register a user and return their bearer headers. Call with a distinct
    email to create a second user in the same test."""

    def _register(email: str = "tester@example.com", password: str = "correct-horse-battery") -> dict:
        response = client.post("/auth/register", json={"email": email, "password": password})
        assert response.status_code == 201, response.text

        response = client.post("/auth/login", data={"username": email, "password": password})
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return _register


@pytest.fixture()
def auth_headers(register_user):
    return register_user()

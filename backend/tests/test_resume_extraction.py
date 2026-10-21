"""Resume upload runs the same full extraction as the pipeline, and caches
only complete results.

Before this, POST /resume/upload ran extract_skills() alone over the whole
text -- no section-aware parsing, no SkillNER, no certifications or education
-- and cached that. The Recommendation page scores straight from the cache,
so the extraction the paper describes never reached a score in the React app.

The fast tests replace the extraction step with a stub so they only pin the
caching and error contract. The last test runs the real extraction on a
generated PDF and is marked ``skillner`` (it loads spaCy and SkillNER).
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.models.models import User, UserMetadata, UserSkill
from app.pipeline import pipeline
from app.pipeline.pipeline import (
    NoCachedResumeError,
    ResumeExtractionError,
    extract_and_cache_resume,
    run_pipeline_cached,
)
from app.services.skill_extractor import EXTRACTOR_VERSION

PDF_A = b"%PDF-1.4 resume A"
PDF_B = b"%PDF-1.4 resume B"

SKILLS = [
    {"skill": "python", "tier": 0, "method": "alias", "score": 100.0, "source": "resume"},
    {"skill": "docker (software)", "tier": 4, "method": "skillner", "score": 100.0, "source": "resume"},
]
CERTIFICATIONS = ["AWS Certified Developer"]
EDUCATION = [{"date_start": "2023", "date_end": "2027", "raw_text": "B.E. CSE"}]


@pytest.fixture()
def user(db_session):
    user = User(email="resume@example.com", hashed_password="not-used")
    db_session.add(user)
    db_session.commit()
    return user


@pytest.fixture()
def fake_extraction(monkeypatch):
    """Replace the extraction step; record how often it runs. Set
    `fail_stage` to make it report a stage error the way @stage does."""

    class Fake:
        def __init__(self):
            self.calls = 0
            self.fail_stage = None

        def __call__(self, state):
            self.calls += 1
            if self.fail_stage:
                state["stage_errors"][self.fail_stage] = "RuntimeError: boom"
                return state
            state["extracted_skills"] = [dict(s) for s in SKILLS]
            state["extracted_certifications"] = list(CERTIFICATIONS)
            state["extracted_education"] = [dict(e) for e in EDUCATION]
            return state

    fake = Fake()
    monkeypatch.setattr(pipeline, "_extract_resume_into", fake)
    return fake


def test_a_new_resume_caches_skills_certifications_and_education(db_session, user, fake_extraction):
    result = extract_and_cache_resume(db_session, user.id, PDF_A)

    assert result["from_cache"] is False
    assert result["extracted_skills"] == SKILLS

    metadata = db_session.query(UserMetadata).filter_by(user_id=user.id).one()
    assert metadata.extracted_skills == SKILLS
    assert metadata.extracted_certifications == CERTIFICATIONS
    assert metadata.extracted_education == EDUCATION
    assert metadata.extractor_version == EXTRACTOR_VERSION
    assert metadata.resume_hash is not None


def test_the_same_file_is_served_from_cache(db_session, user, fake_extraction):
    extract_and_cache_resume(db_session, user.id, PDF_A)
    again = extract_and_cache_resume(db_session, user.id, PDF_A)

    assert again["from_cache"] is True
    assert again["extracted_skills"] == SKILLS
    assert fake_extraction.calls == 1


def test_a_different_file_is_extracted_again(db_session, user, fake_extraction):
    extract_and_cache_resume(db_session, user.id, PDF_A)
    extract_and_cache_resume(db_session, user.id, PDF_B)

    assert fake_extraction.calls == 2


@pytest.mark.parametrize("stage", ["parse_resume", "extract_and_profile"])
def test_a_failed_extraction_raises_and_caches_nothing(db_session, user, fake_extraction, stage):
    fake_extraction.fail_stage = stage

    with pytest.raises(ResumeExtractionError) as raised:
        extract_and_cache_resume(db_session, user.id, PDF_A)
    assert raised.value.stage == stage

    metadata = db_session.query(UserMetadata).filter_by(user_id=user.id).first()
    assert metadata is None or metadata.resume_hash is None, "a failed extraction was cached"


def test_generate_refuses_skills_cached_by_an_older_extractor(db_session, user):
    """No file on Generate + skills from an older extractor (e.g. the old
    basic-matcher upload) must ask for a re-upload, not score stale skills."""
    db_session.add(
        UserMetadata(
            user_id=user.id,
            resume_hash="stale",
            extracted_skills=SKILLS,
            extractor_version=EXTRACTOR_VERSION - 1,
        )
    )
    db_session.commit()

    with pytest.raises(NoCachedResumeError):
        run_pipeline_cached(db_session, user, None, "Software Developers")


# ---------------------------------------------------------------------------
# The HTTP route
# ---------------------------------------------------------------------------


@pytest.fixture()
def upload_client(db_session):
    from app.api.auth import router as auth_router
    from app.api.resume import router as resume_router
    from app.db.database import get_db

    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(resume_router)
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        client.post("/auth/register", json={"email": "up@example.com", "password": "long-enough-pw"})
        token = client.post(
            "/auth/login", data={"username": "up@example.com", "password": "long-enough-pw"}
        ).json()["access_token"]
        client.headers["Authorization"] = f"Bearer {token}"
        yield client


def test_upload_route_returns_and_lists_the_full_extraction(upload_client, db_session, fake_extraction):
    response = upload_client.post("/resume/upload", files={"file": ("cv.pdf", PDF_A, "application/pdf")})

    assert response.status_code == 200
    assert response.json()["extracted_skills"] == SKILLS
    listed = {row.skill_name for row in db_session.query(UserSkill).filter_by(source="resume")}
    assert listed == {"python", "docker (software)"}


def test_upload_route_reports_an_unreadable_pdf_as_400(upload_client, fake_extraction):
    fake_extraction.fail_stage = "parse_resume"
    response = upload_client.post("/resume/upload", files={"file": ("cv.pdf", PDF_A, "application/pdf")})
    assert response.status_code == 400


def test_upload_route_reports_an_extraction_crash_as_500(upload_client, fake_extraction):
    fake_extraction.fail_stage = "extract_and_profile"
    response = upload_client.post("/resume/upload", files={"file": ("cv.pdf", PDF_A, "application/pdf")})
    assert response.status_code == 500


# ---------------------------------------------------------------------------
# The real extraction, on a generated PDF
# ---------------------------------------------------------------------------


def _make_resume_pdf() -> bytes:
    import fitz

    document = fitz.open()
    page = document.new_page()
    y = 72
    for text, size in [
        ("Advait Example", 20),
        ("SKILLS", 14),
        ("Python, Docker, Kubernetes, PostgreSQL, React, Jenkins", 10),
        ("EXPERIENCE", 14),
        ("Software Intern, Example Corp  Jan 2025 - Jun 2025", 10),
        ("- Built REST APIs with FastAPI and deployed them with Docker.", 10),
        ("EDUCATION", 14),
        ("B.E. Computer Science, Example Institute  2023 - 2027", 10),
    ]:
        page.insert_text((72, y), text, fontsize=size)
        y += size + 14
    data = document.tobytes()
    document.close()
    return data


@pytest.mark.skillner
def test_real_upload_runs_the_section_aware_extraction(db_session, user):
    result = extract_and_cache_resume(db_session, user.id, _make_resume_pdf())

    skills = result["extracted_skills"]
    names = {entry["skill"] for entry in skills}
    assert "python" in names

    # Only the full extraction path tags provenance; the old upload route's
    # extract_skills() output had no "source" key at all.
    assert skills and all(entry.get("source") == "resume" for entry in skills)

    metadata = db_session.query(UserMetadata).filter_by(user_id=user.id).one()
    assert metadata.extractor_version == EXTRACTOR_VERSION
    assert metadata.extracted_certifications is not None
    assert metadata.extracted_education is not None

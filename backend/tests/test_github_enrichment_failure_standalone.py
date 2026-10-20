"""Step 12 -- GitHub enrichment failure is now VISIBLE, not silent.

Covers the integration point the two lower-level standalone tests
(test_github_client_standalone.py, test_user_metadata_standalone.py) don't:
enrich_with_github_skills_tool() itself, and specifically that a failed
GitHub fetch

  1. lands a real, human-readable message in state["stage_errors"]
     (instead of being swallowed one layer below @stage's error capture), and
  2. persists github_fetch_status="failed" so the NEXT run retries instead of
     serving the empty result for the 24h TTL, and
  3. recovers cleanly on a later successful run -- no TTL wait, no manual DB
     surgery.

This is the automated form of the manual test in Step 12's brief: "set a bad
token, run the pipeline, confirm the error surfaces and the DB status is
'failed' -- then fix it and confirm a normal run without waiting out any TTL."

No network. _extract_github_skills() is monkeypatched, so this doesn't touch
GitHub or SkillNER -- it's purely about the tool's failure/recovery bookkeeping.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import Base
from app.models.models import User, UserProfile
from app.pipeline import pipeline
from app.pipeline.pipeline import enrich_with_github_skills_tool
from app.pipeline.state import create_initial_state
from app.services.github_client import GitHubFetchError
from app.services.user_metadata_service import get_or_create_metadata

engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

_CANNED_GITHUB_SKILLS = [
    {
        "skill": "django",
        "tier": 1,
        "method": "exact_priority",
        "score": 100.0,
        "in_vocabulary": True,
        "source": "github",
    }
]


def main() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    user = User(email="gh-enrich-test@example.com", hashed_password="x")
    db.add(user)
    db.commit()
    db.refresh(user)
    db.add(UserProfile(user_id=user.id, name="Test", github_username="octocat"))
    db.commit()

    print("=" * 70)
    print("1. A FAILED GitHub fetch surfaces in state['stage_errors'] and")
    print("   persists github_fetch_status='failed'")
    print("=" * 70)

    def _boom(_username):
        raise GitHubFetchError(
            "fetch_user_repos(username='octocat'): GitHub API rate limit exceeded "
            "(HTTP 403) -- set GITHUB_TOKEN to raise the limit from 60/hour to 5,000/hour",
            "rate_limit",
        )

    original_extract = pipeline._extract_github_skills
    pipeline._extract_github_skills = _boom
    try:
        state = create_initial_state(b"", target_role="Software Developers")
        state["extracted_skills"] = [
            {"skill": "python", "tier": 1, "method": "exact_priority", "score": 100.0,
             "in_vocabulary": True, "source": "resume"}
        ]
        state["user_profile"] = {"skill_names": ["python"]}
        state = enrich_with_github_skills_tool(state, db, user)
    finally:
        pipeline._extract_github_skills = original_extract

    gh_error = state["stage_errors"].get("enrich_with_github_skills")
    print(f"state['stage_errors']['enrich_with_github_skills'] = {gh_error!r}")
    assert gh_error, "Expected a GitHub-specific entry in stage_errors after a failed fetch"
    assert "octocat" in gh_error and "rate limit" in gh_error.lower(), (
        "Expected the error to name the username and the concrete cause"
    )
    print("  -> PASSED (real reason surfaced, not swallowed)\n")

    metadata = get_or_create_metadata(db, user.id)
    print(f"metadata.github_fetch_status = {metadata.github_fetch_status!r}")
    print(f"metadata.extracted_github_skills = {metadata.extracted_github_skills!r}")
    assert metadata.github_fetch_status == "failed", "Expected github_fetch_status='failed'"
    print("  -> PASSED (failure recorded in the DB)\n")

    # The failed fetch must NOT have polluted the merged profile.
    assert [s["skill"] for s in state["extracted_skills"]] == ["python"], (
        "A failed GitHub fetch should leave extracted_skills untouched"
    )
    print("  -> PASSED (resume-only skills left intact)\n")

    print("=" * 70)
    print("2. A later SUCCESSFUL run recovers with no TTL wait / DB surgery")
    print("=" * 70)

    pipeline._extract_github_skills = lambda _username: list(_CANNED_GITHUB_SKILLS)
    try:
        state = create_initial_state(b"", target_role="Software Developers")
        state["extracted_skills"] = [
            {"skill": "python", "tier": 1, "method": "exact_priority", "score": 100.0,
             "in_vocabulary": True, "source": "resume"}
        ]
        state["user_profile"] = {"skill_names": ["python"]}
        state = enrich_with_github_skills_tool(state, db, user)
    finally:
        pipeline._extract_github_skills = original_extract

    assert "enrich_with_github_skills" not in state["stage_errors"], (
        "Expected no stage error on the successful retry"
    )
    merged = sorted(s["skill"] for s in state["extracted_skills"])
    print(f"merged extracted_skills = {merged}")
    assert merged == ["django", "python"], "Expected the GitHub skill merged into the profile"

    metadata = get_or_create_metadata(db, user.id)
    print(f"metadata.github_fetch_status = {metadata.github_fetch_status!r}")
    assert metadata.github_fetch_status == "success", "Expected status flipped back to 'success'"
    print("  -> PASSED (clean recovery: error cleared, skill merged, status='success')\n")

    print("=" * 70)
    print("SUMMARY: all checks passed")
    print("=" * 70)
    db.close()


if __name__ == "__main__":
    main()

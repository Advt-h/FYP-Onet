from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import Base
from app.models.models import User
from app.services.user_metadata_service import (
    compute_resume_hash,
    get_or_create_metadata,
    needs_github_refetch,
    needs_ott_recompute,
    needs_skill_reextraction,
    save_extracted_skills,
    save_github_skills,
    save_ott_results,
    save_profile_fields,
)

# Isolated in-memory DB — does NOT touch the real dev career_growth.db.
engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def main() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    print("=" * 70)
    print("SETUP: fake user")
    print("=" * 70)
    user = User(email="standalone-test@example.com", hashed_password="not-a-real-hash")
    db.add(user)
    db.commit()
    db.refresh(user)
    user_id = user.id
    print(f"Created fake user_id={user_id}\n")

    print("=" * 70)
    print("1. Profile fields: save + read-back")
    print("=" * 70)
    profile_input = {
        "name": "Ada Lovelace",
        "education": "BSc Computer Science",
        "experience_years": 3.5,
        "career_goal": "Become a backend engineer",
        "preferred_roles": "backend, devops",
        "preferred_location": "Remote",
    }
    saved = save_profile_fields(db, user_id, **profile_input)
    print(f"Saved profile fields: {profile_input}")

    reread = get_or_create_metadata(db, user_id)
    fields_match = all(getattr(reread, key) == value for key, value in profile_input.items())
    print(f"Read-back matches saved values: {fields_match}")
    for key in profile_input:
        print(f"  {key}: saved={profile_input[key]!r}  read_back={getattr(reread, key)!r}")
    assert fields_match, "Profile field read-back did not match what was saved"
    print("  -> PASSED\n")

    print("=" * 70)
    print("2. Resume hash caching: needs_skill_reextraction()")
    print("=" * 70)
    resume_bytes_v1 = b"%PDF-1.4 fake resume content version 1"
    hash_v1 = compute_resume_hash(resume_bytes_v1)
    print(f"resume_bytes_v1 sha256: {hash_v1}")

    first_check = needs_skill_reextraction(db, user_id, hash_v1)
    print(f"needs_skill_reextraction() on first call (no cache yet): {first_check}")
    assert first_check is True, "Expected True on first call with no cached resume_hash"
    print("  -> PASSED (True, as expected)\n")

    extracted_skills_v1 = [
        {"skill": "python", "tier": 1, "method": "exact_priority", "score": 100.0},
        {"skill": "docker", "tier": 1, "method": "exact_priority", "score": 100.0},
    ]
    save_extracted_skills(db, user_id, hash_v1, extracted_skills_v1)
    print(f"Saved extracted_skills for hash_v1: {extracted_skills_v1}")

    second_check = needs_skill_reextraction(db, user_id, hash_v1)
    print(f"needs_skill_reextraction() on second call (SAME bytes/hash): {second_check}")
    assert second_check is False, "Expected False when resume_hash is unchanged"
    print("  -> PASSED (False, cache hit as expected)\n")

    resume_bytes_v2 = b"%PDF-1.4 fake resume content version 2 -- DIFFERENT"
    hash_v2 = compute_resume_hash(resume_bytes_v2)
    print(f"resume_bytes_v2 sha256: {hash_v2}")
    third_check = needs_skill_reextraction(db, user_id, hash_v2)
    print(f"needs_skill_reextraction() with DIFFERENT bytes/hash: {third_check}")
    assert third_check is True, "Expected True when resume_hash differs from cached value"
    print("  -> PASSED (True, cache correctly invalidated by new hash)\n")

    print("=" * 70)
    print("3. OTT result caching: needs_ott_recompute()")
    print("=" * 70)
    reg, tau, num_iters = 0.02, 1.0, 1000

    first_ott_check = needs_ott_recompute(db, user_id, reg, tau, num_iters)
    print(f"needs_ott_recompute() before any OTT results are cached: {first_ott_check}")
    assert first_ott_check is True, "Expected True with no cached ott_results"
    print("  -> PASSED (True, as expected)\n")

    fake_ott_results = [
        {"role": "Software Developers", "readiness_score": 0.9194, "skill_gaps": [], "transport_diagnostics": {"converged": True, "iterations_run": 448}},
    ]
    save_ott_results(db, user_id, fake_ott_results, reg, tau, num_iters)
    print(f"Saved ott_results with reg={reg}, tau={tau}, num_iters={num_iters}")

    second_ott_check = needs_ott_recompute(db, user_id, reg, tau, num_iters)
    print(f"needs_ott_recompute() with SAME reg/tau/num_iters: {second_ott_check}")
    assert second_ott_check is False, "Expected False when params are unchanged and skills haven't changed since"
    print("  -> PASSED (False, cache hit as expected)\n")

    different_reg = 0.05
    third_ott_check = needs_ott_recompute(db, user_id, different_reg, tau, num_iters)
    print(f"needs_ott_recompute() with DIFFERENT reg ({different_reg} instead of {reg}): {third_ott_check}")
    assert third_ott_check is True, "Expected True when reg differs from what produced the cached results"
    print("  -> PASSED (True, cache correctly invalidated by changed params)\n")

    print("=" * 70)
    print("4. GitHub skills caching: needs_github_refetch()")
    print("=" * 70)

    first_gh_check = needs_github_refetch(db, user_id, "octocat")
    print(f"needs_github_refetch() before anything is cached: {first_gh_check}")
    assert first_gh_check is True, "Expected True with no cached GitHub data"
    print("  -> PASSED (True, as expected)\n")

    fake_github_skills = [
        {"skill": "html", "tier": 4, "method": "skillner", "score": 100.0, "in_vocabulary": False, "source": "github"},
    ]
    save_github_skills(db, user_id, "octocat", fake_github_skills)
    print(f"Saved extracted_github_skills for username='octocat': {fake_github_skills}")

    second_gh_check = needs_github_refetch(db, user_id, "octocat")
    print(f"needs_github_refetch() with SAME username, fresh cache: {second_gh_check}")
    assert second_gh_check is False, "Expected False when username is unchanged and TTL hasn't elapsed"
    print("  -> PASSED (False, cache hit as expected)\n")

    third_gh_check = needs_github_refetch(db, user_id, "a-different-user")
    print(f"needs_github_refetch() with a DIFFERENT username: {third_gh_check}")
    assert third_gh_check is True, "Expected True when the username changed"
    print("  -> PASSED (True, cache correctly invalidated by username change)\n")

    fourth_gh_check = needs_github_refetch(db, user_id, "octocat", force=True)
    print(f"needs_github_refetch() with force=True (explicit refresh): {fourth_gh_check}")
    assert fourth_gh_check is True, "Expected True when force=True regardless of cache state"
    print("  -> PASSED (True, explicit refresh bypasses the cache as expected)\n")

    # Step 12: a FAILED fetch also persists extracted_github_skills=[] with a
    # fresh timestamp -- it must NOT be served as a valid 24h cache entry.
    save_github_skills(db, user_id, "octocat", [], fetch_status="failed")
    print("Saved a FAILED fetch for username='octocat' (skills=[], status='failed')")
    failed_gh_check = needs_github_refetch(db, user_id, "octocat")
    print(f"needs_github_refetch() after a failed fetch, within TTL: {failed_gh_check}")
    assert failed_gh_check is True, (
        "Expected True -- a failed fetch must always allow a retry, never be "
        "treated as a fresh cache hit (this is the silent-failure bug fix)"
    )
    print("  -> PASSED (True, failed fetch is retried, not cached)\n")

    save_github_skills(db, user_id, "octocat", fake_github_skills, fetch_status="success")
    print("Re-saved a SUCCESSFUL fetch for username='octocat'")
    recovered_gh_check = needs_github_refetch(db, user_id, "octocat")
    print(f"needs_github_refetch() after recovery, within TTL: {recovered_gh_check}")
    assert recovered_gh_check is False, (
        "Expected False -- a successful fetch after a failure should restore the "
        "normal 24h cache hit without needing to wait out any TTL"
    )
    print("  -> PASSED (False, cache hit restored after a successful retry)\n")

    print("=" * 70)
    print("SUMMARY: all checks passed")
    print("=" * 70)

    db.close()


if __name__ == "__main__":
    main()

"""API-level coverage for auth and the profile surface.

These are the first tests in the project that go through HTTP, and they exist
mainly as a safety net for the profile/metadata cleanup: UserProfile and
UserMetadata currently hold the same seven fields, and collapsing them is a
change to exactly the behaviour pinned here.

Note the difference between the two kinds of test below. Most assert
behaviour that should stay true forever. The ones marked CHARACTERIZATION
record what the code does *today* without claiming it is right -- they exist
so that the duplicate-state refactor has to change them deliberately rather
than silently.
"""

from app.models.models import UserMetadata, UserProfile, UserProject, UserSkill


VALID_PROFILE = {
    "name": "Advait",
    "education": "B.E. Computer Science",
    "experience_years": 1.5,
    "career_goal": "Backend and applied ML",
    "preferred_roles": ["Software Developers", "Data Scientists"],
    "preferred_location": "Bangalore",
    "github_username": "octocat",
}


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


def test_register_then_login_returns_a_usable_token(client):
    response = client.post("/auth/register", json={"email": "new@example.com", "password": "hunter2hunter2"})
    assert response.status_code == 201
    assert response.json()["email"] == "new@example.com"
    assert "id" in response.json()
    assert "password" not in response.text and "hashed" not in response.text

    response = client.post(
        "/auth/login", data={"username": "new@example.com", "password": "hunter2hunter2"}
    )
    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert response.json()["access_token"]


def test_duplicate_registration_is_rejected(client):
    payload = {"email": "dupe@example.com", "password": "hunter2hunter2"}
    assert client.post("/auth/register", json=payload).status_code == 201

    response = client.post("/auth/register", json=payload)
    assert response.status_code == 400
    assert "already registered" in response.json()["detail"].lower()


def test_login_with_a_wrong_password_is_rejected(client):
    client.post("/auth/register", json={"email": "real@example.com", "password": "hunter2hunter2"})

    response = client.post("/auth/login", data={"username": "real@example.com", "password": "wrong"})
    assert response.status_code == 401

    # The error must not reveal whether the account exists.
    unknown = client.post("/auth/login", data={"username": "ghost@example.com", "password": "wrong"})
    assert unknown.status_code == 401
    assert unknown.json()["detail"] == response.json()["detail"]


def test_registration_requires_an_email_and_an_8_character_password(client):
    # Registration is open on the public deployment.
    short = client.post("/auth/register", json={"email": "a@example.com", "password": "short"})
    assert short.status_code == 422

    empty = client.post("/auth/register", json={"email": "a@example.com", "password": ""})
    assert empty.status_code == 422

    not_email = client.post("/auth/register", json={"email": "not-an-email", "password": "long-enough-pw"})
    assert not_email.status_code == 422

    ok = client.post("/auth/register", json={"email": "a@example.com", "password": "long-enough-pw"})
    assert ok.status_code == 201


def test_accounts_created_before_the_password_rule_can_still_log_in(client, db_session):
    """The rule applies to new registrations only. Login must not re-validate,
    or existing demo accounts with short passwords would be locked out."""
    from app.core.security import get_password_hash
    from app.models.models import User

    db_session.add(User(email="legacy", hashed_password=get_password_hash("abc")))
    db_session.commit()

    response = client.post("/auth/login", data={"username": "legacy", "password": "abc"})
    assert response.status_code == 200


def test_email_is_case_insensitive_for_register_and_login(client, db_session):
    from app.models.models import User

    created = client.post("/auth/register", json={"email": " Mixed@Example.com ", "password": "long-enough-pw"})
    assert created.status_code == 201
    assert created.json()["email"] == "mixed@example.com"
    assert db_session.query(User).one().email == "mixed@example.com"

    for typed in ("mixed@example.com", "MIXED@example.com", "Mixed@Example.com "):
        login = client.post("/auth/login", data={"username": typed, "password": "long-enough-pw"})
        assert login.status_code == 200, f"login failed for {typed!r}"

    duplicate = client.post("/auth/register", json={"email": "mixed@EXAMPLE.com", "password": "long-enough-pw"})
    assert duplicate.status_code == 400


def test_accounts_stored_with_capitals_before_the_change_still_log_in(client, db_session):
    from app.core.security import get_password_hash
    from app.models.models import User

    db_session.add(User(email="Legacy@Example.com", hashed_password=get_password_hash("long-enough-pw")))
    db_session.commit()

    for typed in ("Legacy@Example.com", "legacy@example.com"):
        login = client.post("/auth/login", data={"username": typed, "password": "long-enough-pw"})
        assert login.status_code == 200, f"login failed for {typed!r}"


def test_cors_origins_are_read_from_a_comma_separated_setting():
    from app.core.config import Settings

    configured = Settings(SECRET_KEY="x", CORS_ORIGINS=" https://cgc.vercel.app/ , http://localhost:3000,")
    assert configured.cors_origin_list == ["https://cgc.vercel.app", "http://localhost:3000"]


def test_protected_routes_reject_missing_and_malformed_tokens(client):
    assert client.get("/profile/me").status_code == 401
    assert client.get("/profile/me", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401
    assert client.get("/profile/me", headers={"Authorization": "Basic abc"}).status_code == 401


def test_one_user_cannot_read_another_users_profile(client, register_user):
    alice = register_user("alice@example.com")
    bob = register_user("bob@example.com")

    client.post("/profile", json={**VALID_PROFILE, "name": "Alice"}, headers=alice)

    assert client.get("/profile/me", headers=alice).json()["name"] == "Alice"
    assert client.get("/profile/me", headers=bob).status_code == 404


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


def test_profile_is_created_then_updated_in_place(client, auth_headers, db_session):
    created = client.post("/profile", json=VALID_PROFILE, headers=auth_headers)
    assert created.status_code == 200
    assert created.json()["name"] == "Advait"
    assert created.json()["preferred_roles"] == VALID_PROFILE["preferred_roles"]

    updated = client.post(
        "/profile", json={**VALID_PROFILE, "name": "Advait H", "preferred_location": "Remote"},
        headers=auth_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["id"] == created.json()["id"], "a second POST must update, not insert"
    assert updated.json()["name"] == "Advait H"
    assert updated.json()["preferred_location"] == "Remote"

    assert db_session.query(UserProfile).count() == 1

    fetched = client.get("/profile/me", headers=auth_headers)
    assert fetched.status_code == 200
    assert fetched.json()["name"] == "Advait H"


def test_profile_me_is_404_before_a_profile_exists(client, auth_headers):
    response = client.get("/profile/me", headers=auth_headers)
    assert response.status_code == 404


def test_github_username_is_normalised_from_a_pasted_url(client, auth_headers):
    for supplied in ["https://github.com/octocat", "@octocat", "github.com/octocat/some-repo"]:
        response = client.post(
            "/profile", json={**VALID_PROFILE, "github_username": supplied}, headers=auth_headers
        )
        assert response.status_code == 200
        assert response.json()["github_username"] == "octocat", f"failed to normalise {supplied!r}"


def test_user_entered_fields_live_only_on_user_profiles(client, auth_headers, db_session):
    """UserProfile is the single owner of everything a user types.

    This replaces a characterization test that recorded the opposite: the same
    six fields were mirrored onto UserMetadata by a second, separate commit,
    with preferred_roles stored as a JSON list on one table and a comma-joined
    string on the other. Migration 0002 removed those columns.
    """
    client.post("/profile", json=VALID_PROFILE, headers=auth_headers)

    profile = db_session.query(UserProfile).one()
    assert profile.name == "Advait"
    assert profile.career_goal == "Backend and applied ML"
    assert profile.preferred_roles == ["Software Developers", "Data Scientists"]
    assert profile.github_username == "octocat"

    # UserMetadata holds only derived data now. If any of these ever come back,
    # the duplicate-state problem has come back with them.
    for field in ("name", "education", "experience_years", "career_goal",
                  "preferred_roles", "preferred_location", "github_username"):
        assert not hasattr(UserMetadata, field), (
            f"UserMetadata.{field} is a user-entered field; it belongs on UserProfile"
        )

    # And saving a profile no longer creates a UserMetadata row at all. It
    # used to, as a side effect of mirroring the form fields. A cache row now
    # appears when something is actually cached -- a resume parsed, a GitHub
    # fetch, an OTT run -- which is what makes it a cache.
    assert db_session.query(UserMetadata).count() == 0


def test_profile_write_is_a_single_transaction(client, auth_headers, db_session):
    """Two commits per request meant a failure between them left two copies of
    the same fields disagreeing. One row, one commit, nothing to reconcile."""
    client.post("/profile", json=VALID_PROFILE, headers=auth_headers)
    client.post("/profile", json={**VALID_PROFILE, "name": "Advait H"}, headers=auth_headers)

    assert db_session.query(UserProfile).count() == 1
    assert db_session.query(UserProfile).one().name == "Advait H"


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------


def test_skills_are_added_once_regardless_of_casing(client, auth_headers):
    added = client.post(
        "/profile/skills",
        json=[{"skill_name": "Python", "source": "manual_input", "confidence": 1.0}],
        headers=auth_headers,
    )
    assert added.status_code == 200
    assert len(added.json()) == 1

    again = client.post(
        "/profile/skills",
        json=[
            {"skill_name": "python", "source": "manual_input", "confidence": 1.0},
            {"skill_name": "Docker", "source": "manual_input", "confidence": 1.0},
        ],
        headers=auth_headers,
    )
    assert [s["skill_name"] for s in again.json()] == ["Docker"], "'python' should be skipped as a duplicate"

    listed = client.get("/profile/skills", headers=auth_headers).json()
    assert sorted(s["skill_name"].lower() for s in listed) == ["docker", "python"]


def test_extracted_certifications_and_education_default_to_empty(client, auth_headers):
    assert client.get("/profile/certifications", headers=auth_headers).json() == {"certifications": []}
    assert client.get("/profile/education", headers=auth_headers).json() == {"education": []}


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


def test_reset_clears_every_user_owned_row_and_cache_field(client, auth_headers, db_session):
    """Covers the gap where reset left projects and the whole GitHub cache
    behind -- GitHub-derived skills are merged into the profile OTT scores
    against, so a "reset" that kept them still scored the user on data they
    could no longer see."""
    client.post("/profile", json=VALID_PROFILE, headers=auth_headers)
    client.post(
        "/profile/skills",
        json=[{"skill_name": "Python", "source": "manual_input", "confidence": 1.0}],
        headers=auth_headers,
    )
    client.post(
        "/profile/projects",
        json={"project_title": "NewsLens", "description": "sentiment API", "skills_used": ["FastAPI"]},
        headers=auth_headers,
    )

    # Seeded directly: nothing in the calls above creates a cache row, since
    # UserMetadata only holds derived data now.
    metadata = UserMetadata(user_id=db_session.query(UserProfile).one().user_id)
    db_session.add(metadata)
    metadata.resume_hash = "deadbeef"
    metadata.extracted_skills = [{"skill": "python", "tier": 0, "method": "alias", "score": 100.0}]
    metadata.extracted_certifications = ["AWS Certified Developer"]
    metadata.extracted_education = [{"date_start": "2023", "date_end": "2027", "raw_text": "B.E. CSE"}]
    metadata.extracted_github_skills = [{"skill": "docker", "tier": 4, "method": "skillner", "score": 90.0}]
    metadata.github_fetched_username = "octocat"
    metadata.github_fetch_status = "success"
    metadata.ott_results = [{"role": "Software Developers", "readiness_score": 0.91}]
    db_session.commit()

    response = client.delete("/profile/reset", headers=auth_headers)
    assert response.status_code == 200

    assert db_session.query(UserProfile).count() == 0
    assert db_session.query(UserSkill).count() == 0
    assert db_session.query(UserProject).count() == 0, "projects survived the reset"

    db_session.refresh(metadata)
    cleared = [
        "resume_hash",
        "extracted_skills",
        "extracted_certifications",
        "extracted_education",
        "extracted_github_skills",
        "github_fetched_username",
        "github_fetch_status",
        "github_data_fetched_at",
        "ott_results",
        "ott_computed_at",
    ]
    still_set = [field for field in cleared if getattr(metadata, field) is not None]
    assert not still_set, f"reset left these UserMetadata fields populated: {still_set}"


def test_reset_does_not_touch_another_user(client, register_user, db_session):
    alice = register_user("alice@example.com")
    bob = register_user("bob@example.com")

    client.post("/profile", json={**VALID_PROFILE, "name": "Alice"}, headers=alice)
    client.post("/profile", json={**VALID_PROFILE, "name": "Bob"}, headers=bob)

    assert client.delete("/profile/reset", headers=alice).status_code == 200

    assert db_session.query(UserProfile).count() == 1
    assert client.get("/profile/me", headers=bob).json()["name"] == "Bob"

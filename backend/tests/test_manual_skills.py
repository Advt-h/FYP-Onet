"""Manually added skills merge with resume skills instead of duplicating them.

A skill typed as "Python" on Onboarding used to be scored next to the
resume's "python" as a second, separate skill. Each user skill gets an equal
share of transport mass, so the required skill "python" could have its
supply split ~50/50 between the two -- and then neither passes the >0.50
dominant-share genuine-match test.
"""

from app.models.models import User, UserSkill
from app.pipeline.pipeline import enrich_with_manual_skills_tool
from app.pipeline.state import create_initial_state

RESUME_SKILLS = [
    {"skill": "python", "tier": 1, "method": "exact_priority", "score": 100.0, "source": "resume"},
]


def _state_with_resume_skills():
    state = create_initial_state(b"")
    state["extracted_skills"] = [dict(s) for s in RESUME_SKILLS]
    state["user_profile"] = {"skill_names": ["python"]}
    return state


def _user_with_manual_skills(db_session, *names):
    user = User(email="manual@example.com", hashed_password="not-used")
    db_session.add(user)
    db_session.commit()
    for name in names:
        db_session.add(UserSkill(user_id=user.id, skill_name=name, source="manual_input", confidence=1.0))
    db_session.commit()
    return user


def test_a_typed_skill_in_different_case_merges_with_the_resume_skill(db_session):
    user = _user_with_manual_skills(db_session, "  Python ", "Docker")

    state = enrich_with_manual_skills_tool(_state_with_resume_skills(), db_session, user)

    assert state["user_profile"]["skill_names"] == ["docker", "python"]
    python_entries = [m for m in state["extracted_skills"] if m["skill"] == "python"]
    assert len(python_entries) == 1


def test_blank_manual_skills_are_ignored(db_session):
    user = _user_with_manual_skills(db_session, "   ")

    state = enrich_with_manual_skills_tool(_state_with_resume_skills(), db_session, user)

    assert state["user_profile"]["skill_names"] == ["python"]

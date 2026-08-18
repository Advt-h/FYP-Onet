from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    profile = relationship(
        "UserProfile",
        back_populates="user",
        cascade="all, delete-orphan",
        uselist=False,
    )
    skills = relationship("UserSkill", back_populates="user", cascade="all, delete-orphan")
    projects = relationship("UserProject", back_populates="user", cascade="all, delete-orphan")
    recommendation_history = relationship(
        "RecommendationHistory",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    profile_memories = relationship(
        "UserProfileMemory",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    user_metadata = relationship(
        "UserMetadata",
        back_populates="user",
        cascade="all, delete-orphan",
        uselist=False,
    )


class UserProfile(Base):
    __tablename__ = "user_profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, unique=True, index=True)
    name = Column(String, nullable=False)
    education = Column(String, nullable=True)
    experience_years = Column(Float, nullable=True)
    career_goal = Column(Text, nullable=True)
    preferred_roles = Column(JSON, nullable=True)
    preferred_location = Column(String, nullable=True)
    github_username = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user = relationship("User", back_populates="profile")


class UserSkill(Base):
    __tablename__ = "user_skills"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    skill_name = Column(String, nullable=False, index=True)
    source = Column(String, nullable=True)
    confidence = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    user = relationship("User", back_populates="skills")


class UserProject(Base):
    __tablename__ = "user_projects"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    project_title = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    skills_used = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    user = relationship("User", back_populates="projects")


class RecommendationHistory(Base):
    __tablename__ = "recommendation_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    recommended_role = Column(String, nullable=False)
    match_score = Column(Float, nullable=True)
    missing_skills = Column(JSON, nullable=True)
    recommended_courses = Column(JSON, nullable=True)
    recommended_projects = Column(JSON, nullable=True)
    recommended_certifications = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    user = relationship("User", back_populates="recommendation_history")


class UserProfileMemory(Base):
    __tablename__ = "user_profile_memories"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    memory_type = Column(String, nullable=False, index=True)
    content = Column(Text, nullable=False)
    source = Column(String, nullable=True)
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    user = relationship("User", back_populates="profile_memories")


class UserMetadata(Base):
    __tablename__ = "user_metadata"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, unique=True, index=True)

    # Profile & Resume Setup form fields
    name = Column(String, nullable=True)
    education = Column(String, nullable=True)
    experience_years = Column(Float, nullable=True)
    career_goal = Column(Text, nullable=True)
    preferred_roles = Column(String, nullable=True)
    preferred_location = Column(String, nullable=True)
    # Manually-typed, same category as education/career_goal above -- just
    # the username, not resume/GitHub-derived data itself (that's
    # extracted_github_skills below). See save_profile_fields().
    github_username = Column(String, nullable=True)

    # Resume/skills cache
    resume_hash = Column(String, nullable=True)
    extracted_skills = Column(JSON, nullable=True)
    skills_extracted_at = Column(DateTime(timezone=True), nullable=True)
    extractor_version = Column(Integer, nullable=True)
    # NULL = never extracted, [] = extracted and none found -- same
    # nullable-JSON convention as extracted_skills above. Wired via
    # save_extracted_certifications() (user_metadata_service.py) after a
    # real-fixture spot-check; see NOTES.md's certification-extraction
    # known-issues section for the findings that justified it.
    extracted_certifications = Column(JSON, nullable=True)
    # Same nullable-JSON convention. Deliberately a list of {date_start,
    # date_end, raw_text} dicts, not a richer structured shape -- see
    # EducationEntry's own comment (resume_profile.py) and NOTES.md's Step 3
    # section for why institution/degree aren't separately parsed fields.
    # Unlike education above (a manually-typed profile-form field, unrelated
    # to resume parsing), this is resume-derived -- see save_profile_fields()
    # vs. save_extracted_education() in user_metadata_service.py.
    extracted_education = Column(JSON, nullable=True)

    # GitHub-derived skills cache. Deliberately its OWN raw cache, separate
    # from extracted_skills above -- extracted_skills stays resume-only
    # (Step 2/3's existing resume-hash-based invalidation is untouched), and
    # GitHub's own results get merged into the pipeline's single unified
    # skill profile at read time (see _merge_skill_sources() in pipeline.py).
    # This keeps the two sources' independent invalidation triggers (resume
    # re-upload vs. GitHub TTL/re-fetch) from being entangled into one
    # column that would need recomputing whenever either one changes.
    # NULL = never fetched, [] = fetched and nothing extracted -- same
    # nullable-JSON convention as extracted_skills.
    extracted_github_skills = Column(JSON, nullable=True)
    github_data_fetched_at = Column(DateTime(timezone=True), nullable=True)

    # OTT cache
    ott_results = Column(JSON, nullable=True)
    ott_computed_at = Column(DateTime(timezone=True), nullable=True)
    ott_reg = Column(Float, nullable=True)
    ott_tau = Column(Float, nullable=True)
    ott_num_iters = Column(Integer, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user = relationship("User", back_populates="user_metadata")

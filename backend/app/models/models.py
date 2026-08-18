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

    # Resume/skills cache
    resume_hash = Column(String, nullable=True)
    extracted_skills = Column(JSON, nullable=True)
    skills_extracted_at = Column(DateTime(timezone=True), nullable=True)
    extractor_version = Column(Integer, nullable=True)
    # NULL = never extracted, [] = extracted and none found -- same
    # nullable-JSON convention as extracted_skills above. Not yet written by
    # anything live (see save_extracted_certifications() in
    # user_metadata_service.py for why); the column exists so extraction and
    # persistence ship together once the write path is unblocked.
    extracted_certifications = Column(JSON, nullable=True)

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

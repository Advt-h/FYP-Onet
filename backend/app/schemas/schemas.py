from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.github_client import normalize_github_username


class UserCreate(BaseModel):
    # A deliberately loose shape check (something@something.tld) rather than
    # EmailStr, which would add the email-validator dependency. Registration
    # is open on the public deployment, so an empty password or a non-email
    # username is no longer accepted. Login is unaffected: existing accounts
    # keep working whatever they were registered with.
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value):
        # Before the pattern check, so " Name@Example.com " (a pasted address,
        # a phone keyboard's capital) registers as name@example.com rather
        # than failing validation. Login lowers too -- see app/api/auth.py.
        return value.strip().lower() if isinstance(value, str) else value


class UserLogin(BaseModel):
    email: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ProfileCreate(BaseModel):
    name: str
    education: str | None = None
    experience_years: float | None = None
    career_goal: str | None = None
    preferred_roles: list[str] = []
    preferred_location: str | None = None
    github_username: str | None = None

    @field_validator("github_username", mode="before")
    @classmethod
    def _clean_github_username(cls, value):
        # Users routinely paste a full profile URL
        # (https://github.com/octocat) or "@octocat" instead of a bare login;
        # storing that verbatim makes github_client's /users/{username}/repos
        # call 404 and -- pre-Step-12 -- fail silently. Normalize here so the
        # stored value is always something the GitHub API can resolve.
        if not isinstance(value, str):
            return value
        return normalize_github_username(value)


class ProfileResponse(ProfileCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    created_at: datetime
    updated_at: datetime


class SkillCreate(BaseModel):
    skill_name: str
    source: str | None = None
    confidence: float | None = None


class SkillResponse(SkillCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    created_at: datetime


class ProjectCreate(BaseModel):
    project_title: str
    description: str | None = None
    skills_used: list[str] = []


class ProjectResponse(ProjectCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    created_at: datetime


class OttReportRequest(BaseModel):
    role: str
    readiness_score: float
    missing_skills: list[str] = []


class CacheStateResponse(BaseModel):
    resume_hash: str | None = None
    extractor_version: int | None = None
    skills_extracted_at: datetime | None = None
    extracted_skills_populated: bool
    extracted_skills_count: int | None = None
    ott_results_populated: bool
    ott_results_size_bytes: int | None = None
    ott_computed_at: datetime | None = None
    ott_reg: float | None = None
    ott_tau: float | None = None
    ott_num_iters: int | None = None
    would_reextract_skills: bool
    would_recompute_ott: bool
    # The username the cached GitHub data was fetched under, not the one
    # currently set on the profile. See UserMetadata.github_fetched_username.
    github_fetched_username: str | None = None
    github_fetch_status: str | None = None
    github_data_fetched_at: datetime | None = None
    github_skills_count: int | None = None


class UserProfileMemorySchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    user_id: int
    memory_type: str
    content: str
    source: str | None = None
    metadata_json: dict[str, Any] | None = None
    created_at: datetime | None = None

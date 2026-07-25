from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class UserCreate(BaseModel):
    email: str
    password: str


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


class RecommendationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    recommended_role: str
    specific_roles: list[str] = []
    match_score: float | None = None
    missing_skills: list[str] = []
    recommended_courses: list[str] = []
    recommended_projects: list[str] = []
    recommended_certifications: list[str] = []
    created_at: datetime


class CustomRoleRequest(BaseModel):
    role_category: str


class UserProfileMemorySchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    user_id: int
    memory_type: str
    content: str
    source: str | None = None
    metadata_json: dict[str, Any] | None = None
    created_at: datetime | None = None

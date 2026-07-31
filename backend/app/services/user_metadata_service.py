import hashlib
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models.models import UserMetadata
from app.services.skill_extractor import EXTRACTOR_VERSION


def get_or_create_metadata(db: Session, user_id: int) -> UserMetadata:
    metadata = db.query(UserMetadata).filter(UserMetadata.user_id == user_id).first()
    if metadata is None:
        metadata = UserMetadata(user_id=user_id)
        db.add(metadata)
        db.commit()
        db.refresh(metadata)

    return metadata


def save_profile_fields(
    db: Session,
    user_id: int,
    name: str | None,
    education: str | None,
    experience_years: float | None,
    career_goal: str | None,
    preferred_roles: str | None,
    preferred_location: str | None,
) -> UserMetadata:
    metadata = get_or_create_metadata(db, user_id)
    metadata.name = name
    metadata.education = education
    metadata.experience_years = experience_years
    metadata.career_goal = career_goal
    metadata.preferred_roles = preferred_roles
    metadata.preferred_location = preferred_location

    db.commit()
    db.refresh(metadata)
    return metadata


def compute_resume_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def needs_skill_reextraction(db: Session, user_id: int, new_resume_hash: str) -> bool:
    metadata = get_or_create_metadata(db, user_id)
    return (
        metadata.resume_hash is None
        or metadata.resume_hash != new_resume_hash
        or metadata.extractor_version != EXTRACTOR_VERSION
    )


def save_extracted_skills(
    db: Session,
    user_id: int,
    resume_hash: str,
    extracted_skills: list,
) -> UserMetadata:
    metadata = get_or_create_metadata(db, user_id)
    metadata.resume_hash = resume_hash
    metadata.extracted_skills = extracted_skills
    metadata.skills_extracted_at = datetime.now(timezone.utc)
    metadata.extractor_version = EXTRACTOR_VERSION

    db.commit()
    db.refresh(metadata)
    return metadata


def needs_ott_recompute(
    db: Session,
    user_id: int,
    current_reg: float,
    current_tau: float,
    current_num_iters: int,
) -> bool:
    metadata = get_or_create_metadata(db, user_id)

    if metadata.ott_results is None:
        return True

    if (
        metadata.skills_extracted_at is not None
        and metadata.ott_computed_at is not None
        and metadata.skills_extracted_at > metadata.ott_computed_at
    ):
        return True

    if (
        metadata.ott_reg != current_reg
        or metadata.ott_tau != current_tau
        or metadata.ott_num_iters != current_num_iters
    ):
        return True

    return False


def save_ott_results(
    db: Session,
    user_id: int,
    ott_results: list,
    reg: float,
    tau: float,
    num_iters: int,
) -> UserMetadata:
    metadata = get_or_create_metadata(db, user_id)
    metadata.ott_results = ott_results
    metadata.ott_computed_at = datetime.now(timezone.utc)
    metadata.ott_reg = reg
    metadata.ott_tau = tau
    metadata.ott_num_iters = num_iters

    db.commit()
    db.refresh(metadata)
    return metadata

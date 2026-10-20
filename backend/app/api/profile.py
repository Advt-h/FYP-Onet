from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import (
    RecommendationHistory,
    User,
    UserMetadata,
    UserProfile,
    UserProfileMemory,
    UserProject,
    UserSkill,
)
from app.schemas.schemas import (
    ProfileCreate,
    ProfileResponse,
    ProjectCreate,
    ProjectResponse,
    SkillCreate,
    SkillResponse,
)
from app.services.user_metadata_service import get_or_create_metadata


router = APIRouter(prefix="/profile", tags=["profile"])


def add_memory(
    db: Session,
    user_id: int,
    memory_type: str,
    content: str,
    source: str = "user",
    metadata_json: dict | None = None,
) -> UserProfileMemory:
    memory = UserProfileMemory(
        user_id=user_id,
        memory_type=memory_type,
        content=content,
        source=source,
        metadata_json=metadata_json,
    )
    db.add(memory)
    return memory


@router.post("", response_model=ProfileResponse)
def create_or_update_profile(
    profile_in: ProfileCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    profile = (
        db.query(UserProfile)
        .filter(UserProfile.user_id == current_user.id)
        .first()
    )

    if profile:
        for field, value in profile_in.model_dump().items():
            setattr(profile, field, value)
    else:
        profile = UserProfile(user_id=current_user.id, **profile_in.model_dump())
        db.add(profile)

    add_memory(
        db=db,
        user_id=current_user.id,
        memory_type="profile_update",
        content=f"Profile updated for {profile_in.name}",
        metadata_json=profile_in.model_dump(),
    )
    # One write, one commit. This used to also call save_profile_fields()
    # to mirror the same six fields onto UserMetadata, after committing here
    # -- so a failure in between left the two copies disagreeing, with nothing
    # to say which was right. UserProfile is now the only home for them.
    db.commit()
    db.refresh(profile)

    return profile


@router.get("/me", response_model=ProfileResponse)
def get_my_profile(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    profile = (
        db.query(UserProfile)
        .filter(UserProfile.user_id == current_user.id)
        .first()
    )
    if not profile:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Profile not found",
        )

    return profile


@router.post("/skills", response_model=list[SkillResponse])
def add_skills(
    skills_in: SkillCreate | list[SkillCreate],
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    skill_items = skills_in if isinstance(skills_in, list) else [skills_in]
    skills = []
    
    # Get existing skills (case-insensitive)
    existing_skills = {
        skill.skill_name.lower()
        for skill in db.query(UserSkill).filter(UserSkill.user_id == current_user.id).all()
    }

    for skill_in in skill_items:
        skill_name_lower = skill_in.skill_name.lower()
        
        # Skip if skill already exists
        if skill_name_lower in existing_skills:
            continue
            
        skill = UserSkill(user_id=current_user.id, **skill_in.model_dump())
        db.add(skill)
        skills.append(skill)
        existing_skills.add(skill_name_lower)

        add_memory(
            db=db,
            user_id=current_user.id,
            memory_type="skill",
            content=f"Skill added: {skill_in.skill_name}",
            metadata_json=skill_in.model_dump(),
        )

    db.commit()
    for skill in skills:
        db.refresh(skill)

    return skills


@router.get("/skills", response_model=list[SkillResponse])
def get_skills(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    all_skills = (
        db.query(UserSkill)
        .filter(UserSkill.user_id == current_user.id)
        .order_by(UserSkill.created_at.desc())
        .all()
    )
    
    # Deduplicate by skill_name (case-insensitive), keeping the most recent
    seen = {}
    for skill in all_skills:
        skill_key = skill.skill_name.lower()
        if skill_key not in seen:
            seen[skill_key] = skill
    
    return list(seen.values())


@router.get("/certifications")
def get_extracted_certifications(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Resume-extracted certifications (certification_extractor.py, ~60%
    real-world recall -- see NOTES.md's Step 2 entry). Best-effort, not
    guaranteed complete; the frontend must frame this as "certifications we
    found," never "your certifications," which would imply completeness the
    extractor can't back up."""
    metadata = get_or_create_metadata(db, current_user.id)
    return {"certifications": metadata.extracted_certifications or []}


@router.get("/education")
def get_extracted_education(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Resume-extracted education entries (deterministic date-anchor
    segmentation, section_extractor.py) -- distinct from the manually-typed
    single-string UserProfile.education field. Same "we found," not "your,"
    framing applies here too, since this is a best-effort resume parse, not
    a user-confirmed record."""
    metadata = get_or_create_metadata(db, current_user.id)
    return {"education": metadata.extracted_education or []}


@router.post("/projects", response_model=ProjectResponse)
def add_project(
    project_in: ProjectCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = UserProject(user_id=current_user.id, **project_in.model_dump())
    db.add(project)
    add_memory(
        db=db,
        user_id=current_user.id,
        memory_type="project",
        content=f"Project added: {project_in.project_title}",
        metadata_json=project_in.model_dump(),
    )
    db.commit()
    db.refresh(project)

    return project


@router.get("/projects", response_model=list[ProjectResponse])
def get_projects(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return (
        db.query(UserProject)
        .filter(UserProject.user_id == current_user.id)
        .order_by(UserProject.created_at.desc())
        .all()
    )


@router.delete("/reset")
def reset_profile_data(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    db.query(UserProfile).filter(UserProfile.user_id == current_user.id).delete(
        synchronize_session=False
    )
    db.query(UserSkill).filter(UserSkill.user_id == current_user.id).delete(
        synchronize_session=False
    )
    db.query(RecommendationHistory).filter(
        RecommendationHistory.user_id == current_user.id
    ).delete(synchronize_session=False)
    db.query(UserProfileMemory).filter(
        UserProfileMemory.user_id == current_user.id
    ).delete(synchronize_session=False)
    # Projects were the one user-owned table this endpoint never cleared --
    # they are added through POST /profile/projects like every other row
    # above, so a "reset" that left them behind wasn't a reset.
    db.query(UserProject).filter(UserProject.user_id == current_user.id).delete(
        synchronize_session=False
    )

    metadata = db.query(UserMetadata).filter(UserMetadata.user_id == current_user.id).first()
    if metadata is not None:
        metadata.resume_hash = None
        metadata.extracted_skills = None
        metadata.skills_extracted_at = None
        metadata.extractor_version = None
        metadata.ott_results = None
        metadata.ott_computed_at = None
        metadata.ott_reg = None
        metadata.ott_tau = None
        metadata.ott_num_iters = None
        # Now user-visible via GET /profile/certifications and
        # GET /profile/education (Step 8) -- must be cleared on reset like
        # every other resume-derived field above, or a reset profile would
        # still show stale extracted data from before the reset.
        metadata.extracted_certifications = None
        metadata.extracted_education = None
        # GitHub-derived data is cache in exactly the same sense as
        # extracted_skills above: _merge_skill_sources() (pipeline.py) folds
        # extracted_github_skills into the single unified profile that OTT
        # scoring consumes, so leaving it behind meant a freshly-reset
        # profile was still scored against GitHub skills it no longer showed
        # the user anywhere. Clearing github_fetched_username alongside the
        # rest keeps needs_github_refetch()'s username-change comparison
        # honest, and the status/timestamp reset forces a clean re-fetch
        # rather than serving a pre-reset result for the remaining TTL.
        metadata.extracted_github_skills = None
        metadata.github_data_fetched_at = None
        metadata.github_fetch_status = None
        metadata.github_fetched_username = None

    db.commit()

    return {"message": "User profile data reset successfully"}

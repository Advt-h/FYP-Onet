from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import User
from app.schemas.schemas import CacheStateResponse
from app.services.user_metadata_service import get_cache_status

router = APIRouter(prefix="/debug", tags=["debug"])


@router.get("/cache-state", response_model=CacheStateResponse)
def get_cache_state(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    status = get_cache_status(db, current_user.id)

    return CacheStateResponse(
        resume_hash=status.resume_hash,
        extractor_version=status.extractor_version,
        skills_extracted_at=status.skills_extracted_at,
        extracted_skills_populated=status.extracted_skills_populated,
        extracted_skills_count=status.extracted_skills_count,
        ott_results_populated=status.ott_results_populated,
        ott_results_size_bytes=status.ott_results_size_bytes,
        ott_computed_at=status.ott_computed_at,
        ott_reg=status.ott_reg,
        ott_tau=status.ott_tau,
        ott_num_iters=status.ott_num_iters,
        would_reextract_skills=status.would_reextract_skills,
        would_recompute_ott=status.would_recompute_ott,
        github_fetched_username=status.github_fetched_username,
        github_fetch_status=status.github_fetch_status,
        github_data_fetched_at=status.github_data_fetched_at,
        github_skills_count=status.github_skills_count,
    )

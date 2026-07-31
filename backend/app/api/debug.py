import inspect
import json

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import User
from app.schemas.schemas import CacheStateResponse
from app.services.recommender import evaluate_roles_ott
from app.services.user_metadata_service import (
    get_or_create_metadata,
    needs_ott_recompute,
    needs_skill_reextraction,
)

router = APIRouter(prefix="/debug", tags=["debug"])

# Read out of evaluate_roles_ott()'s own signature rather than
# hardcoding reg/tau/num_iters here, so this dry-run check can't silently
# drift from whatever the live pipeline actually uses.
_ott_defaults = inspect.signature(evaluate_roles_ott).parameters
_DEFAULT_OTT_REG = _ott_defaults["reg"].default
_DEFAULT_OTT_TAU = _ott_defaults["tau"].default
_DEFAULT_OTT_NUM_ITERS = _ott_defaults["num_iters"].default


@router.get("/cache-state", response_model=CacheStateResponse)
def get_cache_state(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    metadata = get_or_create_metadata(db, current_user.id)

    ott_results_populated = metadata.ott_results is not None
    ott_results_size_bytes = (
        len(json.dumps(metadata.ott_results).encode("utf-8"))
        if ott_results_populated
        else None
    )

    extracted_skills_populated = metadata.extracted_skills is not None
    extracted_skills_count = (
        len(metadata.extracted_skills) if extracted_skills_populated else None
    )

    # Dry-run checks: these call the real cache-invalidation functions with
    # the metadata's own current values, so they report what would happen
    # without actually re-extracting skills or recomputing OTT.
    would_reextract_skills = needs_skill_reextraction(
        db, current_user.id, metadata.resume_hash
    )
    would_recompute_ott = needs_ott_recompute(
        db,
        current_user.id,
        current_reg=_DEFAULT_OTT_REG,
        current_tau=_DEFAULT_OTT_TAU,
        current_num_iters=_DEFAULT_OTT_NUM_ITERS,
    )

    return CacheStateResponse(
        resume_hash=metadata.resume_hash,
        extractor_version=metadata.extractor_version,
        skills_extracted_at=metadata.skills_extracted_at,
        extracted_skills_populated=extracted_skills_populated,
        extracted_skills_count=extracted_skills_count,
        ott_results_populated=ott_results_populated,
        ott_results_size_bytes=ott_results_size_bytes,
        ott_computed_at=metadata.ott_computed_at,
        ott_reg=metadata.ott_reg,
        ott_tau=metadata.ott_tau,
        ott_num_iters=metadata.ott_num_iters,
        would_reextract_skills=would_reextract_skills,
        would_recompute_ott=would_recompute_ott,
    )

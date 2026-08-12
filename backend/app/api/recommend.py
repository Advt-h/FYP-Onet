from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import User
from app.schemas.schemas import OttReportRequest
from app.services.recommender import (
    generate_career_readiness_report,
    get_user_skill_names,
    load_role_catalog,
)


router = APIRouter(prefix="/recommend", tags=["recommendations"])


@router.get("/roles")
def get_available_roles(
    current_user: User = Depends(get_current_user),
) -> list[str]:
    return sorted(load_role_catalog().keys())


@router.post("/ott-report")
def get_ott_career_readiness_report(
    request: OttReportRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Uses the caller-supplied OTT readiness score + cost-ordered missing
    # skills directly, instead of recomputing via the F1 path -- so this
    # report always agrees with whatever the OTT dashboard boxes are
    # already showing for the same role.
    user_skill_names = get_user_skill_names(db, current_user)
    report_result = generate_career_readiness_report(
        request.role,
        request.readiness_score,
        request.missing_skills,
        user_skill_names,
    )
    return {
        "career_readiness_report": report_result["report"],
        "is_ai_generated": report_result["is_ai_generated"],
    }

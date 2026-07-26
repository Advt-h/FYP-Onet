from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import User
from app.schemas.schemas import CustomRoleRequest
from app.services.recommender import (
    build_recommendation,
    generate_custom_role_recommendation,
    generate_recommendations,
    get_user_skill_names,
    load_role_catalog,
)


router = APIRouter(prefix="/recommend", tags=["recommendations"])


@router.get("/roles")
def get_available_roles(
    current_user: User = Depends(get_current_user),
) -> list[str]:
    return sorted(load_role_catalog().keys())


@router.get("/jobs")
def recommend_jobs(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    recommendations = generate_recommendations(db, current_user)
    return {"recommended_roles": recommendations}


@router.post("/custom-role")
def recommend_custom_role(
    request: CustomRoleRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return generate_custom_role_recommendation(
        db=db,
        user=current_user,
        role_category=request.role_category,
    )


@router.get("/report")
def get_career_readiness_report(
    role: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    user_skill_names = get_user_skill_names(db, current_user)
    recommendation = build_recommendation(role, user_skill_names)
    return {"career_readiness_report": recommendation["career_readiness_report"]}

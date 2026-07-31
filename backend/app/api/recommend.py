from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import User
from app.schemas.schemas import CustomRoleRequest, OttReportRequest
from app.services.recommender import (
    build_recommendation,
    count_genuine_skill_matches,
    evaluate_roles_ott,
    generate_career_readiness_report,
    generate_custom_role_recommendation,
    generate_recommendations,
    get_ott_missing_skills_for_role,
    get_required_skills_for_role,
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


@router.post("/ott-roles")
def recommend_ott_roles(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    user_skill_names = get_user_skill_names(db, current_user)
    if not user_skill_names:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No stored skills found for this user. Upload a resume or add skills first.",
        )

    results = evaluate_roles_ott(user_skill_names)
    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No roles could be evaluated.",
        )

    ranked_roles = [
        {"role": r["role"], "readiness_score": r["readiness_score"]}
        for r in results
    ]
    top_role = results[0]["role"]
    top_role_missing_skills = get_ott_missing_skills_for_role(top_role, user_skill_names)
    top_role_required_skill_count = len(get_required_skills_for_role(top_role))
    top_role_matched_skill_count = len(count_genuine_skill_matches(top_role, user_skill_names))

    return {
        "ranked_roles": ranked_roles,
        "top_role": top_role,
        "top_role_readiness": results[0]["readiness_score"],
        "top_role_missing_skills": top_role_missing_skills,
        "top_role_required_skill_count": top_role_required_skill_count,
        "top_role_matched_skill_count": top_role_matched_skill_count,
    }


@router.get("/report")
def get_career_readiness_report(
    role: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    user_skill_names = get_user_skill_names(db, current_user)
    recommendation = build_recommendation(role, user_skill_names)
    return {
        "career_readiness_report": recommendation["career_readiness_report"],
        "is_ai_generated": recommendation["is_ai_generated"],
    }


@router.post("/ott-report")
def get_ott_career_readiness_report(
    request: OttReportRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Uses the caller-supplied OTT readiness score + cost-ordered missing
    # skills directly, instead of recomputing via the F1 path -- so this
    # report always agrees with whatever the OTT dashboard boxes are
    # already showing for the same role. /recommend/report (F1, standalone)
    # is untouched.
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

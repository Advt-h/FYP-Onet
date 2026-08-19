from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.pipeline.pipeline import (
    MissingGroqApiKeyError,
    NoCachedResumeError,
    run_pipeline,
    run_pipeline_cached,
    run_pipeline_react,
)
from app.pipeline.state import PipelineState
from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import User


router = APIRouter(prefix="/agent", tags=["agent"])


def _to_response(state: PipelineState) -> dict:
    return {
        "raw_resume_text": state["raw_resume_text"],
        "extracted_skills": state["extracted_skills"],
        "user_profile": state["user_profile"],
        "ranked_roles": state["ranked_roles"],
        "missing_skills": state["missing_skills"],
        "genuine_match_count": state["genuine_match_count"],
        "_raw_skill_gaps": state["_raw_skill_gaps"],
        "recommended_jobs": state["recommended_jobs"],
        "recommended_courses": state["recommended_courses"],
        "recommended_certifications": state["recommended_certifications"],
        "final_report": state["final_report"],
        "report_source": state["report_source"],
        "stage_errors": state["stage_errors"],
    }


@router.post("/run-pipeline")
async def run_agent_pipeline(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported",
        )

    pdf_content = await file.read()
    state = run_pipeline(pdf_content)

    return _to_response(state)


@router.post("/run-pipeline-cached")
async def run_agent_pipeline_cached(
    file: UploadFile | None = File(None),
    target_role: str | None = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pdf_content: bytes | None = None
    if file is not None:
        if file.content_type != "application/pdf":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files are supported",
            )
        pdf_content = await file.read()

    try:
        state = run_pipeline_cached(db, current_user, pdf_content, target_role or None)
    except NoCachedResumeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No resume on file -- please upload one first",
        )

    return _to_response(state)


@router.post("/run-pipeline-react")
async def run_agent_pipeline_react(
    file: UploadFile = File(...),
    target_role: str | None = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """ReAct-style variant of /run-pipeline-cached: Groq decides which
    pipeline stage to call next (and whether to skip one), instead of the
    hardcoded stage order the other two endpoints use. Separate route, not a
    replacement -- /run-pipeline and /run-pipeline-cached are unchanged and
    remain the reliable fallback if this path misbehaves."""
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported",
        )

    pdf_content = await file.read()

    try:
        state = run_pipeline_react(db, current_user, pdf_content, target_role or None)
    except MissingGroqApiKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    response = _to_response(state)
    response["react_trace"] = state["react_trace"]
    return response

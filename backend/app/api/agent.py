from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.pipeline.pipeline import (
    NoCachedResumeError,
    run_pipeline,
    run_pipeline_agentic,
    run_pipeline_cached,
)
from app.pipeline.state import PipelineState
from app.core.rate_limit import limit_pipeline_runs
from app.core.security import get_current_user
from app.core.uploads import read_pdf_upload
from app.db.database import get_db
from app.models.models import User


# Every route here runs the pipeline, so every route counts against the same
# per-user budget (limit_pipeline_runs). get_current_user is resolved once per
# request and shared with that dependency.
router = APIRouter(prefix="/agent", tags=["agent"], dependencies=[Depends(limit_pipeline_runs)])


# Every run_pipeline* function below is fully synchronous and slow: PyMuPDF
# page walks, spaCy/SkillNER, torch encode() calls, and blocking requests
# calls to GitHub, LinkedIn, Ollama and Groq. Calling one directly from an
# `async def` handler runs it ON the event loop, which stalls every other
# request in the process for the whole run -- /health included, and the ReAct
# route can hold the loop for minutes (up to 12 Groq turns x 20s timeout).
#
# The handlers stay `async def` so the upload body can still be awaited, and
# the blocking call is handed to run_in_threadpool() -- the same worker pool
# FastAPI would have used had these been plain `def` endpoints.
#
# Passing the SQLAlchemy Session across that boundary is safe here: only one
# thread touches it at a time, and the sqlite engine is already created with
# check_same_thread=False (see app/db/database.py).


def _to_response(state: PipelineState) -> dict:
    return {
        "raw_resume_text": state["raw_resume_text"],
        "extracted_skills": state["extracted_skills"],
        "user_profile": state["user_profile"],
        "ranked_roles": state["ranked_roles"],
        "missing_skills": state["missing_skills"],
        "genuine_match_count": state["genuine_match_count"],
        "genuine_fit_score": state["genuine_fit_score"],
        "_raw_skill_gaps": state["_raw_skill_gaps"],
        "recommended_jobs": state["recommended_jobs"],
        "recommended_courses": state["recommended_courses"],
        "recommended_certifications": state["recommended_certifications"],
        "final_report": state["final_report"],
        "report_source": state["report_source"],
        "stage_errors": state["stage_errors"],
    }


@router.post("/run-pipeline")
async def run_agent_pipeline(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    """Stateless run: nothing is read from or written to the user's profile.

    Still requires a logged-in user. It was the one pipeline route without
    get_current_user, so anyone who could reach the host could run the full
    pipeline -- spaCy, CareerBERT, Sinkhorn, LinkedIn scraping -- and spend
    the server's Groq quota, with no account at all. The frontend doesn't
    call it; it is kept for scripted/standalone use.
    """
    pdf_content = await read_pdf_upload(file)
    state = await run_in_threadpool(run_pipeline, pdf_content)

    return _to_response(state)


@router.post("/run-pipeline-cached")
async def run_agent_pipeline_cached(
    file: UploadFile | None = File(None),
    target_role: str | None = Form(None),
    force_github_refresh: bool = Form(False),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pdf_content: bytes | None = None
    if file is not None:
        pdf_content = await read_pdf_upload(file)

    try:
        state = await run_in_threadpool(
            run_pipeline_cached,
            db,
            current_user,
            pdf_content,
            target_role or None,
            force_github_refresh=force_github_refresh,
        )
    except NoCachedResumeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload your resume on the Onboarding page first (after an update, it may need uploading again).",
        )

    return _to_response(state)


@router.post("/run-pipeline-react")
async def run_agent_pipeline_react(
    file: UploadFile | None = File(None),
    target_role: str | None = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """The default recommendation route: the ReAct agent decides which
    pipeline stage to call next (including whether GitHub evidence is worth
    gathering, and whether cached GitHub data needs a re-sync).

    The file is optional, same as /run-pipeline-cached -- without one the
    agent works from the user's cached resume skills. If the agent's LLM
    can't run (no GROQ_API_KEY, or Groq failing before any result),
    run_pipeline_agentic() falls back to the fixed run_pipeline_cached()
    sequence; `orchestration` in the response says which one ran."""
    pdf_content: bytes | None = None
    if file is not None:
        pdf_content = await read_pdf_upload(file)

    try:
        state, orchestration = await run_in_threadpool(
            run_pipeline_agentic,
            db,
            current_user,
            pdf_content,
            target_role or None,
        )
    except NoCachedResumeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload your resume on the Onboarding page first (after an update, it may need uploading again).",
        )

    response = _to_response(state)
    response["orchestration"] = orchestration["mode"]
    response["fallback_reason"] = orchestration["reason"]
    response["react_trace"] = state["react_trace"]
    # Whether the agent chose to merge GitHub evidence this run -- lets the UI
    # say "the agent skipped GitHub" instead of implying a failed/empty sync.
    # None on the fallback path, which merges GitHub unconditionally.
    response["github_enriched"] = (
        state["github_enriched"] if orchestration["mode"] == "agent" else None
    )
    return response

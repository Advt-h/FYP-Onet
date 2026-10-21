from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.rate_limit import limit_resume_uploads
from app.core.security import get_current_user
from app.core.uploads import read_pdf_upload
from app.db.database import get_db
from app.models.models import User, UserProfileMemory, UserSkill
from app.pipeline.pipeline import ResumeExtractionError, extract_and_cache_resume


router = APIRouter(prefix="/resume", tags=["resume"])


def _extract_and_store_skills(
    db: Session,
    user_id: int,
    pdf_content: bytes,
    filename: str | None,
) -> list[dict]:
    """Everything in the upload path that blocks: PDF parsing, the full skill
    extraction, and the database writes -- handed to the threadpool by the
    route below (same reasoning as the comment at the top of app/api/agent.py).

    Runs the SAME extraction the pipeline does (extract_and_cache_resume():
    section-aware parsing, ALIAS_MAP tiers + SkillNER, certifications,
    education). This route used to run extract_skills() alone over the whole
    text and cache that, and the Recommendation page scores straight from the
    cache, so the full extraction never reached a score in the React app.
    """
    try:
        result = extract_and_cache_resume(db, user_id, pdf_content)
    except ResumeExtractionError as exc:
        if exc.stage == "parse_resume":
            # read_pdf_upload() rejects files that aren't PDFs at all, but a
            # truncated, encrypted or otherwise malformed one still reaches
            # PyMuPDF and fails here. That's the user's file, not the server:
            # say so with a 400 instead of a bare 500.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This PDF could not be read. It may be corrupted or password-protected.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Skill extraction failed on the server. Please try again.",
        ) from exc

    extracted_skills = result["extracted_skills"]

    # UserSkill rows with source="resume" are what the Onboarding page lists
    # back to the user. Scoring reads UserMetadata (written above), not these.
    db.query(UserSkill).filter(
        UserSkill.user_id == user_id,
        UserSkill.source == "resume",
    ).delete(synchronize_session=False)

    for match in extracted_skills:
        db.add(
            UserSkill(
                user_id=user_id,
                skill_name=match["skill"],
                source="resume",
                confidence=match["score"] / 100,
            )
        )

    db.add(
        UserProfileMemory(
            user_id=user_id,
            memory_type="resume_upload",
            content=f"Resume uploaded with {len(extracted_skills)} extracted skills",
            source="resume",
            metadata_json={
                "filename": filename,
                "extracted_skills": extracted_skills,
            },
        )
    )
    db.commit()

    return extracted_skills


@router.post("/upload", dependencies=[Depends(limit_resume_uploads)])
async def upload_resume(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    pdf_content = await read_pdf_upload(file)

    extracted_skills = await run_in_threadpool(
        _extract_and_store_skills,
        db,
        current_user.id,
        pdf_content,
        file.filename,
    )

    return {"extracted_skills": extracted_skills}

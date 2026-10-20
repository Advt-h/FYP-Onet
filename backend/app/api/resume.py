from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.security import get_current_user
from app.core.uploads import read_pdf_upload
from app.db.database import get_db
from app.models.models import User, UserProfileMemory, UserSkill
from app.services.resume_parser import extract_text_from_pdf
from app.services.skill_extractor import extract_skills
from app.services.user_metadata_service import (
    compute_resume_hash,
    get_or_create_metadata,
    needs_skill_reextraction,
    save_extracted_skills,
)


router = APIRouter(prefix="/resume", tags=["resume"])


def _extract_and_store_skills(
    db: Session,
    user_id: int,
    pdf_content: bytes,
    filename: str | None,
) -> list[dict]:
    """Everything in the upload path that blocks: PDF text extraction, the
    full-vocabulary skill sweep, and the database writes.

    Split out of upload_resume() so it can be handed to the threadpool --
    extract_skills() alone scans the entire O*NET vocabulary, and running it
    on the event loop froze every other request for the duration. Same
    reasoning as the comment at the top of app/api/agent.py.
    """
    resume_hash = compute_resume_hash(pdf_content)

    if needs_skill_reextraction(db, user_id, resume_hash):
        try:
            resume_text = extract_text_from_pdf(pdf_content)
        except Exception as exc:
            # read_pdf_upload() rejects files that aren't PDFs at all, but a
            # truncated, encrypted or otherwise malformed one still reaches
            # PyMuPDF, which raises. Without this the client got a bare 500
            # with nothing to indicate the file itself was the problem.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This PDF could not be read. It may be corrupted or password-protected.",
            ) from exc

        extracted_skills = extract_skills(resume_text)
        save_extracted_skills(db, user_id, resume_hash, extracted_skills)
    else:
        extracted_skills = get_or_create_metadata(db, user_id).extracted_skills or []

    db.query(UserSkill).filter(
        UserSkill.user_id == user_id,
        UserSkill.source == "resume",
    ).delete(synchronize_session=False)

    for match in extracted_skills:
        user_skill = UserSkill(
            user_id=user_id,
            skill_name=match["skill"],
            source="resume",
            confidence=match["score"] / 100,
        )
        db.add(user_skill)

    memory = UserProfileMemory(
        user_id=user_id,
        memory_type="resume_upload",
        content=f"Resume uploaded with {len(extracted_skills)} extracted skills",
        source="resume",
        metadata_json={
            "filename": filename,
            "extracted_skills": extracted_skills,
        },
    )
    db.add(memory)
    db.commit()

    return extracted_skills


@router.post("/upload")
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

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user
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


@router.post("/upload")
async def upload_resume(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported",
        )

    pdf_content = await file.read()
    resume_hash = compute_resume_hash(pdf_content)

    if needs_skill_reextraction(db, current_user.id, resume_hash):
        resume_text = extract_text_from_pdf(pdf_content)
        extracted_skills = extract_skills(resume_text)
        save_extracted_skills(db, current_user.id, resume_hash, extracted_skills)
    else:
        extracted_skills = get_or_create_metadata(db, current_user.id).extracted_skills

    db.query(UserSkill).filter(
        UserSkill.user_id == current_user.id,
        UserSkill.source == "resume",
    ).delete(synchronize_session=False)

    for match in extracted_skills:
        user_skill = UserSkill(
            user_id=current_user.id,
            skill_name=match["skill"],
            source="resume",
            confidence=match["score"] / 100,
        )
        db.add(user_skill)

    memory = UserProfileMemory(
        user_id=current_user.id,
        memory_type="resume_upload",
        content=f"Resume uploaded with {len(extracted_skills)} extracted skills",
        source="resume",
        metadata_json={
            "filename": file.filename,
            "extracted_skills": extracted_skills,
        },
    )
    db.add(memory)
    db.commit()

    return {"extracted_skills": extracted_skills}

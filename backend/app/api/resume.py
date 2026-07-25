from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.database import get_db
from app.models.models import User, UserProfileMemory, UserSkill
from app.services.resume_parser import extract_text_from_pdf
from app.services.skill_extractor import extract_skills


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
    resume_text = extract_text_from_pdf(pdf_content)
    extracted_skills = extract_skills(resume_text)

    for skill_name in extracted_skills:
        user_skill = UserSkill(
            user_id=current_user.id,
            skill_name=skill_name,
            source="resume",
            confidence=1.0,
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

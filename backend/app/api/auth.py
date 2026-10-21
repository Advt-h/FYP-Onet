from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.rate_limit import login_failures, too_many_requests
from app.core.security import create_access_token, get_password_hash, verify_password
from app.db.database import get_db
from app.models.models import User
from app.schemas.schemas import Token, UserCreate


router = APIRouter(prefix="/auth", tags=["auth"])


def normalize_email(email: str) -> str:
    return email.strip().lower()


def find_user_by_email(db: Session, email: str) -> User | None:
    """Case-insensitive lookup. Emails were stored exactly as typed before
    registration started lower-casing them, and phone keyboards capitalise
    the first letter, so "Advait@..." and "advait@..." must reach the same
    account. An exact match wins if an older database somehow holds two
    accounts differing only in case."""
    exact = db.query(User).filter(User.email == email).first()
    if exact is not None:
        return exact
    return db.query(User).filter(func.lower(User.email) == normalize_email(email)).first()


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(user_in: UserCreate, db: Session = Depends(get_db)):
    email = normalize_email(user_in.email)
    if find_user_by_email(db, email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    user = User(
        email=email,
        hashed_password=get_password_hash(user_in.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return {"id": user.id, "email": user.email}


@router.post("/login", response_model=Token)
def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    # Counted per email, whether or not the account exists, so the limit
    # reveals nothing about which emails are registered.
    attempt_key = normalize_email(form_data.username)
    if login_failures.is_limited(attempt_key):
        raise too_many_requests(login_failures, attempt_key, "failed login attempts")

    user = find_user_by_email(db, form_data.username.strip())
    if not user or not verify_password(form_data.password, user.hashed_password):
        login_failures.record(attempt_key)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    login_failures.reset(attempt_key)
    access_token = create_access_token(data={"sub": str(user.id)})
    return {"access_token": access_token, "token_type": "bearer"}

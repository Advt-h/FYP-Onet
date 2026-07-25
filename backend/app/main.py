from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.api.profile import router as profile_router
from app.api.recommend import router as recommend_router
from app.api.resume import router as resume_router
from app.db.init_db import create_tables


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    yield


app = FastAPI(title="Career Growth System", lifespan=lifespan)

app.include_router(auth_router)
app.include_router(profile_router)
app.include_router(recommend_router)
app.include_router(resume_router)


@app.get("/health")
def health():
    return {"status": "ok"}

from pathlib import Path

from dotenv import load_dotenv

# Must run before any `app.*` imports below -- those imports transitively
# reach app.core.config's Settings() and other module-level code, and any
# plain os.getenv() read within them (e.g. pipeline.py's GROQ_API_KEY check)
# needs os.environ already populated by the time they execute. pydantic-
# settings' own env_file loading (config.py) only fills its own declared
# Settings fields -- it does not inject other .env keys into os.environ.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI  # noqa: E402

from app.api.agent import router as agent_router  # noqa: E402
from app.api.auth import router as auth_router  # noqa: E402
from app.api.debug import router as debug_router  # noqa: E402
from app.api.profile import router as profile_router  # noqa: E402
from app.api.recommend import router as recommend_router  # noqa: E402
from app.api.resume import router as resume_router  # noqa: E402
from app.db.init_db import create_tables  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    yield


app = FastAPI(title="Career Growth System", lifespan=lifespan)

app.include_router(auth_router)
app.include_router(profile_router)
app.include_router(recommend_router)
app.include_router(resume_router)
app.include_router(agent_router)
app.include_router(debug_router)


@app.get("/health")
def health():
    return {"status": "ok"}

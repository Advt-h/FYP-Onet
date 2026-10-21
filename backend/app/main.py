from pathlib import Path

from dotenv import load_dotenv

# No PYTHONHASHSEED requirement. This process used to refuse to start unless
# it was "0", because SkillNER broke score ties in set()-iteration order and
# so returned different skills in different processes. The tie-break is now
# defined explicitly (app/services/skillner_determinism.py) and
# skill_extractor.py iterates its sets in sorted order, so extraction is the
# same under any hash seed. Verify with:
#   python scripts/investigations/measure_hash_seed_sensitivity.py

# Must run before any `app.*` imports below -- those imports transitively
# reach app.core.config's Settings() and other module-level code, and any
# plain os.getenv() read within them (e.g. pipeline.py's GROQ_API_KEY check)
# needs os.environ already populated by the time they execute. pydantic-
# settings' own env_file loading (config.py) only fills its own declared
# Settings fields -- it does not inject other .env keys into os.environ.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from app.api.agent import router as agent_router  # noqa: E402
from app.api.auth import router as auth_router  # noqa: E402
from app.api.debug import router as debug_router  # noqa: E402
from app.api.profile import router as profile_router  # noqa: E402
from app.api.recommend import router as recommend_router  # noqa: E402
from app.api.resume import router as resume_router  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.model_preload import preload_models  # noqa: E402
from app.db.migrations import run_migrations  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Alembic, not create_all: a fresh database is built from the revision
    # history, and one that predates Alembic is adopted at the baseline and
    # then brought forward. See app/db/migrations.py.
    run_migrations()
    if settings.PRELOAD_MODELS:
        preload_models()
    yield


app = FastAPI(title="Career Growth System", lifespan=lifespan)

# The React frontend runs on a different origin than this API (localhost:3000
# in development, its Vercel URL when deployed), so the browser needs an
# explicit CORS grant -- without it every fetch() fails at the browser, not
# here. Origins come from the CORS_ORIGINS setting; see app/core/config.py.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(profile_router)
app.include_router(recommend_router)
app.include_router(resume_router)
app.include_router(agent_router)
app.include_router(debug_router)


@app.get("/health")
def health():
    return {"status": "ok"}

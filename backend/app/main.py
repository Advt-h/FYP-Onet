import os
from pathlib import Path

from dotenv import load_dotenv

# Hard requirement, not a suggestion: skillner_matcher.py's SkillNER matching
# has internal set()-based tie-breaking (confirmed via PYTHONHASHSEED=random
# vs. PYTHONHASHSEED=0 across repeated fresh-process runs -- see NOTES.md)
# that is otherwise non-deterministic across process restarts, and its
# output feeds the merged skill profile that reaches OTT scoring, which must
# stay fully deterministic end to end. This can only be fixed by setting
# PYTHONHASHSEED in the shell BEFORE this process starts -- Python fixes its
# hash seed at interpreter startup, before any application code (including
# the load_dotenv() call below) ever runs, so putting this in .env like
# GROQ_API_KEY/SECRET_KEY would silently do nothing. See NOTES.md's
# "Run Backend" section for the exact commands.
if os.environ.get("PYTHONHASHSEED") != "0":
    raise RuntimeError(
        "\n\n"
        "PYTHONHASHSEED is not set to '0'.\n\n"
        "This process refuses to start without it: a component of the resume skill\n"
        "extractor (SkillNER) is non-deterministic across process restarts unless the\n"
        "hash seed is pinned, and its output must be fully deterministic since it\n"
        "feeds skill-gap scoring. Setting this in .env has NO EFFECT -- it must be set\n"
        "in the shell, before this process starts.\n\n"
        "Fix -- run from the backend/ directory, and set it in the SAME command:\n\n"
        '  cmd.exe:     cd backend && set PYTHONHASHSEED=0 && python -m uvicorn app.main:app --reload\n'
        '  PowerShell:  cd backend; $env:PYTHONHASHSEED = "0"; python -m uvicorn app.main:app --reload\n'
        "  bash:        cd backend && PYTHONHASHSEED=0 python -m uvicorn app.main:app --reload\n"
    )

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

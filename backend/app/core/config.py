from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# backend/ -- the same anchor onet_loader.py and curated_roles.py already
# resolve their data paths against, and the directory .env lives in.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Absolute, not the previous CWD-relative "sqlite:///./career_growth.db".
# That default silently resolved against wherever uvicorn happened to be
# launched from, so starting it at the repo root opened a DIFFERENT,
# freshly-created empty database than starting it in backend/ -- which is
# exactly how an empty career_growth.db ended up at the repo root next to
# the real one in backend/. Users registered against one were invisible to
# the other, with no error anywhere to explain it. Anchoring to BACKEND_DIR
# makes the launch directory irrelevant.
#
# as_posix() matters on Windows: SQLAlchemy wants forward slashes after the
# sqlite:/// prefix ("sqlite:///C:/Users/.../career_growth.db"). On POSIX the
# leading "/" of the absolute path supplies the conventional fourth slash.
DEFAULT_DATABASE_URL = f"sqlite:///{(BACKEND_DIR / 'career_growth.db').as_posix()}"


class Settings(BaseSettings):
    DATABASE_URL: str = DEFAULT_DATABASE_URL
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    MODEL_PATH: str = "data/artifacts/models/role_model.pkl"
    VECTORIZER_PATH: str = "data/artifacts/models/vectorizer.pkl"

    # Hard ceiling on an uploaded resume, enforced while reading the body
    # rather than after (see app/core/uploads.py). Resumes are 1-3 pages;
    # 10 MB is generous for a text PDF and still far below anything that
    # would threaten the process. Override via MAX_UPLOAD_BYTES in .env.
    MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024

    # Browser origins allowed to call this API, comma-separated. The local
    # Next.js dev server by default; in deployment set it to the frontend's
    # real URL, e.g. CORS_ORIGINS=https://career-growth.vercel.app
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Load spaCy/SkillNER, CareerBERT and the certification model during
    # startup instead of on the first request that needs them. On in the
    # deployment image (backend/Dockerfile), where the Space restarts after
    # sleeping and the first visitor would otherwise wait ~30-60 s. Off by
    # default so `uvicorn --reload` restarts stay fast during development.
    PRELOAD_MODELS: bool = False

    # Per-account rate limits -- see app/core/rate_limit.py. Raise them on the
    # Space (Settings -> Variables) if a live demo ever hits one.
    LOGIN_MAX_FAILURES: int = 5
    LOGIN_WINDOW_MINUTES: int = 15
    PIPELINE_RUNS_PER_HOUR: int = 20
    RESUME_UPLOADS_PER_HOUR: int = 10

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

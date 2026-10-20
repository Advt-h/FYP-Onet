"""Build-time warm-up for the deployment image (run by backend/Dockerfile).

Does the slow, network-dependent work once, while the image is built, instead
of on the first request after every restart:

  1. Downloads the CareerBERT sentence-transformer into HF_HOME. At run time
     careerbert_loader.py sets HF_HUB_OFFLINE=1, so the model must already be
     cached by then or the first request fails.
  2. Loads the en_cv_info_extr certification model, so anything it fetches on
     first load is cached too.
  3. Embeds every required skill of every catalog role and writes the
     on-disk embedding cache (data/artifacts/skill_embeddings/). A cold run
     otherwise encodes thousands of skills on the first recommendation.
  4. Runs SkillNER once, so a missing data file fails the build, not a user.

    cd backend
    python scripts/deploy_warmup.py

Safe to run locally too; it only fills caches.
"""

import os
import sys
import time
from pathlib import Path

# Must precede every import that reaches huggingface_hub: careerbert_loader
# only setdefault()s HF_HUB_OFFLINE=1, so setting it here first allows the
# download.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.setdefault("SECRET_KEY", "build-time-only")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def step(label: str):
    print(f"[warmup] {label} ...", flush=True)
    return time.perf_counter()


def done(started: float) -> None:
    print(f"[warmup]   done in {time.perf_counter() - started:.1f}s", flush=True)


def main() -> None:
    started = step("downloading CareerBERT")
    from app.embeddings.careerbert_loader import get_model

    get_model()
    done(started)

    started = step("loading certification NER model")
    import en_cv_info_extr

    en_cv_info_extr.load()
    done(started)

    started = step("embedding every catalog role's required skills")
    from app.embeddings.skill_cache import persist_cache
    from app.services.recommender import evaluate_roles_ott

    # Scoring one skill against the whole catalog touches every required
    # skill of every role, which is exactly the set worth caching.
    ranked = evaluate_roles_ott(["python"])
    persist_cache()
    print(f"[warmup]   {len(ranked)} roles scored")
    done(started)

    started = step("loading spaCy + SkillNER")
    from app.services.skillner_matcher import extract_skillner_skills

    extract_skillner_skills("Experienced with Python, Docker and Jenkins.")
    done(started)

    print("[warmup] complete", flush=True)


if __name__ == "__main__":
    main()

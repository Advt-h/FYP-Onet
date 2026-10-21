"""Load every model the request path needs, once, at server startup.

Called from app/main.py's lifespan when settings.PRELOAD_MODELS is on. Each
loader below is the same one the request path uses, so after this runs the
first upload or recommendation does no model loading at all. It also means
SkillNER's one-time load (which changes the working directory, see
skillner_matcher._temporary_cwd) happens before any request thread exists.
"""

import logging
import time

# uvicorn's own logger: it is already configured to print at INFO, so these
# timings show up in the Space's logs without any extra logging setup.
logger = logging.getLogger("uvicorn.error")


def preload_models() -> None:
    from app.embeddings.careerbert_loader import get_model
    from app.embeddings.skill_cache import get_skill_embeddings
    from app.services.certification_extractor import _get_model as get_certification_model
    from app.services.certification_extractor import certification_model_enabled
    from app.services.skillner_matcher import _get_skill_extractor

    steps = [
        ("spaCy + SkillNER", _get_skill_extractor),
        ("certification NER model", get_certification_model if certification_model_enabled() else (lambda: None)),
        ("CareerBERT", get_model),
        # Also reads the on-disk embedding cache into memory.
        ("skill embedding cache", lambda: get_skill_embeddings(["python"])),
    ]
    total = time.perf_counter()
    for label, load in steps:
        started = time.perf_counter()
        load()
        logger.info("preload: %s ready in %.1fs", label, time.perf_counter() - started)
    logger.info("preload: all models ready in %.1fs", time.perf_counter() - total)

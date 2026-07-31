import os
from functools import lru_cache

# Once cached locally, skip the per-process "phone home" revision check
# against the HF Hub. huggingface_hub reads this at import time, so it must
# be set before the sentence_transformers import below. Override with
# HF_HUB_OFFLINE=0 (e.g. on a fresh machine where the model isn't cached yet)
# to allow the initial download.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from sentence_transformers import SentenceTransformer  # noqa: E402

MODEL_NAME = "lwolfrum2/careerbert-g"


@lru_cache
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)

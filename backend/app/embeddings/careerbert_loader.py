from functools import lru_cache

from sentence_transformers import SentenceTransformer

MODEL_NAME = "lwolfrum2/careerbert-g"


@lru_cache
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)

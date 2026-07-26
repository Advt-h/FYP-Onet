import numpy as np

from app.embeddings.careerbert_loader import get_model

_skill_embedding_cache: dict[str, np.ndarray] = {}


def _normalize(skill_name: str) -> str:
    return skill_name.strip().lower()


def get_skill_embedding(skill_name: str) -> np.ndarray:
    normalized = _normalize(skill_name)

    if normalized in _skill_embedding_cache:
        return _skill_embedding_cache[normalized]

    embedding = get_model().encode(normalized)
    _skill_embedding_cache[normalized] = embedding
    return embedding


def get_profile_vector(skill_names: list[str]) -> np.ndarray:
    if not skill_names:
        return np.array([])

    embeddings = [get_skill_embedding(skill_name) for skill_name in skill_names]
    return np.mean(embeddings, axis=0)

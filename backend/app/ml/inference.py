from functools import lru_cache
from pathlib import Path

import joblib

from app.core.config import settings


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / settings.MODEL_PATH
VECTORIZER_PATH = BASE_DIR / settings.VECTORIZER_PATH


@lru_cache
def load_model_artifacts():
    missing_files = [
        str(path)
        for path in (VECTORIZER_PATH, MODEL_PATH)
        if not path.exists()
    ]
    if missing_files:
        return None, None, missing_files

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model, []


def predict_roles_from_skills(skills: list[str]) -> list[dict[str, float | str]]:
    vectorizer, model, missing_files = load_model_artifacts()
    if missing_files:
        return [
            {
                "role": "model_unavailable",
                "confidence": 0.0,
                "error": f"Missing model files: {', '.join(missing_files)}",
            }
        ]

    if not skills:
        return []

    input_text = " ".join(skill.strip() for skill in skills if skill.strip())
    if not input_text:
        return []

    input_vector = vectorizer.transform([input_text])
    probabilities = model.predict_proba(input_vector)[0]

    top_indices = probabilities.argsort()[-3:][::-1]
    return [
        {
            "role": str(model.classes_[index]),
            "confidence": float(probabilities[index]),
        }
        for index in top_indices
    ]

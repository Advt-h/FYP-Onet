from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.taxonomy.onet_loader import DEFAULT_WEIGHT, HOT_TECHNOLOGY_WEIGHT, IN_DEMAND_WEIGHT

BASE_DIR = Path(__file__).resolve().parents[2]
CURATED_ROLES_FILE = BASE_DIR / "data" / "raw" / "curated_ai_ml_roles_skills.csv"

ROLE_TITLE_COL = "role_title"
SKILL_COL = "skill"
TIER_COL = "tier"

# Mirrors O*NET's Hot Technology / In Demand / default tiers (see
# HOT_TECHNOLOGY_WEIGHT / IN_DEMAND_WEIGHT / DEFAULT_WEIGHT in onet_loader.py)
# rather than redefining separate constants, so a curated role's weights stay
# numerically identical to an O*NET role's if those get tuned later --
# "core" is equivalent to Hot Technology, "important" to In Demand.
TIER_WEIGHTS = {
    "core": HOT_TECHNOLOGY_WEIGHT,
    "important": IN_DEMAND_WEIGHT,
}


@lru_cache
def _load_curated_skills_by_role() -> dict[str, dict[str, str]]:
    df = pd.read_csv(CURATED_ROLES_FILE)

    skills_by_role: dict[str, dict[str, str]] = {}
    for role_title, group in df.groupby(ROLE_TITLE_COL):
        skills_by_role[role_title] = dict(zip(group[SKILL_COL], group[TIER_COL]))

    return skills_by_role


@lru_cache
def get_curated_role_titles() -> list[str]:
    return sorted(_load_curated_skills_by_role().keys())


def is_curated_role(role_title: str) -> bool:
    return role_title in _load_curated_skills_by_role()


def get_curated_role_skills(role_title: str) -> list[str]:
    return list(_load_curated_skills_by_role().get(role_title, {}).keys())


def get_importance_weights_for_curated_role(role_title: str, skill_names: list[str]) -> np.ndarray:
    role_skills = _load_curated_skills_by_role().get(role_title, {})

    weights = [TIER_WEIGHTS.get(role_skills.get(name), DEFAULT_WEIGHT) for name in skill_names]

    return np.array(weights)

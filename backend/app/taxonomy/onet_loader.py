from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HOT_TECHNOLOGY_WEIGHT = 1.5
IN_DEMAND_WEIGHT = 1.3
DEFAULT_WEIGHT = 1.0
ESSENTIAL_IMPORTANCE_SCALE_MIN = 1.0
ESSENTIAL_IMPORTANCE_SCALE_MAX = 5.0
ESSENTIAL_WEIGHT_MIN = 0.5
ESSENTIAL_WEIGHT_MAX = 1.0

BASE_DIR = Path(__file__).resolve().parents[2]
ONET_DIR = BASE_DIR / "data" / "raw" / "onet"

SOFTWARE_SKILLS_FILE = ONET_DIR / "software_skills.csv"
ESSENTIAL_SKILLS_FILE = ONET_DIR / "essential_skills.csv"
OCCUPATION_DATA_FILE = ONET_DIR / "occupation_data.csv"

SOC_CODE_COL = "O*NET-SOC Code"


@lru_cache
def _load_occupation_titles() -> dict[str, str]:
    df = pd.read_csv(OCCUPATION_DATA_FILE)
    return dict(zip(df[SOC_CODE_COL], df["Title"]))


@lru_cache
def _load_software_skills_by_soc() -> dict[str, list[dict]]:
    df = pd.read_csv(SOFTWARE_SKILLS_FILE)

    skills_by_soc: dict[str, list[dict]] = {}
    for soc_code, group in df.groupby(SOC_CODE_COL):
        skills_by_soc[soc_code] = [
            {
                "name": row["Workplace Example"],
                "category": row["Element Name"],
                "hot_technology": row.get("Hot Technology") == "Y",
                "in_demand": row.get("In Demand") == "Y",
            }
            for _, row in group.iterrows()
        ]

    return skills_by_soc


@lru_cache
def _load_essential_skills_by_soc() -> dict[str, list[dict]]:
    df = pd.read_csv(ESSENTIAL_SKILLS_FILE)
    importance_df = df[df["Scale ID"] == "IM"]

    skills_by_soc: dict[str, list[dict]] = {}
    for soc_code, group in importance_df.groupby(SOC_CODE_COL):
        skills_by_soc[soc_code] = [
            {
                "name": row["Element Name"],
                "importance": row["Data Value"],
            }
            for _, row in group.iterrows()
        ]

    return skills_by_soc


def get_occupation_title(soc_code: str) -> str:
    return _load_occupation_titles().get(soc_code, "")


@lru_cache
def get_occupations_by_soc_prefix(prefix: str) -> list[str]:
    return sorted(
        soc_code for soc_code in _load_occupation_titles() if soc_code.startswith(prefix)
    )


def get_occupation_skill_vocabulary(soc_code: str) -> list[str]:
    software_skills = _load_software_skills_by_soc().get(soc_code, [])
    essential_skills = _load_essential_skills_by_soc().get(soc_code, [])

    names = [skill["name"] for skill in software_skills]
    names += [skill["name"] for skill in essential_skills]
    return names


@lru_cache
def get_all_skill_vocabulary() -> list[str]:
    all_names: set[str] = set()

    for skills in _load_software_skills_by_soc().values():
        all_names.update(skill["name"] for skill in skills)

    for skills in _load_essential_skills_by_soc().values():
        all_names.update(skill["name"] for skill in skills)

    return sorted(all_names, key=str.lower)


@lru_cache
def get_priority_skill_vocabulary() -> list[str]:
    df = pd.read_csv(SOFTWARE_SKILLS_FILE)
    priority_df = df[(df["Hot Technology"] == "Y") | (df["In Demand"] == "Y")]
    return sorted(priority_df["Workplace Example"].unique(), key=str.lower)


def get_importance_weights_for_skills(soc_code: str, skill_names: list[str]) -> np.ndarray:
    software_skills = {
        skill["name"]: skill for skill in _load_software_skills_by_soc().get(soc_code, [])
    }
    essential_skills = {
        skill["name"]: skill for skill in _load_essential_skills_by_soc().get(soc_code, [])
    }

    weights = []
    for name in skill_names:
        software_entry = software_skills.get(name)
        essential_entry = essential_skills.get(name)

        if software_entry and software_entry["hot_technology"]:
            weights.append(HOT_TECHNOLOGY_WEIGHT)
        elif software_entry and software_entry["in_demand"]:
            weights.append(IN_DEMAND_WEIGHT)
        elif essential_entry:
            scale_range = ESSENTIAL_IMPORTANCE_SCALE_MAX - ESSENTIAL_IMPORTANCE_SCALE_MIN
            normalized = ESSENTIAL_WEIGHT_MIN + (ESSENTIAL_WEIGHT_MAX - ESSENTIAL_WEIGHT_MIN) * (
                essential_entry["importance"] - ESSENTIAL_IMPORTANCE_SCALE_MIN
            ) / scale_range
            weights.append(float(np.clip(normalized, ESSENTIAL_WEIGHT_MIN, ESSENTIAL_WEIGHT_MAX)))
        else:
            weights.append(DEFAULT_WEIGHT)

    return np.array(weights)

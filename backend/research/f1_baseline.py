"""F1-based role-matching baseline, kept for the paper's benchmark comparison
against the OTT (optimal-transport) scoring path in app.services.recommender.

Relocated here (Step 1 of the FYP prototype pivot) when auto role-recommendation
was removed from the live product -- these functions are no longer reachable
from any API route. They are additive research code, not wired into the app.
"""

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.models.models import RecommendationHistory, User, UserProfileMemory
from app.services.recommender import (
    generate_career_readiness_report,
    get_required_skills_for_role,
    get_user_skill_names,
    load_role_catalog,
)
from app.taxonomy.onet_loader import get_all_skill_vocabulary


BASE_DIR = Path(__file__).resolve().parents[1]
# Hand-seeded certifications per O*NET occupation -- O*NET itself has no
# certification data, so this is a small standalone mapping, not derived
# from any O*NET source file.
ONET_CERTIFICATIONS_PATH = BASE_DIR / "data" / "processed" / "onet_certifications.csv"

GENERIC_WORDS = {
    "and",
    "or",
    "team",
    "project",
    "strategy",
    "design",
    "management",
    "system",
    "process",
    "analysis",
    "architecture",
    "experience",
    "knowledge",
    "development",
    "engineering",
}


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def normalize_skill(value: Any) -> str:
    text = normalize_text(value).lower()
    text = text.replace("(", " ").replace(")", " ")
    text = " ".join(
        token
        for token in text.split()
        if len(token) >= 3 and token not in GENERIC_WORDS
    )
    return text.strip()


@lru_cache
def load_allowed_skills() -> set[str]:
    return {
        skill
        for skill in (normalize_skill(name) for name in get_all_skill_vocabulary())
        if skill
    }


@lru_cache
def load_certifications_dataset() -> pd.DataFrame:
    df = pd.read_csv(
        ONET_CERTIFICATIONS_PATH,
        encoding="utf-8-sig",
        encoding_errors="replace",
    ).fillna("")

    required_columns = {"soc_code", "occupation_title", "certification_name"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Certifications dataset is missing required columns: {missing}")

    return df


@lru_cache
def load_mapping_rows(path: Path) -> tuple[dict[str, str], ...]:
    if not path.exists() or path.stat().st_size == 0:
        return ()

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as file:
        sample = file.read(2048)
        file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(file, dialect=dialect)
        if not reader.fieldnames:
            return ()

        return tuple(dict(row) for row in reader)


def map_items_for_skills(path: Path, missing_skills: list[str]) -> list[dict[str, str]]:
    rows = load_mapping_rows(path)
    if not rows or not missing_skills:
        return []

    normalized_missing = [skill.lower() for skill in missing_skills]
    matches = []
    seen = set()

    for row in rows:
        searchable_text = " ".join(normalize_text(value).lower() for value in row.values())
        if not any(skill in searchable_text for skill in normalized_missing):
            continue

        row_key = tuple(sorted(row.items()))
        if row_key in seen:
            continue

        seen.add(row_key)
        matches.append(row)
        if len(matches) >= 5:
            break

    return matches


def get_certifications_for_role(role: str) -> list[str]:
    df = load_certifications_dataset()
    role_rows = df[df["occupation_title"].str.lower() == role.lower()]

    certifications = []
    seen = set()
    for value in role_rows["certification_name"]:
        normalized = value.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        certifications.append(value.strip())
        if len(certifications) >= 5:
            break

    return certifications


def calculate_match_score(user_skills: set[str], required_skills: list[str]) -> dict[str, float]:
    required = {normalize_skill(skill) for skill in required_skills}
    matched = required & user_skills

    matched_count = len(matched)
    required_count = len(required)

    precision = matched_count / len(user_skills) if user_skills else 0
    recall = matched_count / required_count if required_count else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0

    return {
        "match_score": round(f1, 4),
        "matched_count": matched_count,
        "required_count": required_count,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def build_recommendation(
    role: str,
    user_skill_names: list[str],
) -> dict[str, Any]:
    normalized_user_skills = {
        normalize_skill(skill)
        for skill in user_skill_names
        if normalize_skill(skill)
    }
    required_skills = get_required_skills_for_role(role)
    filtered_role_skills = [
        skill
        for skill in required_skills
        if normalize_skill(skill) in load_allowed_skills()
    ]
    missing_skills = [
        skill
        for skill in filtered_role_skills
        if normalize_skill(skill) not in normalized_user_skills
    ]
    score_result = calculate_match_score(normalized_user_skills, filtered_role_skills)
    match_score = score_result["match_score"]
    print(f"filtered_role_skill_count={len(filtered_role_skills)}")
    print(f"matched_skill_count={score_result['matched_count']}")
    print(f"final_match_score={match_score}")
    # TODO: integrate Coursera dataset for course recommendations
    recommended_courses = []
    # TODO: integrate GitHub skill-to-project dataset for project recommendations
    recommended_projects = []
    recommended_certifications = get_certifications_for_role(role)
    report_result = generate_career_readiness_report(role, match_score, missing_skills, user_skill_names)

    return {
        "role": role,
        "match_score": match_score,
        "missing_skills": missing_skills,
        "recommended_courses": recommended_courses,
        "recommended_projects": recommended_projects,
        "recommended_certifications": recommended_certifications,
        "career_readiness_report": report_result["report"],
        "is_ai_generated": report_result["is_ai_generated"],
    }


def save_recommendation(
    db: Session,
    user_id: int,
    recommendation: dict[str, Any],
) -> None:
    db.add(
        RecommendationHistory(
            user_id=user_id,
            recommended_role=recommendation["role"],
            match_score=recommendation["match_score"],
            missing_skills=recommendation["missing_skills"],
            recommended_courses=recommendation["recommended_courses"],
            recommended_projects=recommendation["recommended_projects"],
            recommended_certifications=recommendation["recommended_certifications"],
        )
    )


def generate_custom_role_recommendation(
    db: Session,
    user: User,
    role_category: str,
) -> dict[str, Any]:
    role = normalize_text(role_category)
    user_skill_names = get_user_skill_names(db, user)
    recommendation = build_recommendation(role, user_skill_names)
    response = {"role_category": role, **{k: v for k, v in recommendation.items() if k != "role"}}

    save_recommendation(db, user.id, recommendation)
    db.add(
        UserProfileMemory(
            user_id=user.id,
            memory_type="custom_role_recommendation",
            content=f"Generated custom recommendation for {role}",
            source="recommender",
            metadata_json=response,
        )
    )
    db.commit()

    return response


def generate_recommendations(db: Session, user: User) -> list[dict[str, Any]]:
    user_skill_names = get_user_skill_names(db, user)
    normalized_user_skills = {
        normalize_skill(skill)
        for skill in user_skill_names
        if normalize_skill(skill)
    }

    all_roles = list(load_role_catalog().keys())

    # Step 1 -- score all roles without Mistral (fast)
    scored = []
    for role in all_roles:
        required_skills = get_required_skills_for_role(role)
        filtered_role_skills = [
            skill for skill in required_skills
            if normalize_skill(skill) in load_allowed_skills()
        ]
        missing_skills = [
            skill for skill in filtered_role_skills
            if normalize_skill(skill) not in normalized_user_skills
        ]
        match_score = calculate_match_score(normalized_user_skills, filtered_role_skills)["match_score"]
        scored.append((role, match_score, missing_skills))

    # Step 2 -- pick top 3 by match score
    scored.sort(key=lambda x: x[1], reverse=True)
    top_3 = scored[:3]

    # Step 3 -- build full recommendations only for top 3 (1 Mistral call each)
    recommendations = []
    for role, match_score, missing_skills in top_3:
        recommendation = build_recommendation(role, user_skill_names)
        recommendations.append(recommendation)
        save_recommendation(db, user.id, recommendation)

    db.add(
        UserProfileMemory(
            user_id=user.id,
            memory_type="recommendation",
            content=f"Generated {len(recommendations)} role recommendations",
            source="recommender",
            metadata_json={"recommendations": recommendations},
        )
    )
    db.commit()

    return recommendations

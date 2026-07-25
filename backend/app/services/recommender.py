import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sqlalchemy.orm import Session

from app.ml.inference import predict_roles_from_skills
from app.models.models import (
    RecommendationHistory,
    User,
    UserProfileMemory,
    UserSkill,
)


BASE_DIR = Path(__file__).resolve().parents[2]
ROLES_DATASET_PATH = BASE_DIR / "data" / "processed" / "roles_skills_train.csv"
TECHNICAL_SKILLS_PATH = BASE_DIR / "data" / "processed" / "technical_skills.csv"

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

CATEGORY_RULES = [
    ("Backend Developer", ["backend", "django", "flask", "fastapi", "api developer", "python developer"]),
    ("Frontend Developer", ["frontend", "react", "angular", "vue", "javascript"]),
    ("Full Stack Developer", ["full stack", "fullstack", "mern", "mean"]),
    ("Data Analyst", ["data analyst", "tableau", "power bi", "reporting analyst"]),
    ("Data Scientist", ["data scientist", "statistical modeling"]),
    ("ML Engineer", ["machine learning", "ml engineer", "ai engineer", "deep learning"]),
    ("DevOps Engineer", ["devops", "ci/cd", "docker", "kubernetes", "sre"]),
    ("Cloud Engineer", ["cloud", "aws", "azure", "gcp"]),
    ("Cybersecurity Analyst", ["security", "cybersecurity", "penetration", "soc"]),
    ("Database Administrator", ["database administrator", "dba", "sql administrator"]),
]
DEFAULT_CATEGORY = "Software Engineer"

ROLE_ALLOWED_DOMAINS = {
    "Backend Developer": {"backend"},
    "Frontend Developer": {"frontend"},
    "Full Stack Developer": {"backend", "frontend"},
    "Data Analyst": {"data"},
    "Data Scientist": {"data", "ml"},
    "ML Engineer": {"ml", "data"},
    "DevOps Engineer": {"devops", "cloud"},
    "Cloud Engineer": {"cloud", "devops"},
    "Cybersecurity Analyst": {"security"},
    "Database Administrator": {"database"},
    "Software Engineer": {"backend", "frontend"},
}

SKILL_DOMAIN_ALIASES = {
    "cybersecurity": "security",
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


def normalize_domain(value: Any) -> str:
    return normalize_text(value).lower()


def split_skills(value: Any) -> list[str]:
    text = normalize_text(value)
    if not text:
        return []

    normalized = text.replace(";", ",").replace("|", ",").replace("\n", ",")
    if "," in normalized:
        return [skill.strip() for skill in normalized.split(",") if skill.strip()]

    return list(dict.fromkeys(skill.strip() for skill in normalized.split() if skill.strip()))


@lru_cache
def load_allowed_skills() -> set[str]:
    df = pd.read_csv(
        TECHNICAL_SKILLS_PATH,
        encoding="utf-8-sig",
        encoding_errors="replace",
    ).fillna("")
    if "skill" not in df.columns:
        raise ValueError("Technical skills dataset must contain a skill column")

    return {
        skill
        for skill in df["skill"].apply(normalize_skill)
        if skill
    }


@lru_cache
def load_skill_domains() -> dict[str, str]:
    df = pd.read_csv(
        TECHNICAL_SKILLS_PATH,
        encoding="utf-8-sig",
        encoding_errors="replace",
    ).fillna("")
    if "skill" not in df.columns:
        raise ValueError("Technical skills dataset must contain a skill column")

    domain_column = "domain" if "domain" in df.columns else "category"
    if domain_column not in df.columns:
        raise ValueError("Technical skills dataset must contain a domain or category column")

    skill_domains = {}
    for _, row in df.iterrows():
        skill = normalize_skill(row["skill"])
        domain = normalize_domain(row[domain_column])
        domain = SKILL_DOMAIN_ALIASES.get(domain, domain)

        if skill and domain:
            skill_domains[skill] = domain

    return skill_domains


def extract_allowed_skills_from_text(value: Any) -> list[str]:
    allowed_skills = load_allowed_skills()
    normalized_text = normalize_skill(value)
    normalized_tokens = set(normalized_text.split())
    filtered_skills = []

    for skill in sorted(allowed_skills):
        if " " in skill:
            if skill in normalized_text:
                filtered_skills.append(skill)
        elif skill in normalized_tokens:
            filtered_skills.append(skill)

    return filtered_skills


def categorize_role(role: str) -> str:
    role_text = role.lower()
    for category, keywords in CATEGORY_RULES:
        if any(keyword in role_text for keyword in keywords):
            return category
    return DEFAULT_CATEGORY


@lru_cache
def load_roles_dataset() -> pd.DataFrame:
    df = pd.read_csv(
        ROLES_DATASET_PATH,
        sep=None,
        engine="python",
        encoding="utf-8-sig",
        encoding_errors="replace",
    ).fillna("")
    df = df.rename(
        columns={
            "Job Title": "role",
            "Job Description": "description",
            "Skills": "skills",
            "Certifications": "certifications",
        }
    )

    required_columns = {"role", "skills", "role_category"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Roles dataset is missing required columns: {missing}")

    skill_columns = [
        column
        for column in df.columns
        if column not in {"role", "description", "certifications", "role_category"}
        and not column.startswith("Unnamed:")
    ]
    if "skills" not in skill_columns:
        skill_columns.append("skills")

    df["required_skills"] = df.apply(
        lambda row: sorted(
            {
                skill
                for column in skill_columns
                for skill in extract_allowed_skills_from_text(row[column])
            },
            key=str.lower,
        ),
        axis=1,
    )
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


def get_required_skills_for_role(role: str) -> list[str]:
    df = load_roles_dataset()
    role_rows = df[df["role_category"].str.lower() == role.lower()]

    if role_rows.empty:
        role_rows = df[df["role"].str.lower().str.contains(role.lower(), regex=False)]

    skills = {
        skill
        for required_skills in role_rows["required_skills"]
        for skill in required_skills
    }
    return sorted(skills, key=str.lower)


def get_specific_roles_for_category(
    role_category: str,
    user_skill_names: list[str],
) -> list[str]:
    df = load_roles_dataset()
    role_rows = df[df["role_category"].str.lower() == role_category.lower()]

    if role_rows.empty:
        role_rows = df[df["role"].str.lower().str.contains(role_category.lower(), regex=False)]

    user_skills = {
        normalize_skill(skill)
        for skill in user_skill_names
        if normalize_skill(skill)
    }
    ranked_roles = []
    seen = set()

    for _, row in role_rows.iterrows():
        role = row["role"]
        role_name = normalize_text(role)
        normalized = role_name.lower()
        if not role_name or normalized in seen:
            continue

        seen.add(normalized)
        role_skills = [
            normalize_skill(skill)
            for skill in row["required_skills"]
            if normalize_skill(skill)
        ]
        role_skill_set = set(role_skills)
        matched_skills = sorted(role_skill_set & user_skills)
        missing_skills = sorted(role_skill_set - user_skills)
        match_score = (
            len(matched_skills) / len(role_skill_set)
            if role_skill_set
            else 0.0
        )

        ranked_roles.append(
            {
                "role": role_name,
                "match_score": match_score,
                "matched_skill_count": len(matched_skills),
                "missing_skill_count": len(missing_skills),
            }
        )

    ranked_roles.sort(
        key=lambda item: (
            item["match_score"],
            item["matched_skill_count"],
            -item["missing_skill_count"],
        ),
        reverse=True,
    )

    return [item["role"] for item in ranked_roles[:3]]


def get_certifications_for_role(role: str) -> list[str]:
    df = load_roles_dataset()
    role_rows = df[df["role_category"].str.lower() == role.lower()]

    if role_rows.empty:
        role_rows = df[df["role"].str.lower().str.contains(role.lower(), regex=False)]

    if "certifications" not in role_rows.columns:
        return []

    certifications = []
    seen = set()
    for value in role_rows["certifications"]:
        for certification in split_skills(value):
            normalized = certification.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            certifications.append(certification)
            if len(certifications) >= 5:
                return certifications

    return certifications


def calculate_match_score(user_skills: set[str], required_skills: list[str]) -> float:
    if not required_skills:
        return 0.0

    required = {normalize_skill(skill) for skill in required_skills}
    matched = required & user_skills
    return round(len(matched) / len(required), 4)


def get_allowed_domains_for_role(role: str) -> set[str]:
    role_category = categorize_role(role)
    return ROLE_ALLOWED_DOMAINS.get(role_category, ROLE_ALLOWED_DOMAINS[DEFAULT_CATEGORY])


def filter_missing_skills_by_domain(
    role: str,
    missing_skills: list[str],
) -> list[str]:
    allowed_domains = get_allowed_domains_for_role(role)
    skill_domains = load_skill_domains()

    return [
        skill
        for skill in missing_skills
        if skill_domains.get(normalize_skill(skill)) in allowed_domains
    ]


def get_user_skill_names(db: Session, user: User) -> list[str]:
    stored_skills = (
        db.query(UserSkill)
        .filter(UserSkill.user_id == user.id)
        .all()
    )
    return [skill.skill_name for skill in stored_skills]


def generate_career_readiness_report(
    role: str,
    match_score: float,
    missing_skills: list[str],
    user_skill_names: list[str],
) -> str:
    readiness_percent = round(match_score * 100)
    top_missing_skills = ", ".join(missing_skills[:5]) if missing_skills else "advanced skills"
    top_user_skills = ", ".join(user_skill_names[:5]) if user_skill_names else "basic skills"

    fallback_report = f"You are {readiness_percent}% ready for a {role} position. You have a good foundation with your current skills but need to focus on: {top_missing_skills}. Start by learning one of these missing skills through targeted practice or courses."

    try:
        # Quick health check with very short timeout
        requests.get("http://localhost:11434/api/tags", timeout=2)
    except Exception:
        # Ollama not available, return fallback immediately
        return fallback_report

    prompt = f"""Write a 3-4 sentence personalized career readiness report in second person for a {role} role. 
Your readiness level is {readiness_percent}%. 
Your matched skills include: {top_user_skills}. 
The missing skills you need are: {top_missing_skills}. 
End with one actionable next step. Do not use bullet points."""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "stream": False,
                "prompt": prompt,
            },
            timeout=20,
        )
        response.raise_for_status()
        return response.json()["response"].strip()
    except Exception:
        return fallback_report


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
    raw_missing_skills = [
        skill
        for skill in filtered_role_skills
        if normalize_skill(skill) not in normalized_user_skills
    ]
    missing_skills = filter_missing_skills_by_domain(role, raw_missing_skills)
    matched_skill_count = len(filtered_role_skills) - len(raw_missing_skills)
    match_score = calculate_match_score(normalized_user_skills, filtered_role_skills)
    print(f"filtered_role_skill_count={len(filtered_role_skills)}")
    print(f"matched_skill_count={matched_skill_count}")
    print(f"final_match_score={match_score}")
    # TODO: integrate Coursera dataset for course recommendations
    recommended_courses = []
    # TODO: integrate GitHub skill-to-project dataset for project recommendations
    recommended_projects = []
    recommended_certifications = get_certifications_for_role(role)
    career_readiness_report = generate_career_readiness_report(role, match_score, missing_skills, user_skill_names)

    return {
        "role": role,
        "specific_roles": get_specific_roles_for_category(role, user_skill_names),
        "match_score": match_score,
        "missing_skills": missing_skills,
        "recommended_courses": recommended_courses,
        "recommended_projects": recommended_projects,
        "recommended_certifications": recommended_certifications,
        "career_readiness_report": career_readiness_report,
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

    all_roles = [
        "Backend Developer",
        "Frontend Developer",
        "Full Stack Developer",
        "Data Analyst",
        "Data Scientist",
        "ML Engineer",
        "DevOps Engineer",
        "Cloud Engineer",
        "Cybersecurity Analyst",
        "Database Administrator",
        "Software Engineer",
    ]

    # Step 1 — score all roles without Mistral (fast)
    scored = []
    for role in all_roles:
        normalized_user_skills = {
            normalize_skill(skill)
            for skill in user_skill_names
            if normalize_skill(skill)
        }
        required_skills = get_required_skills_for_role(role)
        filtered_role_skills = [
            skill for skill in required_skills
            if normalize_skill(skill) in load_allowed_skills()
        ]
        raw_missing = [
            skill for skill in filtered_role_skills
            if normalize_skill(skill) not in normalized_user_skills
        ]
        missing_skills = filter_missing_skills_by_domain(role, raw_missing)
        match_score = calculate_match_score(normalized_user_skills, filtered_role_skills)
        scored.append((role, match_score, missing_skills))

    # Step 2 — pick top 3 by match score
    scored.sort(key=lambda x: x[1], reverse=True)
    top_3 = scored[:3]

    # Step 3 — build full recommendations only for top 3 (1 Mistral call each)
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
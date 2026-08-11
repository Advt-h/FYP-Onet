import csv
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sqlalchemy.orm import Session

from app.embeddings.skill_cache import get_skill_embedding
from app.models.models import (
    RecommendationHistory,
    User,
    UserProfileMemory,
    UserSkill,
)
from app.ott.sinkhorn import build_importance_weighted_cost, compute_skill_gaps, sinkhorn_unbalanced
from app.taxonomy.curated_roles import (
    get_curated_role_skills,
    get_curated_role_titles,
    get_importance_weights_for_curated_role,
    is_curated_role,
)
from app.taxonomy.onet_loader import (
    get_all_skill_vocabulary,
    get_importance_weights_for_skills,
    get_occupation_skill_vocabulary,
    get_occupation_title,
    get_occupations_by_soc_prefix,
    get_priority_skill_vocabulary,
)


BASE_DIR = Path(__file__).resolve().parents[2]
# Hand-seeded certifications per O*NET occupation — O*NET itself has no
# certification data, so this is a small standalone mapping, not derived
# from any O*NET source file.
ONET_CERTIFICATIONS_PATH = BASE_DIR / "data" / "processed" / "onet_certifications.csv"

ONET_ROLE_SOC_PREFIX = "15-"  # Computer and Mathematical Occupations family

# Non-CS/IT occupations within the "15-" family -- math/stats/actuarial roles
# that share the SOC prefix but aren't CS/IT roles this system should
# recommend. Data Scientists and Business Intelligence Analysts (15-2051.00 /
# 15-2051.01) deliberately stay IN despite sharing the 15-20xx sub-prefix
# with several of these, which is why this is an explicit exclusion list
# rather than a narrower prefix. Roadmap step 2 (CS/IT-only role catalog).
EXCLUDED_SOC_CODES = frozenset({
    "15-2011.00",  # Actuaries
    "15-2021.00",  # Mathematicians
    "15-2031.00",  # Operations Research Analysts
    "15-2041.00",  # Statisticians
    "15-2041.01",  # Biostatisticians
    "15-2051.02",  # Clinical Data Managers
    "15-2099.00",  # Mathematical Science Occupations, All Other
    "15-2099.01",  # Bioinformatics Technicians
})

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
def load_role_catalog() -> dict[str, str | None]:
    """title -> soc_code for O*NET roles, or title -> None for curated roles
    (curated roles have no soc_code -- is_curated_role()/get_curated_role_*()
    are how downstream code should branch on source, not this value)."""
    soc_codes = get_occupations_by_soc_prefix(ONET_ROLE_SOC_PREFIX)
    catalog: dict[str, str | None] = {
        get_occupation_title(soc_code): soc_code
        for soc_code in soc_codes
        if soc_code not in EXCLUDED_SOC_CODES
    }
    catalog.update({title: None for title in get_curated_role_titles()})
    return catalog


def resolve_soc_code(role: str) -> str | None:
    """O*NET soc_code for `role`, or None if `role` doesn't resolve to an
    O*NET entry (including when it resolves to a curated role, which has no
    soc_code)."""
    role_catalog = load_role_catalog()
    if role in role_catalog:
        return role_catalog[role]

    role_lower = role.lower()
    for title, soc_code in role_catalog.items():
        if soc_code is None:
            continue
        if role_lower in title.lower() or title.lower() in role_lower:
            return soc_code

    return None


def is_known_role(role: str) -> bool:
    """True if `role` resolves to a catalog entry, O*NET or curated -- same
    exact/partial title matching as resolve_soc_code(), but doesn't require
    an O*NET soc_code, so curated roles count too."""
    role_catalog = load_role_catalog()
    if role in role_catalog:
        return True

    role_lower = role.lower()
    return any(
        role_lower in title.lower() or title.lower() in role_lower
        for title in role_catalog
    )


@lru_cache
def _priority_skill_set() -> frozenset[str]:
    return frozenset(get_priority_skill_vocabulary())


def get_required_skills_for_role(role: str) -> list[str]:
    if is_curated_role(role):
        return get_curated_role_skills(role)

    soc_code = resolve_soc_code(role)
    if soc_code is None:
        return []

    occupation_skills = get_occupation_skill_vocabulary(soc_code)
    priority_subset = [skill for skill in occupation_skills if skill in _priority_skill_set()]

    return priority_subset if priority_subset else occupation_skills


def get_specific_roles_for_category(
    role: str,
    user_skill_names: list[str],
) -> list[str]:
    soc_code = resolve_soc_code(role)
    if soc_code is None:
        return []

    sibling_group = soc_code[:4]  # O*NET SOC minor group, e.g. "15-1"
    user_skills = {
        normalize_skill(skill)
        for skill in user_skill_names
        if normalize_skill(skill)
    }

    ranked_roles = []
    for title, sibling_soc in load_role_catalog().items():
        if sibling_soc is None or sibling_soc == soc_code or not sibling_soc.startswith(sibling_group):
            continue

        role_skills = {
            normalize_skill(skill)
            for skill in get_occupation_skill_vocabulary(sibling_soc)
            if normalize_skill(skill)
        }
        match_score = len(role_skills & user_skills) / len(role_skills) if role_skills else 0.0
        ranked_roles.append((title, match_score))

    ranked_roles.sort(key=lambda item: item[1], reverse=True)
    return [title for title, _ in ranked_roles[:3]]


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


def get_user_skill_names(db: Session, user: User) -> list[str]:
    stored_skills = (
        db.query(UserSkill)
        .filter(UserSkill.user_id == user.id)
        .all()
    )
    return [skill.skill_name for skill in stored_skills]


def _format_job_listings_line(job_listings: list[dict]) -> str:
    """Same honest-or-empty framing the Groq synthesis prompt uses -- list
    what was actually scraped, or say plainly that nothing was found.
    Never invents a listing that isn't in job_listings."""
    if not job_listings:
        return "No relevant job listings were found for this role."
    listed = "; ".join(
        f"{job['title']} at {job['company']} ({job['link']})" for job in job_listings[:5]
    )
    return f"Relevant job openings currently include: {listed}."


def generate_career_readiness_report(
    role: str,
    match_score: float,
    missing_skills: list[str],
    user_skill_names: list[str],
    job_listings: list[dict] | None = None,
) -> dict[str, Any]:
    best_fit_percent = round(match_score * 100, 3)
    top_missing_skills = ", ".join(missing_skills[:5]) if missing_skills else "advanced skills"
    top_user_skills = ", ".join(user_skill_names[:5]) if user_skill_names else "basic skills"
    # None (the default) means the caller has no job-scraping context at all
    # (/recommend/report, /recommend/ott-report) -- leave the report exactly
    # as it was before job_listings existed. Only a real call site that
    # scraped jobs this run (pipeline.py) passes a list (possibly empty),
    # which is when the honest list-or-"none found" line should appear.
    job_listings_line = (
        _format_job_listings_line(job_listings) if job_listings is not None else ""
    )

    fallback_report = f"Your best fit score for a {role} position is {best_fit_percent:.3f}%, ranking ahead of the other roles evaluated for you. You have a good foundation with your current skills but need to focus on: {top_missing_skills}. Start by learning one of these missing skills through targeted practice or courses."
    if job_listings_line:
        fallback_report += f" {job_listings_line}"

    try:
        # Quick health check with very short timeout
        requests.get("http://localhost:11434/api/tags", timeout=2)
    except Exception:
        # Ollama not available, return fallback immediately
        return {"report": fallback_report, "is_ai_generated": False}

    jobs_prompt_section = (
        f"\n{job_listings_line} Mention this job-openings information plainly using only "
        "what's stated above -- never invent a job listing, company, or link that isn't "
        "given here.\n"
        if job_listings_line
        else ""
    )
    prompt = f"""Write a 3-4 sentence personalized career fit report in second person for a {role} role.
Your best fit score is {best_fit_percent:.3f}%. Quote this number exactly as given, to 3 decimal places -- do not round it further. This score shows how this role compares to the other roles evaluated for you -- it is NOT a percentage of skills you already have, and NOT a measure of how ready or prepared you are to start the job. Never use the words "readiness," "ready," or "prepared" to describe this score; call it a "best fit score" or "best fit rank" instead.
Your matched skills include: {top_user_skills}.
The missing skills you need are: {top_missing_skills}.
{jobs_prompt_section}End with one actionable next step. Do not use bullet points."""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "stream": False,
                "prompt": prompt,
            },
            # Confirmed on this machine: the real prompt (role + skills +
            # instructions) takes ~22s against local Mistral -- 20s left
            # near-zero margin and was silently falling back every time.
            timeout=40,
        )
        response.raise_for_status()
        return {"report": response.json()["response"].strip(), "is_ai_generated": True}
    except Exception:
        return {"report": fallback_report, "is_ai_generated": False}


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
        "specific_roles": get_specific_roles_for_category(role, user_skill_names),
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

    # Step 1 — score all roles without Mistral (fast)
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


# --- OTT (optimal-transport-based) evaluation path ---
# Additive alongside the F1-based pipeline above (calculate_match_score,
# build_recommendation, generate_recommendations) — not wired into it,
# and not a replacement. See backend/app/ott/sinkhorn.py and
# backend/tests/test_sinkhorn_standalone.py for the validated standalone
# algorithm this reuses.


def _cosine_distance_matrix(source_embeddings: np.ndarray, target_embeddings: np.ndarray) -> np.ndarray:
    source_norms = np.linalg.norm(source_embeddings, axis=1, keepdims=True)
    target_norms = np.linalg.norm(target_embeddings, axis=1, keepdims=True)
    similarity = (source_embeddings @ target_embeddings.T) / (source_norms @ target_norms.T)
    return 1 - similarity


_TIMING_STAGE_LABELS = {
    "skills_lookup": "Required skills + importance weights (O*NET lookup)",
    "embeddings": "Embedding lookups + cost matrix construction",
    "sinkhorn": "sinkhorn_unbalanced()",
    "gaps_and_score": "compute_skill_gaps() + score aggregation",
}


def _evaluate_role_ott(
    role: str,
    soc_code: str | None,
    user_skill_names: list[str],
    reg: float,
    tau: float,
    num_iters: int = 100,
    timing_accumulator: dict[str, float] | None = None,
) -> dict[str, Any]:
    def record_stage(stage: str, elapsed: float) -> None:
        if timing_accumulator is not None:
            timing_accumulator[stage] = timing_accumulator.get(stage, 0.0) + elapsed

    stage_start = time.perf_counter()
    required_skills = get_required_skills_for_role(role)
    if not required_skills:
        importance_weights = None
    elif is_curated_role(role):
        importance_weights = get_importance_weights_for_curated_role(role, required_skills)
    else:
        importance_weights = get_importance_weights_for_skills(soc_code, required_skills)
    record_stage("skills_lookup", time.perf_counter() - stage_start)

    if not required_skills:
        return {
            "role": role,
            "readiness_score": 0.0,
            "uncapped_avg_fulfillment": 0.0,
            "skill_gaps": [],
            "transport_diagnostics": {"iterations_run": 0, "converged": True},
        }

    stage_start = time.perf_counter()
    user_embeddings = np.array([get_skill_embedding(skill) for skill in user_skill_names])
    required_embeddings = np.array([get_skill_embedding(skill) for skill in required_skills])
    distances = _cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, importance_weights)
    record_stage("embeddings", time.perf_counter() - stage_start)

    n_user = len(user_skill_names)
    n_required = len(required_skills)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    stage_start = time.perf_counter()
    transport_plan, diagnostics = sinkhorn_unbalanced(
        cost_matrix, source_weights, target_weights, reg=reg, tau=tau, num_iters=num_iters, return_diagnostics=True
    )
    record_stage("sinkhorn", time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    skill_gaps = compute_skill_gaps(transport_plan, target_weights, required_skills)
    gap_by_skill = {entry["skill"]: entry for entry in skill_gaps}

    weight_sum = float(np.sum(importance_weights))
    if weight_sum > 0:
        capped_weighted_fulfillment = sum(
            weight * min(1.0, gap_by_skill[skill]["fulfillment_ratio"])
            for weight, skill in zip(importance_weights, required_skills)
        )
        uncapped_weighted_fulfillment = sum(
            weight * gap_by_skill[skill]["fulfillment_ratio"]
            for weight, skill in zip(importance_weights, required_skills)
        )
        readiness_score = capped_weighted_fulfillment / weight_sum
        uncapped_avg_fulfillment = uncapped_weighted_fulfillment / weight_sum
    else:
        readiness_score = 0.0
        uncapped_avg_fulfillment = 0.0
    readiness_score = float(np.clip(readiness_score, 0.0, 1.0))
    record_stage("gaps_and_score", time.perf_counter() - stage_start)

    return {
        "role": role,
        "readiness_score": readiness_score,
        "uncapped_avg_fulfillment": float(uncapped_avg_fulfillment),
        "skill_gaps": skill_gaps,
        "transport_diagnostics": diagnostics,
    }


def evaluate_roles_ott(
    user_skill_names: list[str],
    target_role: str | None = None,
    # reg=0.02 chosen over 0.1/0.05 after sensitivity sweep: reg=0.1 produced
    # near-flat readiness scores (0.0076 spread) due to over-diffuse transport;
    # reg=0.02 restores meaningful spread (0.0186) with clean convergence at
    # num_iters=1000 (verified up to 2000 iters, worst-case occupation
    # converged at iteration 501). Measured against the pre-CS/IT-filter
    # 38-occupation catalog (see EXCLUDED_SOC_CODES above) -- the qualitative
    # reg choice still holds, but these exact spread numbers haven't been
    # re-verified against the current 30-occupation catalog.
    reg: float = 0.02,
    tau: float = 1.0,
    num_iters: int = 1000,
    verbose_timing: bool = False,
) -> list[dict]:
    if target_role is not None:
        if is_curated_role(target_role):
            roles_to_evaluate = [(target_role, None)]
        else:
            soc_code = resolve_soc_code(target_role)
            if soc_code is None:
                return []
            roles_to_evaluate = [(target_role, soc_code)]
    else:
        roles_to_evaluate = list(load_role_catalog().items())

    timing_accumulator: dict[str, float] | None = {} if verbose_timing else None

    results = [
        _evaluate_role_ott(role, soc_code, user_skill_names, reg, tau, num_iters, timing_accumulator)
        for role, soc_code in roles_to_evaluate
    ]
    results.sort(key=lambda entry: entry["readiness_score"], reverse=True)

    if verbose_timing and timing_accumulator:
        total = sum(timing_accumulator.values())
        print("=" * 70)
        print("evaluate_roles_ott() STAGE TIMING BREAKDOWN")
        print("=" * 70)
        for stage, label in _TIMING_STAGE_LABELS.items():
            elapsed = timing_accumulator.get(stage, 0.0)
            pct = (elapsed / total * 100) if total > 0 else 0.0
            print(f"  {label:<55} {elapsed:8.3f}s  ({pct:5.1f}%)")
        print(f"  {'TOTAL':<55} {total:8.3f}s")
        dominant_stage = max(timing_accumulator, key=timing_accumulator.get)
        dominant_pct = timing_accumulator[dominant_stage] / total * 100 if total > 0 else 0.0
        print(f"\n  Dominant stage: {_TIMING_STAGE_LABELS[dominant_stage]} ({dominant_pct:.1f}% of total)\n")

    return results


def get_ott_missing_skills_for_role(
    role: str,
    user_skill_names: list[str],
    reg: float = 0.02,
    tau: float = 1.0,
    num_iters: int = 1000,
    # A skill genuinely present in the user's list (e.g. "mysql") still
    # rarely lands at fulfillment_ratio == 1.0 exactly -- entropic Sinkhorn
    # diffuses some of its mass across other required skills in a dense
    # cluster of synonyms (e.g. other SQL/database skills), so an
    # essentially-satisfied skill can sit at ~0.99 rather than 1.0. Filtering
    # on gap > 0 (fulfillment_ratio < 1.0 exactly) therefore flagged
    # genuinely-held skills as "missing". 0.90 was chosen empirically:
    # confirmed low enough to clear a user's real exact-match skills (lowest
    # observed case sat at 0.9962) while still catching skills the user
    # clearly doesn't have.
    fulfillment_threshold: float = 0.90,
) -> list[dict]:
    """Missing skills for a single role, worst-covered first.

    evaluate_roles_ott()'s public skill_gaps output doesn't carry the
    embedding-distance cost that drove each gap, so this recomputes the same
    transport plan for just this one role (same building blocks, same
    default reg/tau/num_iters) to attach each missing skill's cheapest
    available match cost as auxiliary data, then sorts by fulfillment_ratio
    ascending -- genuinely underserved skills first, not merely low-cost
    ones.
    """
    soc_code = resolve_soc_code(role)
    if soc_code is None:
        return []

    required_skills = get_required_skills_for_role(role)
    if not required_skills or not user_skill_names:
        return []

    importance_weights = get_importance_weights_for_skills(soc_code, required_skills)

    user_embeddings = np.array([get_skill_embedding(s) for s in user_skill_names])
    required_embeddings = np.array([get_skill_embedding(s) for s in required_skills])
    distances = _cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, importance_weights)

    n_user = len(user_skill_names)
    n_required = len(required_skills)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    transport_plan = sinkhorn_unbalanced(
        cost_matrix, source_weights, target_weights, reg=reg, tau=tau, num_iters=num_iters
    )
    skill_gaps = compute_skill_gaps(transport_plan, target_weights, required_skills)

    skill_to_index = {skill: j for j, skill in enumerate(required_skills)}
    missing = [gap for gap in skill_gaps if gap["fulfillment_ratio"] < fulfillment_threshold]
    for gap in missing:
        j = skill_to_index[gap["skill"]]
        gap["cost"] = float(cost_matrix[:, j].min())

    missing.sort(key=lambda gap: gap["fulfillment_ratio"])
    return missing


def count_genuine_skill_matches(
    role: str,
    user_skill_names: list[str],
    reg: float = 0.02,
    tau: float = 1.0,
    num_iters: int = 1000,
    dominant_share_threshold: float = 0.50,
    close_cost_threshold: float = 0.05,
) -> list[dict]:
    """Required skills genuinely matched by one close, dominant contributor.

    fulfillment_ratio >= threshold (the Missing Skills cutoff) is not the
    same thing as "the user actually has this skill" -- entropic Sinkhorn
    diffusion means 15-20 unrelated user skills can each leak a small amount
    of mass into a required skill, summing past the fulfillment bar with no
    single close match behind it (confirmed: 52 of 60 skills crossing the
    0.90 mark for one test case had no contributor above cost 0.05). A
    required skill only counts here if its single largest contributor
    supplies more than `dominant_share_threshold` of its received transport
    mass AND that contributor's embedding cost is below
    `close_cost_threshold` -- i.e. a real close match, not accumulated
    noise. This is intentionally stricter than, and independent of, the
    Missing Skills list's fulfillment_ratio threshold.
    """
    soc_code = resolve_soc_code(role)
    if soc_code is None:
        return []

    required_skills = get_required_skills_for_role(role)
    if not required_skills or not user_skill_names:
        return []

    importance_weights = get_importance_weights_for_skills(soc_code, required_skills)

    user_embeddings = np.array([get_skill_embedding(s) for s in user_skill_names])
    required_embeddings = np.array([get_skill_embedding(s) for s in required_skills])
    distances = _cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, importance_weights)

    n_user = len(user_skill_names)
    n_required = len(required_skills)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    transport_plan = sinkhorn_unbalanced(
        cost_matrix, source_weights, target_weights, reg=reg, tau=tau, num_iters=num_iters
    )

    genuine_matches = []
    for j, skill in enumerate(required_skills):
        column = transport_plan[:, j]
        total_mass = float(column.sum())
        if total_mass <= 0:
            continue

        top_idx = int(np.argmax(column))
        top_share = float(column[top_idx]) / total_mass
        top_cost = float(cost_matrix[top_idx, j])

        if top_share > dominant_share_threshold and top_cost < close_cost_threshold:
            genuine_matches.append({
                "skill": skill,
                "top_contributor": user_skill_names[top_idx],
                "top_share": top_share,
                "top_cost": top_cost,
            })

    return genuine_matches

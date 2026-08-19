import time
from functools import lru_cache
from typing import Any

import numpy as np
import requests
from sqlalchemy.orm import Session

from app.embeddings.skill_cache import get_skill_embedding
from app.models.models import User, UserSkill
from app.ott.role_fit import _cosine_distance_matrix, score_skills_against_role
from app.ott.sinkhorn import build_importance_weighted_cost, compute_skill_gaps, sinkhorn_unbalanced
from app.taxonomy.curated_roles import (
    get_curated_role_skills,
    get_curated_role_titles,
    get_importance_weights_for_curated_role,
    is_curated_role,
)
from app.taxonomy.onet_loader import (
    get_importance_weights_for_skills,
    get_occupation_skill_vocabulary,
    get_occupation_title,
    get_occupations_by_soc_prefix,
    get_priority_skill_vocabulary,
)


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


def _format_resources_line(resources: list[dict]) -> str:
    """Same honest-or-empty framing as _format_job_listings_line() --
    resources are the deterministic skill_resources.py lookup output, never
    invents a certification/course that isn't in the list."""
    if not resources:
        return "No specific courses or certifications matched your missing skills yet."
    listed = "; ".join(
        f"{r['resource_name']} ({r['provider']})" for r in resources[:5]
    )
    return f"Specific resources to consider: {listed}."


def generate_career_readiness_report(
    role: str,
    match_score: float,
    missing_skills: list[str],
    user_skill_names: list[str],
    job_listings: list[dict] | None = None,
    recommended_resources: list[dict] | None = None,
) -> dict[str, Any]:
    best_fit_percent = round(match_score * 100, 3)
    top_missing_skills = ", ".join(missing_skills[:5]) if missing_skills else "advanced skills"
    top_user_skills = ", ".join(user_skill_names[:5]) if user_skill_names else "basic skills"
    # None (the default) means the caller has no job-scraping/resource context
    # at all (/recommend/ott-report, or the relocated F1 baseline's
    # build_recommendation) -- leave the report exactly as it was before
    # these existed. Only a real call site that computed them this run
    # (pipeline.py) passes a list (possibly empty), which is when the honest
    # list-or-"none found" line should appear.
    job_listings_line = (
        _format_job_listings_line(job_listings) if job_listings is not None else ""
    )
    resources_line = (
        _format_resources_line(recommended_resources) if recommended_resources is not None else ""
    )

    fallback_report = f"Your best fit score for a {role} position is {best_fit_percent:.3f}%, reflecting how well your current skills align with what this role typically requires. You have a good foundation with your current skills but need to focus on: {top_missing_skills}."
    if resources_line:
        fallback_report += f" {resources_line}"
    else:
        fallback_report += " Start by learning one of these missing skills through targeted practice or courses."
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
    resources_prompt_section = (
        f"\n{resources_line} Mention these specific resources plainly using only what's "
        "stated above -- never invent a certification, course, or provider that isn't "
        "given here.\n"
        if resources_line
        else ""
    )
    prompt = f"""Write a 3-4 sentence personalized career fit report in second person for a {role} role.
Your best fit score is {best_fit_percent:.3f}%. Quote this number exactly as given, to 3 decimal places -- do not round it further. This score reflects how well your current skills align with what this specific role typically requires -- it is NOT a percentage of skills you already have, and NOT a comparison against any other role (only one role is evaluated here). Never use the words "readiness," "ready," or "prepared" to describe this score; call it a "best fit score" instead.
Your matched skills include: {top_user_skills}.
The missing skills you need are: {top_missing_skills}.
{resources_prompt_section}{jobs_prompt_section}End with one actionable next step. Do not use bullet points."""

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


# --- OTT (optimal-transport-based) evaluation path ---
# The F1-based baseline (calculate_match_score, build_recommendation,
# generate_recommendations) that used to live alongside this has been
# relocated to backend/research/f1_baseline.py -- kept there as the paper's
# F1 benchmark comparison, no longer wired into any live route. See
# backend/app/ott/sinkhorn.py and backend/tests/test_sinkhorn_standalone.py
# for the validated standalone algorithm this reuses.


_TIMING_STAGE_LABELS = {
    "skills_lookup": "Required skills + importance weights (O*NET lookup)",
    "embeddings": "Embedding lookups + cost matrix construction",
    "sinkhorn": "sinkhorn_unbalanced()",
    "gaps_and_score": "compute_skill_gaps() + score aggregation",
}


def get_role_skills_and_weights(role: str, soc_code: str | None) -> tuple[list[str], np.ndarray | None]:
    """Resolve a catalog role (curated or O*NET) to its required-skill list and
    importance weights -- the catalog-data-sourcing step, kept separate from
    the catalog-agnostic scoring kernel in app/ott/role_fit.py. Verbatim
    extraction of what used to be inline at the top of _evaluate_role_ott();
    also used directly by app/pipeline/pipeline.py's product-side single-role
    path (_score_catalog_role()) so both the paper and product wrappers source
    catalog inputs identically. See NOTES.md's Step 6 entry."""
    required_skills = get_required_skills_for_role(role)
    if not required_skills:
        importance_weights = None
    elif is_curated_role(role):
        importance_weights = get_importance_weights_for_curated_role(role, required_skills)
    else:
        importance_weights = get_importance_weights_for_skills(soc_code, required_skills)
    return required_skills, importance_weights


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
    required_skills, importance_weights = get_role_skills_and_weights(role, soc_code)
    record_stage("skills_lookup", time.perf_counter() - stage_start)

    return score_skills_against_role(
        role, required_skills, importance_weights, user_skill_names, reg, tau, num_iters, timing_accumulator
    )


def evaluate_roles_ott(
    user_skill_names: list[str],
    target_role: str | None = None,
    # reg=0.02 chosen over 0.1/0.05 after sensitivity sweep: reg=0.1 produced
    # near-flat readiness scores (0.0076 spread) due to over-diffuse transport;
    # reg=0.02 restores meaningful spread with clean convergence at
    # num_iters=1000 (verified up to 2000 iters, worst-case occupation
    # converged at iteration 501). Measured against the pre-CS/IT-filter
    # 38-occupation catalog (see EXCLUDED_SOC_CODES above) -- the qualitative
    # reg choice still holds, but the exact spread number from that sweep
    # (0.0186) is stale and NOT comparable to current runs: it predates both
    # the CS/IT-only filter (38 -> 30 O*NET occupations) and the 12 curated
    # AI/ML roles added on top (30 -> 42 total). Spread naturally widens as
    # the catalog grows and covers a wider range of skill-profile fit, so a
    # bigger spread on the current catalog is expected from that alone --
    # confirmed 0.0635 at reg=0.02/num_iters=1000 on the current 42-role
    # catalog. Cross-checked against numpy 2.4.4->1.26.4 (Step 2, cert
    # extraction): the group-gap value test_recommender_ott_standalone.py
    # already documented (0.0145) still matches exactly post-downgrade, so
    # the difference from the old 0.0186 figure is catalog growth, not numpy
    # or any other behavioral drift.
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

    Resolves required_skills/importance_weights via get_role_skills_and_weights()
    (same as _evaluate_role_ott()/_score_catalog_role()) so this works for
    curated roles too -- previously gated on resolve_soc_code() is None, which
    is always true for curated roles (they have no soc_code by design) and
    silently returned [] for all 12 of them regardless of actual skill gaps.
    """
    if is_curated_role(role):
        soc_code = None
    else:
        soc_code = resolve_soc_code(role)
        if soc_code is None:
            return []

    required_skills, importance_weights = get_role_skills_and_weights(role, soc_code)
    if not required_skills or not user_skill_names:
        return []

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

    Resolves required_skills/importance_weights via get_role_skills_and_weights()
    for the same reason get_ott_missing_skills_for_role() above does -- see its
    docstring for the curated-role bug this fixes.
    """
    if is_curated_role(role):
        soc_code = None
    else:
        soc_code = resolve_soc_code(role)
        if soc_code is None:
            return []

    required_skills, importance_weights = get_role_skills_and_weights(role, soc_code)
    if not required_skills or not user_skill_names:
        return []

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

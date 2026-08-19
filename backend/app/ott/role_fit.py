"""Catalog-agnostic scoring kernel: given one role's required skills (plus
optional per-skill importance weights) and one user's skill list, run the
Sinkhorn-based transport scoring and return a readiness result. Takes no
catalog/O*NET/curated-CSV input itself -- callers resolve required_skills/
importance_weights however they like before calling in.

Shared by both the paper path (app/services/recommender.py's
_evaluate_role_ott(), which resolves inputs from the 42-role catalog) and the
product path (app/services/role_scoring.py's score_role_for_user(), which
takes them as plain caller-supplied arguments) -- see NOTES.md's Step 6 entry
for the split this implements.
"""

import time
from typing import Any

import numpy as np

from app.embeddings.skill_cache import get_skill_embedding
from app.ott.sinkhorn import build_importance_weighted_cost, compute_skill_gaps, sinkhorn_unbalanced


def _cosine_distance_matrix(source_embeddings: np.ndarray, target_embeddings: np.ndarray) -> np.ndarray:
    source_norms = np.linalg.norm(source_embeddings, axis=1, keepdims=True)
    target_norms = np.linalg.norm(target_embeddings, axis=1, keepdims=True)
    similarity = (source_embeddings @ target_embeddings.T) / (source_norms @ target_norms.T)
    return 1 - similarity


def score_skills_against_role(
    role_label: str,
    required_skills: list[str],
    importance_weights: np.ndarray | None,
    user_skill_names: list[str],
    reg: float,
    tau: float,
    num_iters: int,
    timing_accumulator: dict[str, float] | None = None,
) -> dict[str, Any]:
    """importance_weights=None means every required skill is weighted equally
    (uniform 1.0) -- the product path's default when a caller has no
    curated-tier/O*NET-importance data for the skills it's handing in. The
    paper path always resolves real weights via get_role_skills_and_weights()
    before calling here, so this fallback is never exercised on that path."""

    def record_stage(stage: str, elapsed: float) -> None:
        if timing_accumulator is not None:
            timing_accumulator[stage] = timing_accumulator.get(stage, 0.0) + elapsed

    # Also guards empty user_skill_names, not just empty required_skills --
    # np.array([]) is 1-D, and _cosine_distance_matrix()'s axis=1 calls crash
    # on a 1-D input (confirmed live, Step 11: a ReAct control-flow bug let an
    # empty skill list reach this function). This branch never fires on the
    # paper path (evaluate_roles_ott()'s test fixture always has 5 real user
    # skills), so it's a pure safety net, not a behavior change there.
    if not required_skills or not user_skill_names:
        return {
            "role": role_label,
            "readiness_score": 0.0,
            "uncapped_avg_fulfillment": 0.0,
            "skill_gaps": [],
            "transport_diagnostics": {"iterations_run": 0, "converged": True},
        }

    if importance_weights is None:
        importance_weights = np.ones(len(required_skills))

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
        "role": role_label,
        "readiness_score": readiness_score,
        "uncapped_avg_fulfillment": float(uncapped_avg_fulfillment),
        "skill_gaps": skill_gaps,
        "transport_diagnostics": diagnostics,
    }

"""Step 5 of the roadmap: re-validate the locked OTT hyperparameters
(reg=0.02, tau=1.0, num_iters=1000) against the COMBINED role set (30
filtered O*NET roles + 12 curated AI/ML roles = 42 total), before wiring
curated_roles.py into evaluate_roles_ott()/load_role_catalog().

This is a standalone diagnostic only -- it does NOT modify recommender.py.
The 12 curated roles are evaluated by hand-replicating _evaluate_role_ott()'s
pipeline (same cost-matrix construction, same sinkhorn_unbalanced() call,
same readiness_score formula) but sourcing required skills / importance
weights from curated_roles.py (keyed by role_title) instead of onet_loader.py
(keyed by soc_code), since curated roles have no soc_code and aren't in
load_role_catalog() yet.
"""
import numpy as np

from app.embeddings.skill_cache import get_skill_embedding
from app.ott.sinkhorn import build_importance_weighted_cost, compute_skill_gaps, sinkhorn_unbalanced
from app.services.recommender import _cosine_distance_matrix, evaluate_roles_ott
from app.taxonomy.curated_roles import (
    get_curated_role_skills,
    get_curated_role_titles,
    get_importance_weights_for_curated_role,
)

USER_SKILLS = ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"]
REG = 0.02
TAU = 1.0
NUM_ITERS = 1000


def evaluate_curated_role_ott(
    role_title: str,
    user_skill_names: list[str],
    reg: float,
    tau: float,
    num_iters: int,
) -> dict:
    """Mirrors _evaluate_role_ott() in recommender.py, but sources required
    skills / importance weights from curated_roles.py instead of the O*NET
    soc_code path."""
    required_skills = get_curated_role_skills(role_title)
    importance_weights = get_importance_weights_for_curated_role(role_title, required_skills)

    if not required_skills:
        return {
            "role": role_title,
            "readiness_score": 0.0,
            "uncapped_avg_fulfillment": 0.0,
            "skill_gaps": [],
            "transport_diagnostics": {"iterations_run": 0, "converged": True},
        }

    user_embeddings = np.array([get_skill_embedding(skill) for skill in user_skill_names])
    required_embeddings = np.array([get_skill_embedding(skill) for skill in required_skills])
    distances = _cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, importance_weights)

    n_user = len(user_skill_names)
    n_required = len(required_skills)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    transport_plan, diagnostics = sinkhorn_unbalanced(
        cost_matrix, source_weights, target_weights, reg=reg, tau=tau, num_iters=num_iters, return_diagnostics=True
    )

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

    return {
        "role": role_title,
        "readiness_score": readiness_score,
        "uncapped_avg_fulfillment": float(uncapped_avg_fulfillment),
        "skill_gaps": skill_gaps,
        "transport_diagnostics": diagnostics,
    }


def main() -> None:
    print("=" * 70)
    print(f"COMBINED CATALOG CONVERGENCE CHECK: reg={REG}, tau={TAU}, num_iters={NUM_ITERS}")
    print("=" * 70)

    onet_results = evaluate_roles_ott(USER_SKILLS, target_role=None, reg=REG, tau=TAU, num_iters=NUM_ITERS)
    print(f"O*NET catalog roles evaluated: {len(onet_results)}")

    curated_titles = get_curated_role_titles()
    curated_results = [
        evaluate_curated_role_ott(title, USER_SKILLS, REG, TAU, NUM_ITERS) for title in curated_titles
    ]
    print(f"Curated AI/ML roles evaluated: {len(curated_results)}")

    all_results = onet_results + curated_results
    print(f"Combined total: {len(all_results)}")
    print()

    print("=" * 70)
    print("CONVERGENCE: every role's transport_diagnostics")
    print("=" * 70)
    non_converged = []
    for entry in sorted(all_results, key=lambda e: e["role"]):
        diag = entry["transport_diagnostics"]
        source = "curated" if entry["role"] in curated_titles else "onet"
        if entry["skill_gaps"]:
            print(
                f"  [{source:<7}] {entry['role']:<45} converged={diag['converged']!s:<6} "
                f"iterations_run={diag['iterations_run']}"
            )
            if not diag["converged"]:
                non_converged.append(entry["role"])
        else:
            print(f"  [{source:<7}] {entry['role']:<45} SKIPPED (0 required skills)")
    print()

    if non_converged:
        print(f"-> FLAG: {len(non_converged)} role(s) did NOT converge within {NUM_ITERS} iterations: {non_converged}")
    else:
        print(f"-> All {len(all_results)} roles converged within {NUM_ITERS} iterations at reg={REG}, tau={TAU}.")
    print()

    print("=" * 70)
    print("SCORE SPREAD across the combined 42-role set")
    print("=" * 70)
    non_empty = [entry for entry in all_results if entry["skill_gaps"]]
    scores = [entry["readiness_score"] for entry in non_empty]
    ranked = sorted(non_empty, key=lambda e: e["readiness_score"], reverse=True)

    print(f"Non-empty roles: {len(non_empty)} of {len(all_results)}")
    print(f"min={min(scores):.4f}  max={max(scores):.4f}  spread={max(scores) - min(scores):.4f}")
    print()
    print("Full ranking:")
    for i, entry in enumerate(ranked, 1):
        source = "curated" if entry["role"] in curated_titles else "onet"
        print(f"  {i:>2}. [{source:<7}] {entry['role']:<45} readiness_score={entry['readiness_score']:.4f}")
    print()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total roles: {len(all_results)} (30 O*NET + 12 curated)")
    print(f"Convergence: {'PASSED — all converged' if not non_converged else f'FAILED — {len(non_converged)} did not converge'}")
    print(f"Score spread: min={min(scores):.4f}, max={max(scores):.4f}, spread={max(scores) - min(scores):.4f}")


if __name__ == "__main__":
    main()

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

The transport math itself now lives in app/ott/transport.py, which this module
is a thin scoring wrapper over. Prefer score_skills_against_role_with_solution()
when the caller will also need the missing-skill or genuine-match lists for the
same role: it hands back the solved TransportSolution so those can be derived
from the plan that was just built, instead of solving the same problem again.
"""

from typing import Any

import numpy as np

from app.ott.transport import (
    TransportSolution,
    build_transport_solution,
    cosine_distance_matrix,
    score_from_solution,
)

# Kept as an alias so the standalone investigation scripts and anything else
# importing the old private name keep working. New code should import
# cosine_distance_matrix from app.ott.transport directly.
_cosine_distance_matrix = cosine_distance_matrix


def score_skills_against_role_with_solution(
    role_label: str,
    required_skills: list[str],
    importance_weights: np.ndarray | None,
    user_skill_names: list[str],
    reg: float,
    tau: float,
    num_iters: int,
    timing_accumulator: dict[str, float] | None = None,
) -> tuple[dict[str, Any], TransportSolution | None]:
    """Score a role and also return the transport solution behind the score.

    The solution is None when there was nothing to solve (empty required
    skills or empty user skills), in which case the score dict is the
    zero-readiness shape callers already expect.

    Deliberately a separate function rather than an extra key in the returned
    dict: that dict is persisted as UserMetadata.ott_results, and a
    TransportSolution carries numpy arrays that would break JSON encoding.
    """
    solution = build_transport_solution(
        role_label,
        required_skills,
        user_skill_names,
        importance_weights,
        reg,
        tau,
        num_iters,
        timing_accumulator,
    )
    return score_from_solution(solution, role_label, timing_accumulator), solution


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
    score, _ = score_skills_against_role_with_solution(
        role_label,
        required_skills,
        importance_weights,
        user_skill_names,
        reg,
        tau,
        num_iters,
        timing_accumulator,
    )
    return score

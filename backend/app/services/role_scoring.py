"""Product-side OTT scoring: score one role's skill list against one user's
skill list, with no catalog/O*NET/curated-CSV dependency of its own. Callers
resolve required_skills/importance_weights however they like before calling in
-- e.g. app.services.recommender.get_role_skills_and_weights() for a catalog
role today -- so a future non-catalog skill source (e.g. a hand-typed role's
skills) can call this unchanged. See NOTES.md's Step 6 entry for the
paper-vs-product split this module is one half of; app/ott/role_fit.py's
score_skills_against_role() is the shared math kernel both halves call.
"""

from typing import Any

import numpy as np

from app.ott.role_fit import score_skills_against_role, score_skills_against_role_with_solution
from app.ott.transport import TransportSolution


def score_role_for_user_with_solution(
    role_label: str,
    required_skills: list[str],
    user_skill_names: list[str],
    importance_weights: np.ndarray | None = None,
    reg: float = 0.02,
    tau: float = 1.0,
    num_iters: int = 1000,
    timing_accumulator: dict[str, float] | None = None,
) -> tuple[dict[str, Any], TransportSolution | None]:
    """score_role_for_user(), but also returning the transport solution behind
    the score, so the caller can derive missing skills and genuine matches from
    the plan that was just built instead of solving the same problem again.

    Kept on this product-side layer rather than having pipeline.py reach into
    app/ott/ directly, so the paper/product split stays intact.
    """
    return score_skills_against_role_with_solution(
        role_label,
        required_skills,
        importance_weights,
        user_skill_names,
        reg,
        tau,
        num_iters,
        timing_accumulator,
    )


def score_role_for_user(
    role_label: str,
    required_skills: list[str],
    user_skill_names: list[str],
    importance_weights: np.ndarray | None = None,
    reg: float = 0.02,
    tau: float = 1.0,
    num_iters: int = 1000,
    timing_accumulator: dict[str, float] | None = None,
) -> dict[str, Any]:
    return score_skills_against_role(
        role_label,
        required_skills,
        importance_weights,
        user_skill_names,
        reg,
        tau,
        num_iters,
        timing_accumulator,
    )

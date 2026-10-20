"""The genuine-match best-fit score (genuine_fit_score_from_solution).

The raw readiness score credits every required skill by its fulfillment
ratio, including skills that only reached that ratio through many small,
distant contributions -- entropic transport's diffusion. The genuine score
keeps credit only for skills a single close user skill dominates. These tests
pin the properties that make it safe to show as the headline number:

  * it never exceeds the raw score,
  * it equals the raw score when every credited skill is genuine,
  * it removes exactly the diffuse credit, by the stated formula.

Synthetic distances, no embedding model -- runs in well under a second.
"""

import numpy as np

from app.ott.sinkhorn import build_importance_weighted_cost, compute_skill_gaps, sinkhorn_unbalanced
from app.ott.transport import (
    TransportSolution,
    genuine_fit_score_from_solution,
    genuine_matches_from_solution,
    score_from_solution,
)

# The product path's parameters (pipeline.py OTT_REG/OTT_TAU/OTT_NUM_ITERS).
REG, TAU, NUM_ITERS = 0.02, 1.0, 1000


def _solve(distances: np.ndarray, weights: np.ndarray) -> TransportSolution:
    n_user, n_required = distances.shape
    users = [f"user_{i}" for i in range(n_user)]
    required = [f"required_{j}" for j in range(n_required)]
    cost = build_importance_weighted_cost(distances, weights)
    source = np.full(n_user, 1 / n_user)
    target = np.full(n_required, 1 / n_required)
    plan, diagnostics = sinkhorn_unbalanced(
        cost, source, target, reg=REG, tau=TAU, num_iters=NUM_ITERS, return_diagnostics=True
    )
    return TransportSolution(
        role_label="Synthetic Role",
        required_skills=required,
        user_skill_names=users,
        importance_weights=weights,
        cost_matrix=cost,
        transport_plan=plan,
        source_weights=source,
        target_weights=target,
        skill_gaps=compute_skill_gaps(plan, target, required),
        diagnostics=diagnostics,
    )


def _raw(solution: TransportSolution) -> float:
    return score_from_solution(solution, solution.role_label)["readiness_score"]


def test_equals_the_raw_score_when_every_skill_is_genuinely_matched():
    # One exact match per required skill, everything else far away.
    distances = np.full((4, 4), 0.9)
    np.fill_diagonal(distances, 0.0)
    solution = _solve(distances, np.array([1.5, 1.0, 1.3, 1.0]))

    assert len(genuine_matches_from_solution(solution)) == 4
    assert genuine_fit_score_from_solution(solution) == _raw(solution)


def test_removes_credit_that_only_came_from_diffusion():
    # required_0: one exact user skill -> genuine.
    # required_1: ten user skills, all moderately close (0.3) -> lots of mass
    #             from many contributors, none dominant or close -> NOT genuine.
    # required_2: nothing close at all.
    distances = np.full((11, 3), 0.95)
    distances[0, 0] = 0.0
    distances[1:, 1] = 0.3
    weights = np.array([1.0, 1.0, 1.0])
    solution = _solve(distances, weights)

    genuine = {m["skill"] for m in genuine_matches_from_solution(solution)}
    assert genuine == {"required_0"}

    fulfillment = {g["skill"]: g["fulfillment_ratio"] for g in solution.skill_gaps}
    assert fulfillment["required_1"] > 0.5, "the fixture must actually produce diffuse credit"

    expected = min(1.0, fulfillment["required_0"]) * 1.0 / weights.sum()
    assert np.isclose(genuine_fit_score_from_solution(solution), expected)
    assert genuine_fit_score_from_solution(solution) < _raw(solution)


def test_importance_weights_apply_exactly_as_in_the_raw_score():
    distances = np.full((3, 3), 0.95)
    distances[0, 0] = 0.0  # only required_0 is genuine
    weights = np.array([1.5, 1.0, 0.5])
    solution = _solve(distances, weights)

    f0 = next(g["fulfillment_ratio"] for g in solution.skill_gaps if g["skill"] == "required_0")
    assert np.isclose(genuine_fit_score_from_solution(solution), 1.5 * min(1.0, f0) / 3.0)


def test_never_exceeds_the_raw_score():
    rng = np.random.default_rng(11)
    for _ in range(40):
        n_user, n_required = rng.integers(2, 12), rng.integers(2, 15)
        distances = rng.uniform(0.0, 1.0, size=(n_user, n_required))
        # A few near-exact matches so some skills are genuine.
        for i in range(min(n_user, n_required) // 2):
            distances[i, rng.integers(n_required)] = rng.uniform(0.0, 0.02)
        weights = rng.choice([0.6, 1.0, 1.3, 1.5], size=n_required)
        solution = _solve(distances, weights)

        genuine_score = genuine_fit_score_from_solution(solution)
        assert 0.0 <= genuine_score <= _raw(solution) + 1e-12


def test_precomputed_genuine_set_gives_the_same_answer():
    distances = np.full((5, 4), 0.9)
    distances[0, 0] = distances[1, 2] = 0.0
    solution = _solve(distances, np.ones(4))
    genuine = {m["skill"] for m in genuine_matches_from_solution(solution)}

    assert genuine_fit_score_from_solution(solution, genuine) == genuine_fit_score_from_solution(solution)


def test_no_solution_scores_zero():
    assert genuine_fit_score_from_solution(None) == 0.0

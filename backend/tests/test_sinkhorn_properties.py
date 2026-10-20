"""Properties of the transport solver that must hold after any refactor.

The synthetic-cost tests need no model and run in well under a second -- they
pin the solver's contract (non-negativity, marginal behaviour as tau grows,
the gap arithmetic, determinism) independently of embeddings, so a break in
app/ott/sinkhorn.py is distinguishable from a break in the embedding path.

The embedding-backed tests at the bottom reproduce the qualitative checks
test_sinkhorn_standalone.py prints, as assertions.
"""

import numpy as np
import pytest

from app.ott.sinkhorn import (
    build_importance_weighted_cost,
    compute_skill_gaps,
    sinkhorn_unbalanced,
)


def _fixture_problem(n_user: int = 5, n_required: int = 8):
    """A fixed, seeded cost matrix in the range real embedding distances
    produce (cosine distance roughly 0.05-1.0, divided by importance weights)."""
    rng = np.random.default_rng(7)
    distances = rng.uniform(0.05, 1.0, size=(n_user, n_required))
    weights = np.array([1.5, 1.0, 1.3, 1.3, 1.0, 1.5, 0.8, 0.6])[:n_required]
    cost = build_importance_weighted_cost(distances, weights)
    source = np.full(n_user, 1 / n_user)
    target = np.full(n_required, 1 / n_required)
    return cost, source, target


# ---------------------------------------------------------------------------
# sinkhorn_unbalanced
# ---------------------------------------------------------------------------


def test_transport_plan_has_expected_shape_and_no_negative_mass():
    cost, source, target = _fixture_problem()
    plan = sinkhorn_unbalanced(cost, source, target, reg=0.1, tau=1.0)

    assert plan.shape == cost.shape
    assert np.all(plan >= 0.0), "transport plan contains negative mass"
    assert np.all(np.isfinite(plan)), "transport plan contains NaN or inf"


def test_diagnostics_report_real_convergence():
    cost, source, target = _fixture_problem()

    _, converged_run = sinkhorn_unbalanced(
        cost, source, target, reg=0.1, tau=1.0, num_iters=2000, return_diagnostics=True
    )
    assert converged_run["converged"] is True
    assert converged_run["iterations_run"] < 2000, (
        "a converged run must stop before the cap, or the flag means nothing"
    )

    _, capped_run = sinkhorn_unbalanced(
        cost, source, target, reg=0.01, tau=1.0, num_iters=3, return_diagnostics=True
    )
    assert capped_run["converged"] is False
    assert capped_run["iterations_run"] == 3


def test_diagnostics_report_the_achieved_residual():
    """A convergence flag nobody can check is just a claim. final_residual is
    what makes 'converged' verifiable -- and what the paper should quote."""
    cost, source, target = _fixture_problem()

    _, converged_run = sinkhorn_unbalanced(
        cost, source, target, reg=0.1, tau=1.0, num_iters=2000,
        stop_threshold=1e-8, return_diagnostics=True,
    )
    assert converged_run["final_residual"] < 1e-8

    _, capped_run = sinkhorn_unbalanced(
        cost, source, target, reg=0.01, tau=1.0, num_iters=3,
        stop_threshold=1e-8, return_diagnostics=True,
    )
    assert capped_run["final_residual"] >= 1e-8


def test_stopping_rule_is_scale_invariant():
    """The reason the stopping test is relative rather than absolute.

    u is an unnormalised scaling vector, so scaling the marginals scales it
    too. Under the old absolute test the same problem at a different scale got
    a wildly different iteration budget -- effectively a stricter tolerance
    when u was large and a looser one when it was small. Scaling both marginals
    must not change how hard the solver works, nor the answer.
    """
    cost, source, target = _fixture_problem()

    runs = {}
    for scale in (1e-3, 1.0, 1e3):
        plan, diagnostics = sinkhorn_unbalanced(
            cost, source * scale, target * scale, reg=0.02, tau=1.0,
            num_iters=2000, return_diagnostics=True,
        )
        assert diagnostics["converged"], f"failed to converge at marginal scale {scale}"
        runs[scale] = (diagnostics["iterations_run"], plan.sum(axis=0) / plan.sum())

    counts = [iterations for iterations, _ in runs.values()]
    assert max(counts) < 2 * min(counts), (
        f"iteration count swings with marginal scale: {dict(zip(runs, counts))}"
    )

    baseline = runs[1.0][1]
    for scale, (_, shares) in runs.items():
        assert np.allclose(shares, baseline, atol=1e-12), (
            f"normalised transport shares changed at marginal scale {scale}"
        )


def test_large_tau_recovers_balanced_transport():
    """tau -> inf drives the Sinkhorn exponent to 1, which is ordinary balanced
    OT: both marginals should match the inputs. This is the property that makes
    readiness_score interpretable as bounded coverage, so it is worth pinning.
    """
    cost, source, target = _fixture_problem()

    plan = sinkhorn_unbalanced(cost, source, target, reg=0.1, tau=10_000.0, num_iters=2000)
    assert np.max(np.abs(plan.sum(axis=1) - source)) < 1e-4
    assert np.max(np.abs(plan.sum(axis=0) - target)) < 1e-4

    # ...and at the production tau=1.0 the marginals are deliberately allowed
    # to drift, which is the whole point of the unbalanced formulation.
    relaxed = sinkhorn_unbalanced(cost, source, target, reg=0.1, tau=1.0, num_iters=2000)
    assert np.max(np.abs(relaxed.sum(axis=1) - source)) > np.max(np.abs(plan.sum(axis=1) - source))


def test_mass_concentrates_on_cheap_pairs():
    size = 4
    cost = np.full((size, size), 5.0)
    np.fill_diagonal(cost, 0.0)
    marginal = np.full(size, 1 / size)

    plan = sinkhorn_unbalanced(cost, marginal, marginal, reg=0.1, tau=1.0, num_iters=500)

    diagonal_share = np.diag(plan).sum() / plan.sum()
    assert diagonal_share > 0.99, f"only {diagonal_share:.4f} of mass took the zero-cost route"


def test_solver_is_deterministic():
    """Identical inputs must give bit-identical output. The whole PYTHONHASHSEED
    guard in app/main.py exists to protect determinism upstream of this; the
    solver itself must not be a second source of drift."""
    cost, source, target = _fixture_problem()

    first = sinkhorn_unbalanced(cost, source, target, reg=0.02, tau=1.0, num_iters=1000)
    second = sinkhorn_unbalanced(cost, source, target, reg=0.02, tau=1.0, num_iters=1000)

    assert np.array_equal(first, second)


# ---------------------------------------------------------------------------
# build_importance_weighted_cost
# ---------------------------------------------------------------------------


def test_importance_weights_make_important_skills_cheaper_to_reach():
    distances = np.array([[0.4, 0.4]])
    cost = build_importance_weighted_cost(distances, np.array([2.0, 0.5]))

    assert cost[0, 0] == pytest.approx(0.2)
    assert cost[0, 1] == pytest.approx(0.8)
    assert cost[0, 0] < cost[0, 1], "the higher-importance skill must cost less to reach"


def test_zero_importance_weight_is_rejected():
    with pytest.raises(ValueError, match="importance_weights"):
        build_importance_weighted_cost(np.array([[0.4, 0.4]]), np.array([1.0, 0.0]))


# ---------------------------------------------------------------------------
# compute_skill_gaps
# ---------------------------------------------------------------------------


def test_skill_gaps_arithmetic_and_ordering():
    plan = np.array([[0.05, 0.00], [0.02, 0.10]])
    target = np.array([0.1, 0.1])

    gaps = compute_skill_gaps(plan, target, ["underserved", "covered"])

    assert [g["skill"] for g in gaps] == ["underserved", "covered"], "gaps must sort worst-first"

    underserved, covered = gaps
    assert underserved["received_mass"] == pytest.approx(0.07)
    assert underserved["gap"] == pytest.approx(0.03)
    assert underserved["fulfillment_ratio"] == pytest.approx(0.7)

    assert covered["gap"] == pytest.approx(0.0)
    assert covered["fulfillment_ratio"] == pytest.approx(1.0)


def test_oversupplied_skill_reports_zero_gap_not_a_negative_one():
    """fulfillment_ratio may exceed 1.0 (unbalanced transport can overshoot),
    but gap is floored at zero -- get_ott_missing_skills_for_role() filters on
    the ratio and score_skills_against_role() caps it, so a negative gap
    leaking out here would corrupt both."""
    plan = np.array([[0.25]])
    gaps = compute_skill_gaps(plan, np.array([0.1]), ["oversupplied"])

    assert gaps[0]["gap"] == 0.0
    assert gaps[0]["fulfillment_ratio"] > 1.0


# ---------------------------------------------------------------------------
# With real embeddings
# ---------------------------------------------------------------------------

REQUIRED_SKILLS = ["Python", "Django", "PostgreSQL", "Docker", "Kubernetes", "Git", "JavaScript", "React"]
IMPORTANCE_WEIGHTS = np.array([1.5, 1.0, 1.3, 1.3, 1.0, 1.5, 0.8, 0.6])
USER_SKILLS = ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"]
SOC_CODE = "15-1252.00"  # Software Developers


@pytest.mark.embeddings
def test_fixture_skills_still_exist_in_the_onet_vocabulary():
    """The only assertion the standalone script already made. If the O*NET data
    files are regenerated and a name changes, every embedding test below is
    silently measuring something else -- so this failing first is useful."""
    from app.taxonomy.onet_loader import get_occupation_skill_vocabulary

    vocabulary = get_occupation_skill_vocabulary(SOC_CODE)
    missing = [skill for skill in REQUIRED_SKILLS if skill not in vocabulary]

    assert not missing, f"required skills missing from O*NET vocab for {SOC_CODE}: {missing}"


@pytest.mark.embeddings
def test_held_skills_are_better_covered_than_absent_ones():
    """The qualitative claim the scorer rests on, as an assertion rather than a
    printed table: skills this user actually has must end up better covered
    than ones they plainly don't."""
    from app.embeddings.skill_cache import get_skill_embedding
    from app.ott.role_fit import _cosine_distance_matrix

    user = np.array([get_skill_embedding(s) for s in USER_SKILLS])
    required = np.array([get_skill_embedding(s) for s in REQUIRED_SKILLS])
    cost = build_importance_weighted_cost(_cosine_distance_matrix(user, required), IMPORTANCE_WEIGHTS)

    source = np.full(len(USER_SKILLS), 1 / len(USER_SKILLS))
    target = np.full(len(REQUIRED_SKILLS), 1 / len(REQUIRED_SKILLS))
    plan = sinkhorn_unbalanced(cost, source, target, reg=0.02, tau=1.0, num_iters=1000)

    gap_by_skill = {g["skill"]: g for g in compute_skill_gaps(plan, target, REQUIRED_SKILLS)}

    held = ["Python", "Django"]
    absent = ["Kubernetes", "React"]
    worst_held = max(gap_by_skill[s]["gap"] for s in held)
    best_absent = min(gap_by_skill[s]["gap"] for s in absent)

    assert worst_held < best_absent, (
        "a skill the user holds is showing a larger gap than one they lack: "
        + ", ".join(f"{s}={gap_by_skill[s]['gap']:.4f}" for s in held + absent)
    )

"""Regression net for the OTT scoring path.

This is the file to run before and after touching app/ott/, app/services/
recommender.py or app/services/role_scoring.py. Two kinds of check:

* Golden baselines -- the full 42-role ranking, and the missing-skill and
  genuine-match output for one role, captured from the current code and
  asserted byte-for-byte (to 1e-9) afterwards. Extracting the shared
  transport-plan helper, or deriving missing skills from an existing plan
  instead of re-solving, must not move a single number. If it does, this
  fails and names the role.

* Invariants that hold regardless of the numbers -- the paper path and the
  product path must agree exactly, and a single-role run must match the same
  role inside a full-catalog run.

Every test needs the CareerBERT model, so the whole module is marked
`embeddings`. Expect the first run to be slow while the skill cache warms.

    pytest tests/test_ott_regression.py                # assert
    pytest tests/test_ott_regression.py --update-golden # re-baseline
"""

import pytest

from app.services.recommender import (
    count_genuine_skill_matches,
    evaluate_roles_ott,
    get_ott_missing_skills_for_role,
    get_role_skills_and_weights,
    load_role_catalog,
    resolve_soc_code,
)
from app.services.role_scoring import score_role_for_user
from app.taxonomy.curated_roles import is_curated_role

pytestmark = pytest.mark.embeddings


# The same fixture profile the standalone investigation scripts use, so the
# numbers here stay comparable to the figures recorded in NOTES.md.
USER_SKILLS = ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"]
TARGET_ROLE = "Software Developers"

OTT_REG = 0.02
OTT_TAU = 1.0
OTT_NUM_ITERS = 1000

# Software/web-adjacent roles drawn from the real O*NET half of the catalog.
PLAUSIBLE_TOP_GROUP = [
    "Software Developers",
    "Web Developers",
    "Web and Digital Interface Designers",
    "Computer Programmers",
    "Computer Systems Analysts",
]

# Security/forensics/telecom specialties with near-zero genuine overlap with
# that profile. Kept to the four that survived the CS/IT-only catalog filter
# rather than padded with unverified substitute names.
SHOULD_RANK_LOWER_GROUP = [
    "Telecommunications Engineering Specialists",
    "Penetration Testers",
    "Blockchain Engineers",
    "Digital Forensics Analysts",
]

# Deliberately well below the ~0.0145 group gap measured on the current
# catalog. The metric's full range across all roles is only ~0.06 wide, so a
# larger margin would be bigger than the spread it is testing.
GROUP_GAP_MARGIN = 0.01


@pytest.fixture(scope="module")
def full_ranking():
    """One full-catalog run shared by every test in this module -- it is the
    expensive call, and the skill cache makes repeats misleadingly cheap."""
    return evaluate_roles_ott(USER_SKILLS, reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS)


# ---------------------------------------------------------------------------
# Golden baselines
# ---------------------------------------------------------------------------


def test_full_catalog_ranking_matches_golden(full_ranking, golden):
    golden(
        "ott_full_ranking",
        {entry["role"]: entry["readiness_score"] for entry in full_ranking},
    )


def test_ranking_order_matches_golden(full_ranking, golden):
    """Scores and order are pinned separately: a refactor that perturbs scores
    in the last decimal without reordering anything is a different (and much
    less alarming) event than one that reshuffles the ranking."""
    golden("ott_ranking_order", [entry["role"] for entry in full_ranking])


def test_target_role_skill_gaps_match_golden(full_ranking, golden):
    entry = next(e for e in full_ranking if e["role"] == TARGET_ROLE)
    golden(
        "ott_target_role_gaps",
        {
            "readiness_score": entry["readiness_score"],
            "uncapped_avg_fulfillment": entry["uncapped_avg_fulfillment"],
            "transport_diagnostics": entry["transport_diagnostics"],
            "skill_gaps": entry["skill_gaps"],
        },
    )


def test_missing_skills_and_genuine_matches_match_golden(golden):
    """Guards the redundant-solve cleanup specifically.

    get_ott_missing_skills_for_role() and count_genuine_skill_matches()
    currently each rebuild the transport plan from scratch. When they are
    changed to reuse a plan the caller already computed, these two outputs
    are exactly what must not move.
    """
    missing = get_ott_missing_skills_for_role(
        TARGET_ROLE, USER_SKILLS, reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS
    )
    genuine = count_genuine_skill_matches(
        TARGET_ROLE, USER_SKILLS, reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS
    )

    golden("ott_missing_and_genuine", {"missing_skills": missing, "genuine_matches": genuine})


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


def test_single_role_run_matches_the_full_catalog_run(full_ranking):
    """Scoring one role alone must give exactly what scoring all 42 gives for
    that role -- not merely close. Any divergence means role scoring depends
    on which other roles were evaluated alongside it."""
    from_catalog = next(e for e in full_ranking if e["role"] == TARGET_ROLE)
    standalone = evaluate_roles_ott(
        USER_SKILLS, target_role=TARGET_ROLE, reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS
    )[0]

    assert standalone["readiness_score"] == from_catalog["readiness_score"]
    assert standalone["skill_gaps"] == from_catalog["skill_gaps"]
    assert standalone["transport_diagnostics"] == from_catalog["transport_diagnostics"]


def test_product_path_matches_paper_path():
    """score_role_for_user() (product) and evaluate_roles_ott(target_role=...)
    (paper) bottom out in the same kernel and must stay bit-identical.

    This is the invariant the shared-helper extraction is most likely to
    break, because it is the one place the two paths could quietly diverge
    while both still looking reasonable.
    """
    soc_code = None if is_curated_role(TARGET_ROLE) else resolve_soc_code(TARGET_ROLE)
    required_skills, importance_weights = get_role_skills_and_weights(TARGET_ROLE, soc_code)

    paper = evaluate_roles_ott(
        USER_SKILLS, target_role=TARGET_ROLE, reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS
    )[0]
    product = score_role_for_user(
        TARGET_ROLE,
        required_skills,
        USER_SKILLS,
        importance_weights,
        reg=OTT_REG,
        tau=OTT_TAU,
        num_iters=OTT_NUM_ITERS,
    )

    assert product["readiness_score"] == paper["readiness_score"]
    assert product["skill_gaps"] == paper["skill_gaps"]
    assert product["transport_diagnostics"] == paper["transport_diagnostics"]


def test_plausible_roles_outrank_clearly_unrelated_ones(full_ranking):
    """A group average, not a "Software Developers must be #1" claim -- the
    scores cluster too tightly for any single-role ordering to be meaningful."""
    score_by_role = {entry["role"]: entry["readiness_score"] for entry in full_ranking}

    unknown = [r for r in PLAUSIBLE_TOP_GROUP + SHOULD_RANK_LOWER_GROUP if r not in score_by_role]
    assert not unknown, f"these fixture roles are no longer in the catalog: {unknown}"

    top_avg = sum(score_by_role[r] for r in PLAUSIBLE_TOP_GROUP) / len(PLAUSIBLE_TOP_GROUP)
    lower_avg = sum(score_by_role[r] for r in SHOULD_RANK_LOWER_GROUP) / len(SHOULD_RANK_LOWER_GROUP)

    assert top_avg - lower_avg > GROUP_GAP_MARGIN, (
        f"software/web cluster averages {top_avg:.4f}, unrelated cluster {lower_avg:.4f} -- "
        f"gap {top_avg - lower_avg:.4f} does not clear the {GROUP_GAP_MARGIN} margin"
    )


def test_every_scored_role_produces_a_bounded_score(full_ranking):
    assert full_ranking, "the catalog produced no results at all"
    assert len(full_ranking) == len(load_role_catalog())

    for entry in full_ranking:
        assert 0.0 <= entry["readiness_score"] <= 1.0, (
            f"{entry['role']} scored {entry['readiness_score']}, outside [0, 1]"
        )

    scores = [e["readiness_score"] for e in full_ranking]
    assert scores == sorted(scores, reverse=True), "results are not sorted best-first"


def test_unresolvable_role_returns_empty_rather_than_raising():
    assert evaluate_roles_ott(USER_SKILLS, target_role="Underwater Basket Weaver") == []
    assert get_ott_missing_skills_for_role("Underwater Basket Weaver", USER_SKILLS) == []
    assert count_genuine_skill_matches("Underwater Basket Weaver", USER_SKILLS) == []


def test_empty_user_skill_list_scores_zero_instead_of_crashing():
    """An empty skill list reaching the scorer used to raise an AxisError from
    numpy (np.array([]) is 1-D). The guard that fixed it is load-bearing for
    the ReAct path, where tool ordering is chosen by the model."""
    results = evaluate_roles_ott([], target_role=TARGET_ROLE)

    assert len(results) == 1
    assert results[0]["readiness_score"] == 0.0
    assert results[0]["skill_gaps"] == []

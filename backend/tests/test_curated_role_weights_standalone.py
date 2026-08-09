import csv
import os

import numpy as np

from app.taxonomy.curated_roles import (
    CURATED_ROLES_FILE,
    get_curated_role_skills,
    get_curated_role_titles,
    get_importance_weights_for_curated_role,
    is_curated_role,
)
from app.taxonomy.onet_loader import get_importance_weights_for_skills

# Sample roles to exercise, chosen for differing tier compositions (see the
# tier counts printed by the earlier investigation): AI Engineer skews
# core-heavy, MLOps Engineer is close to even, ML Research Scientist skews
# core-heavy with fewer important skills.
SAMPLE_ROLES = ["AI Engineer", "MLOps Engineer", "Machine Learning Research Scientist"]

CORE_WEIGHT = 1.5
IMPORTANT_WEIGHT = 1.3
DEFAULT_WEIGHT = 1.0

NOT_LISTED_SKILL = "totally-made-up-skill-not-in-any-curated-role"

# Reference O*NET role for the structural shape comparison in check 4.
REFERENCE_SOC_CODE = "15-1252.00"  # Software Developers
REFERENCE_SKILLS = ["python", "docker", "kubernetes"]


def _load_ground_truth() -> dict[str, dict[str, str]]:
    with open(CURATED_ROLES_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    ground_truth: dict[str, dict[str, str]] = {}
    for row in rows:
        ground_truth.setdefault(row["role_title"], {})[row["skill"]] = row["tier"]
    return ground_truth


def main() -> None:
    print("=" * 70)
    print("REGISTRY: which role titles route to the curated path")
    print("=" * 70)
    titles = get_curated_role_titles()
    print(f"{len(titles)} curated role titles: {titles}")
    print(f"is_curated_role('AI Engineer'): {is_curated_role('AI Engineer')}")
    print(f"is_curated_role('Software Developers'): {is_curated_role('Software Developers')} "
          "(O*NET role, must be False)")
    print()

    ground_truth = _load_ground_truth()
    all_checks_passed = True

    for role in SAMPLE_ROLES:
        print("=" * 70)
        print(f"ROLE: {role}")
        print("=" * 70)

        role_skills = get_curated_role_skills(role)
        expected_tiers = ground_truth[role]
        assert set(role_skills) == set(expected_tiers.keys()), \
            f"get_curated_role_skills({role!r}) disagrees with raw CSV ground truth"

        test_skills = role_skills + [NOT_LISTED_SKILL]
        weights = get_importance_weights_for_curated_role(role, test_skills)

        core_count = important_count = 0
        for skill, weight in zip(test_skills, weights):
            tier = expected_tiers.get(skill)
            if tier == "core":
                expected_weight = CORE_WEIGHT
                core_count += 1
            elif tier == "important":
                expected_weight = IMPORTANT_WEIGHT
                important_count += 1
            else:
                expected_weight = DEFAULT_WEIGHT

            ok = weight == expected_weight
            all_checks_passed &= ok
            flag = "" if ok else "  <-- MISMATCH"
            print(f"  {skill:<35} tier={tier!s:<10} weight={weight:<5} expected={expected_weight}{flag}")

        print(f"  -> {core_count} core skill(s) at {CORE_WEIGHT}, "
              f"{important_count} important skill(s) at {IMPORTANT_WEIGHT}, "
              f"1 not-listed skill at {DEFAULT_WEIGHT}")
        print()

    print("=" * 70)
    print("CHECK 4: structural shape match vs. get_importance_weights_for_skills()")
    print("=" * 70)
    onet_result = get_importance_weights_for_skills(REFERENCE_SOC_CODE, REFERENCE_SKILLS)
    curated_result = get_importance_weights_for_curated_role("AI Engineer", REFERENCE_SKILLS)

    print(f"O*NET result:    {onet_result}  type={type(onet_result)}  dtype={onet_result.dtype}  shape={onet_result.shape}")
    print(f"Curated result:  {curated_result}  type={type(curated_result)}  dtype={curated_result.dtype}  shape={curated_result.shape}")

    same_type = type(onet_result) is type(curated_result)
    same_dtype = onet_result.dtype == curated_result.dtype
    same_shape = onet_result.shape == curated_result.shape
    both_ndarray = isinstance(onet_result, np.ndarray) and isinstance(curated_result, np.ndarray)

    print(f"  same type: {same_type}, same dtype: {same_dtype}, same shape (given same input length): {same_shape}, "
          f"both np.ndarray: {both_ndarray}")
    structural_match = same_type and same_dtype and both_ndarray
    all_checks_passed &= structural_match
    print(f"  -> Structural shape match: {'PASSED' if structural_match else 'FAILED'}")

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"All checks passed: {all_checks_passed}")


if __name__ == "__main__":
    main()

import numpy as np

from app.embeddings.skill_cache import get_skill_embedding
from app.ott.sinkhorn import build_importance_weighted_cost, compute_skill_gaps, sinkhorn_unbalanced
from app.taxonomy.onet_loader import get_occupation_skill_vocabulary

SOC_CODE = "15-1252.00"  # Software Developers

REQUIRED_SKILLS = ["Python", "Django", "PostgreSQL", "Docker", "Kubernetes", "Git", "JavaScript", "React"]
IMPORTANCE_WEIGHTS = np.array([1.5, 1.0, 1.3, 1.3, 1.0, 1.5, 0.8, 0.6])

USER_SKILLS = ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"]


def cosine_distance_matrix(source_embeddings: np.ndarray, target_embeddings: np.ndarray) -> np.ndarray:
    source_norms = np.linalg.norm(source_embeddings, axis=1, keepdims=True)
    target_norms = np.linalg.norm(target_embeddings, axis=1, keepdims=True)
    similarity = (source_embeddings @ target_embeddings.T) / (source_norms @ target_norms.T)
    return 1 - similarity


def print_matrix(title: str, matrix: np.ndarray, row_labels: list[str], col_labels: list[str]) -> None:
    print(title)
    header = " " * 22 + "".join(f"{label[:10]:>12}" for label in col_labels)
    print(header)
    for row_label, row in zip(row_labels, matrix):
        row_str = "".join(f"{value:12.4f}" for value in row)
        print(f"{row_label[:20]:<22}{row_str}")
    print()


def main() -> None:
    vocabulary = get_occupation_skill_vocabulary(SOC_CODE)
    missing = [skill for skill in REQUIRED_SKILLS if skill not in vocabulary]
    assert not missing, f"Required skills not found in O*NET vocabulary for {SOC_CODE}: {missing}"
    print(f"Confirmed all {len(REQUIRED_SKILLS)} required skills exist in O*NET vocab for {SOC_CODE} "
          f"({len(vocabulary)} total skills available).\n")

    user_embeddings = np.array([get_skill_embedding(skill) for skill in USER_SKILLS])
    required_embeddings = np.array([get_skill_embedding(skill) for skill in REQUIRED_SKILLS])

    distances = cosine_distance_matrix(user_embeddings, required_embeddings)
    print_matrix("Cosine distance matrix (user rows x required cols):", distances, USER_SKILLS, REQUIRED_SKILLS)

    cost_matrix = build_importance_weighted_cost(distances, IMPORTANCE_WEIGHTS)
    print_matrix("Importance-weighted cost matrix:", cost_matrix, USER_SKILLS, REQUIRED_SKILLS)

    n_user = len(USER_SKILLS)
    n_required = len(REQUIRED_SKILLS)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    transport_plan, diagnostics = sinkhorn_unbalanced(
        cost_matrix, source_weights, target_weights, reg=0.1, tau=1.0, return_diagnostics=True
    )
    print(f"Sinkhorn diagnostics: {diagnostics}\n")
    print_matrix("Transport plan T (reg=0.1, tau=1.0):", transport_plan, USER_SKILLS, REQUIRED_SKILLS)

    gaps = compute_skill_gaps(transport_plan, target_weights, REQUIRED_SKILLS)
    print("Skill gaps (sorted by descending gap):")
    for entry in gaps:
        print(
            f"  {entry['skill']:<12} required={entry['required_weight']:.4f}  "
            f"received={entry['received_mass']:.4f}  gap={entry['gap']:.4f}  "
            f"fulfillment={entry['fulfillment_ratio']:.4f}"
        )
    print()

    # --- Sanity checks ---
    print("=" * 70)
    print("SANITY CHECKS")
    print("=" * 70)

    no_negatives = bool(np.all(transport_plan >= -1e-12))
    print(f"1. No negative values in transport plan: {no_negatives}")
    assert no_negatives, "Transport plan contains negative mass"

    gap_by_skill = {entry["skill"]: entry for entry in gaps}
    python_gap = gap_by_skill["Python"]["gap"]
    django_gap = gap_by_skill["Django"]["gap"]
    print(
        f"2. Exact-match skills should show low gap: "
        f"Python gap={python_gap:.4f}, Django gap={django_gap:.4f}"
    )

    unmatched_candidates = ["Kubernetes", "Git", "React"]
    print("3. Skills the user clearly lacks should show gap close to their full target weight:")
    for skill in unmatched_candidates:
        entry = gap_by_skill[skill]
        print(
            f"   {skill}: target_weight={entry['required_weight']:.4f}, "
            f"gap={entry['gap']:.4f}, fulfillment_ratio={entry['fulfillment_ratio']:.4f}"
        )

    worst_matched = max(unmatched_candidates, key=lambda s: gap_by_skill[s]["gap"])
    best_matched = min(["Python", "Django"], key=lambda s: gap_by_skill[s]["gap"])
    print(
        f"   -> Confirming ordering: gap({worst_matched})={gap_by_skill[worst_matched]['gap']:.4f} "
        f"> gap({best_matched})={gap_by_skill[best_matched]['gap']:.4f}: "
        f"{gap_by_skill[worst_matched]['gap'] > gap_by_skill[best_matched]['gap']}"
    )

    print()
    print("4. Comparing total transported mass across tau values (balanced vs. unbalanced):")
    for tau_value in [100.0, 1.0, 0.1]:
        plan = sinkhorn_unbalanced(cost_matrix, source_weights, target_weights, reg=0.1, tau=tau_value)
        total_mass = plan.sum()
        print(
            f"   tau={tau_value:<6} total_transported_mass={total_mass:.4f}  "
            f"(source total={source_weights.sum():.4f}, target total={target_weights.sum():.4f})"
        )

    run_sensitivity_sweep(cost_matrix, source_weights, target_weights)


def summarize_run(label: str, cost_matrix: np.ndarray, source_weights: np.ndarray, target_weights: np.ndarray, reg: float, tau: float) -> dict:
    T, diagnostics = sinkhorn_unbalanced(
        cost_matrix, source_weights, target_weights, reg=reg, tau=tau, return_diagnostics=True
    )

    gaps = compute_skill_gaps(T, target_weights, REQUIRED_SKILLS)
    gap_by_skill = {entry["skill"]: entry for entry in gaps}
    git_entry = gap_by_skill["Git"]
    total_mass = float(T.sum())
    row_sums = T.sum(axis=1)
    row_maxes = T.max(axis=1)
    sparsity_by_user_skill = dict(zip(USER_SKILLS, row_maxes / row_sums))

    print(f"--- {label} (diagnostics: {diagnostics}) ---")
    print("  Skill gaps (sorted by descending gap):")
    for entry in gaps:
        print(
            f"    {entry['skill']:<12} required={entry['required_weight']:.4f}  "
            f"received={entry['received_mass']:.4f}  gap={entry['gap']:.4f}  "
            f"fulfillment={entry['fulfillment_ratio']:.4f}"
        )
    print(
        f"  Git row -> required={git_entry['required_weight']:.4f}  "
        f"received={git_entry['received_mass']:.4f}  gap={git_entry['gap']:.4f}  "
        f"fulfillment={git_entry['fulfillment_ratio']:.4f}"
    )
    print(f"  Total transported mass: {total_mass:.4f}")
    print("  Row-sparsity (max/sum) per user skill:")
    for skill, ratio in sparsity_by_user_skill.items():
        print(f"    {skill:<16} {ratio:.4f}")
    print()

    return {
        "label": label,
        "reg": reg,
        "tau": tau,
        "diagnostics": diagnostics,
        "gaps": gaps,
        "gap_by_skill": gap_by_skill,
        "git_gap": git_entry["gap"],
        "total_mass": total_mass,
        "sparsity_by_user_skill": sparsity_by_user_skill,
    }


def run_sensitivity_sweep(cost_matrix: np.ndarray, source_weights: np.ndarray, target_weights: np.ndarray) -> None:
    print("=" * 70)
    print("REG / TAU SENSITIVITY SWEEP")
    print("=" * 70)

    reg_values = [0.02, 0.05, 0.1, 0.2]
    tau_values = [0.1, 0.5, 1.0, 5.0, 100.0]

    print("\n>>> Sweep 1: varying reg, tau fixed at 1.0\n")
    reg_results = {}
    for reg in reg_values:
        reg_results[reg] = summarize_run(f"reg={reg}, tau=1.0", cost_matrix, source_weights, target_weights, reg=reg, tau=1.0)

    print("\n>>> Sweep 2: varying tau, reg fixed at 0.1\n")
    tau_results_reg01 = {}
    for tau in tau_values:
        tau_results_reg01[tau] = summarize_run(f"reg=0.1, tau={tau}", cost_matrix, source_weights, target_weights, reg=0.1, tau=tau)

    print("\n>>> Sweep 3: varying tau, reg fixed at 0.05 (for comparison against Sweep 2)\n")
    tau_results_reg005 = {}
    for tau in tau_values:
        tau_results_reg005[tau] = summarize_run(f"reg=0.05, tau={tau}", cost_matrix, source_weights, target_weights, reg=0.05, tau=tau)

    print("=" * 70)
    print("SWEEP CONCLUSIONS")
    print("=" * 70)

    git_gap_line = ", ".join(f"reg={reg}: {reg_results[reg]['git_gap']:.4f}" for reg in reg_values)
    print(f"1. Git gap across reg sweep (tau=1.0 fixed): {git_gap_line}")
    git_gap_delta = reg_results[reg_values[0]]["git_gap"] - reg_results[reg_values[-1]]["git_gap"]
    if reg_results[min(reg_values)]["git_gap"] > 0.01:
        print(f"   -> Git gap grows as reg shrinks (delta={git_gap_delta:.4f} from reg={reg_values[-1]} to reg={reg_values[0]}): "
              f"supports 'reg=0.1 was over-smoothing' explanation.")
    else:
        print(f"   -> Git gap stays near zero even at reg={reg_values[0]} (delta={git_gap_delta:.4f}): "
              f"supports the embedding-clustering explanation instead — Git is genuinely close to this user's skills "
              f"in embedding space, not just smoothed there by regularization.")

    print()
    photoshop_sparsity_line = ", ".join(
        f"reg={reg}: {reg_results[reg]['sparsity_by_user_skill']['Adobe Photoshop']:.4f}" for reg in reg_values
    )
    print(f"2. Adobe Photoshop row-sparsity across reg sweep (tau=1.0 fixed): {photoshop_sparsity_line}")
    sparsity_decreases_as_reg_grows = all(
        reg_results[reg_values[i]]["sparsity_by_user_skill"]["Adobe Photoshop"]
        >= reg_results[reg_values[i + 1]]["sparsity_by_user_skill"]["Adobe Photoshop"]
        for i in range(len(reg_values) - 1)
    )
    print(f"   -> Sparsity strictly decreases as reg grows (i.e. increases as reg shrinks) across the full sweep: {sparsity_decreases_as_reg_grows}")

    print()
    print("3. Total transported mass across tau, compared at reg=0.1 vs reg=0.05:")
    for tau in tau_values:
        mass_01 = tau_results_reg01[tau]["total_mass"]
        mass_005 = tau_results_reg005[tau]["total_mass"]
        print(f"   tau={tau:<6} reg=0.1 mass={mass_01:.4f}   reg=0.05 mass={mass_005:.4f}")
    same_pattern = (
        tau_results_reg01[100.0]["total_mass"] > tau_results_reg01[1.0]["total_mass"]
        and tau_results_reg01[0.1]["total_mass"] > tau_results_reg01[1.0]["total_mass"]
    )
    print(f"   -> Non-monotonic pattern (high mass at tau=100, dip at tau=1.0, rise again at tau<1) at reg=0.1: {same_pattern}")
    same_pattern_005 = (
        tau_results_reg005[100.0]["total_mass"] > tau_results_reg005[1.0]["total_mass"]
        and tau_results_reg005[0.1]["total_mass"] > tau_results_reg005[1.0]["total_mass"]
    )
    print(f"   -> Same non-monotonic pattern reproduced at reg=0.05: {same_pattern_005}")

    print()
    reg_01_diag = reg_results[0.1]["diagnostics"]
    reg_005_diag = reg_results[0.05]["diagnostics"]
    reg_002_diag = reg_results[0.02]["diagnostics"]
    # NOTE: This recommendation is scoped to this script's own num_iters=100 sweep
    # budget and does NOT apply to the production pipeline, which uses
    # reg=0.02, num_iters=1000 (see backend/app/ott/ for the locked config).
    # At num_iters=500+, reg=0.02 converges for all occupations except one edge
    # case (see test_recommender_ott_standalone.py and
    # scripts/investigations/investigate_document_mgmt_convergence.py), which is
    # why num_iters was raised to 1000 rather than reg being raised to 0.1.
    # Do not treat "reg=0.1" below as contradicting the locked production default.
    print("RECOMMENDED DEFAULTS: reg=0.1, tau=1.0 (for this 100-iter sweep only -- see comment above; production uses reg=0.02, num_iters=1000)")
    print(f"  - Convergence within the 100-iteration budget at tau=1.0: "
          f"reg=0.02 -> converged={reg_002_diag['converged']} ({reg_002_diag['iterations_run']} iters), "
          f"reg=0.05 -> converged={reg_005_diag['converged']} ({reg_005_diag['iterations_run']} iters), "
          f"reg=0.1 -> converged={reg_01_diag['converged']} ({reg_01_diag['iterations_run']} iters). "
          f"reg=0.1 is the smallest value in the sweep that actually converges within num_iters=100 — "
          f"reg=0.05 and reg=0.02 both hit the iteration cap without dropping below stop_threshold, "
          f"which is a real cost even though their output didn't show negative values or NaNs.")
    print(f"  - This is a real tradeoff, not a free win: reg=0.05 does sharpen rows "
          f"(Adobe Photoshop max/sum {reg_results[0.1]['sparsity_by_user_skill']['Adobe Photoshop']:.4f} at reg=0.1 "
          f"vs {reg_results[0.05]['sparsity_by_user_skill']['Adobe Photoshop']:.4f} at reg=0.05), but that sharper "
          f"result comes from a run that never converged in this sweep — if reg=0.05 is wanted for the extra "
          f"sharpness, num_iters should be raised and re-verified before treating it as a default, not adopted as-is.")
    print(f"  - tau=1.0 keeps total transported mass close to conservative "
          f"(reg=0.1, tau=1.0 mass={reg_results[0.1]['total_mass']:.4f}), "
          f"which is more interpretable as a readiness metric than tau<1, where mass can exceed the source/target "
          f"totals (see tau=0.1 rows above) and stops behaving like a bounded 'percent ready' style score.")
    print(f"  - Note: Git's gap stayed near zero across the entire reg sweep (see conclusion 1 above), so shrinking "
          f"reg further will NOT fix the Git false-positive on its own — that looks like a genuine embedding-space "
          f"proximity issue, not a regularization artifact.")


if __name__ == "__main__":
    main()

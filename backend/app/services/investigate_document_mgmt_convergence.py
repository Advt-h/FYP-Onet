import numpy as np

from app.embeddings.skill_cache import get_skill_embedding
from app.ott.sinkhorn import CLIP_MIN, build_importance_weighted_cost
from app.services.recommender import (
    _cosine_distance_matrix,
    get_required_skills_for_role,
    load_role_catalog,
    resolve_soc_code,
)
from app.taxonomy.onet_loader import get_importance_weights_for_skills

ROLE = "Document Management Specialists"
USER_SKILLS = ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"]
REG = 0.02
TAU = 1.0
STOP_THRESHOLD = 1e-6


def sinkhorn_with_trace(cost_matrix, source_weights, target_weights, reg, tau, num_iters, trace_every=100):
    a = source_weights
    b = target_weights

    K = np.clip(np.exp(-cost_matrix / reg), CLIP_MIN, None)
    u = np.ones_like(a, dtype=np.float64)
    v = np.ones_like(b, dtype=np.float64)
    exponent = tau / (tau + reg)

    converged = False
    iterations_run = 0
    trace = []

    for i in range(num_iters):
        u_prev = u

        Kv = np.clip(K @ v, CLIP_MIN, None)
        u = np.clip(a / Kv, CLIP_MIN, None) ** exponent

        Ktu = np.clip(K.T @ u, CLIP_MIN, None)
        v = np.clip(b / Ktu, CLIP_MIN, None) ** exponent

        iterations_run = i + 1
        max_diff = np.max(np.abs(u - u_prev))

        if iterations_run == 1 or iterations_run % trace_every == 0:
            trace.append((iterations_run, float(max_diff)))

        if max_diff < STOP_THRESHOLD:
            converged = True
            break

    T = u[:, None] * K * v[None, :]
    return T, {"iterations_run": iterations_run, "converged": converged}, trace


def main() -> None:
    print("=" * 70)
    print(f"STEP 1: {ROLE} — required skills + importance weights")
    print("=" * 70)

    soc_code = resolve_soc_code(ROLE)
    print(f"Resolved SOC code: {soc_code}")

    required_skills = get_required_skills_for_role(ROLE)
    importance_weights = get_importance_weights_for_skills(soc_code, required_skills)
    n_required = len(required_skills)
    print(f"Required skill count: {n_required}")

    all_counts = []
    for title in load_role_catalog():
        count = len(get_required_skills_for_role(title))
        all_counts.append((title, count))
    counts_only = [c for _, c in all_counts if c > 0]
    counts_only.sort()
    rank = sorted(all_counts, key=lambda x: x[1]).index((ROLE, n_required)) + 1
    print(
        f"Compared to all 38 occupations: min={min(counts_only)}, max={max(counts_only)}, "
        f"median={counts_only[len(counts_only) // 2]}, mean={sum(counts_only) / len(counts_only):.1f}"
    )
    print(f"{ROLE}'s required_skill_count={n_required} ranks {rank} of 38 (1=smallest)")
    print()

    print(f"Importance weights for {ROLE} ({n_required} values):")
    unique_weights, weight_counts = np.unique(importance_weights, return_counts=True)
    for w, c in zip(unique_weights, weight_counts):
        print(f"  weight={w:.4f}  count={c}")
    print(f"  min={importance_weights.min():.4f}  max={importance_weights.max():.4f}")
    has_zero = bool(np.any(importance_weights == 0))
    print(f"  Any zero weights: {has_zero}")
    print()

    print("=" * 70)
    print("STEP 2: cost matrix, near-duplicate check, weight outlier check")
    print("=" * 70)

    user_embeddings = np.array([get_skill_embedding(skill) for skill in USER_SKILLS])
    required_embeddings = np.array([get_skill_embedding(skill) for skill in required_skills])

    distances = _cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, importance_weights)
    print(f"Cost matrix shape: {cost_matrix.shape}")
    print(f"Cost matrix: min={cost_matrix.min():.4f}, max={cost_matrix.max():.4f}, mean={cost_matrix.mean():.4f}")
    print()

    required_pairwise_distances = _cosine_distance_matrix(required_embeddings, required_embeddings)
    near_duplicates = []
    for i in range(n_required):
        for j in range(i + 1, n_required):
            d = required_pairwise_distances[i, j]
            if d < 0.01:
                near_duplicates.append((required_skills[i], required_skills[j], float(d)))

    print(f"Required-skill pairs with cosine distance < 0.01 (near-duplicate embeddings): {len(near_duplicates)}")
    for skill_a, skill_b, d in near_duplicates[:30]:
        print(f"  {skill_a!r:<45} <-> {skill_b!r:<45} distance={d:.6f}")
    if len(near_duplicates) > 30:
        print(f"  ... and {len(near_duplicates) - 30} more")
    print()

    small_weight_threshold = 0.6
    small_weights = [
        (required_skills[i], float(importance_weights[i]))
        for i in range(n_required)
        if importance_weights[i] < small_weight_threshold
    ]
    print(f"Required skills with importance_weight < {small_weight_threshold}: {len(small_weights)}")
    for skill, w in small_weights[:20]:
        print(f"  {skill!r:<45} weight={w:.4f}")
    print()

    print("=" * 70)
    print(f"STEP 3: sinkhorn_unbalanced trace at reg={REG}, tau={TAU}, num_iters=2000")
    print("=" * 70)

    n_user = len(USER_SKILLS)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    transport_plan, diagnostics, trace = sinkhorn_with_trace(
        cost_matrix, source_weights, target_weights, reg=REG, tau=TAU, num_iters=2000, trace_every=100
    )

    print(f"Diagnostics at num_iters=2000: {diagnostics}")
    print()
    print("max|u - u_prev| every 100 iterations:")
    for iteration, max_diff in trace:
        print(f"  iteration={iteration:>5}  max|u - u_prev|={max_diff:.10f}")
    print()

    print("=" * 70)
    print("STEP 4: DIAGNOSIS")
    print("=" * 70)

    is_count_outlier = n_required <= counts_only[2] or n_required >= counts_only[-3]
    has_near_dupes = len(near_duplicates) > 0
    has_extreme_weight = len(small_weights) > 0 or has_zero
    converged_with_more_iters = diagnostics["converged"]

    print(f"(a) Required-skill count outlier (n={n_required}, rank {rank}/38): {is_count_outlier}")
    print(f"(b) Near-duplicate required-skill embeddings (<0.01 cosine distance): {has_near_dupes} ({len(near_duplicates)} pairs)")
    print(f"(c) Extreme/zero importance_weight present: {has_extreme_weight}")
    print(f"(d) Converges given more iterations (2000): {converged_with_more_iters}"
          + (f", at iteration {diagnostics['iterations_run']}" if converged_with_more_iters else " — still not converged"))
    print()

    if converged_with_more_iters and not has_near_dupes and not has_extreme_weight and not is_count_outlier:
        print(
            "DIAGNOSIS: (d) genuine slow convergence needing more iterations. Nothing structurally "
            "unusual about this occupation's required-skill count, embeddings, or importance weights — "
            "it just needs a larger iteration budget than 500 at reg=0.02, not a data or numerical-stability issue."
        )
    elif has_near_dupes:
        print(
            "DIAGNOSIS: (b) near-duplicate required-skill embeddings are present, which can make K's "
            "columns nearly linearly dependent and slow Sinkhorn's convergence."
        )
    elif has_extreme_weight:
        print(
            "DIAGNOSIS: (c) an extreme/near-zero importance_weight is present, inflating cost for that "
            "column and likely destabilizing convergence."
        )
    elif is_count_outlier:
        print(
            f"DIAGNOSIS: (a) required-skill count ({n_required}) is an outlier among the 38 occupations "
            f"(rank {rank}/38), which plausibly affects convergence behavior."
        )
    else:
        print(
            "DIAGNOSIS: (e) none of (a)-(c) explain it cleanly and it did not converge even at 2000 "
            "iterations — needs further investigation beyond what was checked here."
        )


if __name__ == "__main__":
    main()

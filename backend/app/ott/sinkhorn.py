import numpy as np

CLIP_MIN = 1e-300


def sinkhorn_unbalanced(
    cost_matrix: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    reg: float = 0.1,
    tau: float = 1.0,
    num_iters: int = 100,
    stop_threshold: float = 1e-6,
    return_diagnostics: bool = False,
):
    a = source_weights
    b = target_weights

    K = np.clip(np.exp(-cost_matrix / reg), CLIP_MIN, None)
    u = np.ones_like(a, dtype=np.float64)
    v = np.ones_like(b, dtype=np.float64)

    # Generalized Sinkhorn exponent for KL-penalized marginals (Chizat et al.);
    # tau -> inf recovers balanced OT (exponent -> 1), tau -> 0 lets marginals
    # drift freely (exponent -> 0).
    exponent = tau / (tau + reg)

    converged = False
    iterations_run = 0

    for i in range(num_iters):
        u_prev = u

        Kv = np.clip(K @ v, CLIP_MIN, None)
        u = np.clip(a / Kv, CLIP_MIN, None) ** exponent

        Ktu = np.clip(K.T @ u, CLIP_MIN, None)
        v = np.clip(b / Ktu, CLIP_MIN, None) ** exponent

        iterations_run = i + 1

        if np.max(np.abs(u - u_prev)) < stop_threshold:
            converged = True
            break

    T = u[:, None] * K * v[None, :]

    if return_diagnostics:
        return T, {"iterations_run": iterations_run, "converged": converged}
    return T


def build_importance_weighted_cost(
    embedding_distances: np.ndarray,
    importance_weights: np.ndarray,
) -> np.ndarray:
    if np.any(importance_weights == 0):
        raise ValueError("importance_weights must not contain zeros (would create infinite cost)")

    return embedding_distances / importance_weights[None, :]


def compute_skill_gaps(
    transport_plan: np.ndarray,
    target_weights: np.ndarray,
    required_skill_names: list[str],
) -> list[dict]:
    received_mass = transport_plan.sum(axis=0)

    gaps = []
    for j, skill in enumerate(required_skill_names):
        required_weight = float(target_weights[j])
        mass = float(received_mass[j])
        gap = max(0.0, required_weight - mass)
        fulfillment_ratio = mass / required_weight if required_weight > 0 else 1.0

        gaps.append(
            {
                "skill": skill,
                "required_weight": required_weight,
                "received_mass": mass,
                "gap": gap,
                "fulfillment_ratio": fulfillment_ratio,
            }
        )

    gaps.sort(key=lambda g: g["gap"], reverse=True)
    return gaps

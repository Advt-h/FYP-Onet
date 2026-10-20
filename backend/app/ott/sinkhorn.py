import numpy as np

CLIP_MIN = 1e-300


def sinkhorn_unbalanced(
    cost_matrix: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    reg: float = 0.1,
    tau: float = 1.0,
    num_iters: int = 100,
    stop_threshold: float = 1e-8,
    return_diagnostics: bool = False,
):
    """stop_threshold is a RELATIVE tolerance on the scaling vector u, not an
    absolute one.

    The distinction matters because u is unnormalised: its magnitude depends
    on the cost matrix and on reg, and at the production reg=0.02 it routinely
    reaches ~1e5. The previous test -- max|u - u_prev| < 1e-6, an absolute
    difference against a fixed constant -- therefore meant a ~1e-11 relative
    tolerance on those problems, and a far looser one on problems where u
    stayed small. Same nominal setting, two orders of magnitude apart in what
    it actually demanded.

    Measured across all 41 catalog roles with required skills (reg=0.02,
    tau=1.0, cap 1000), against a 20k-iteration reference solve:

        criterion                 mean iters   max |readiness error|
        absolute      1e-6 (old)        637                  3.3e-12
        relative      1e-6              304                  3.7e-07
        relative      1e-8 (current)    420                  3.7e-09

    The old rule was converging roughly three orders tighter than anything
    downstream can use, and paying ~1.5x the iterations for it. 1e-8 was
    chosen over 1e-6 deliberately: readiness is reported to three decimals as
    a percentage (1e-5 in score units), and 1e-9 keeps four orders of margin
    under that, where 1e-6 would leave only about one and a half. All 41 roles
    still converge inside num_iters at this setting.

    diagnostics carries the achieved residual so a convergence claim can be
    checked rather than assumed.
    """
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
    residual = float("inf")

    for i in range(num_iters):
        u_prev = u

        Kv = np.clip(K @ v, CLIP_MIN, None)
        u = np.clip(a / Kv, CLIP_MIN, None) ** exponent

        Ktu = np.clip(K.T @ u, CLIP_MIN, None)
        v = np.clip(b / Ktu, CLIP_MIN, None) ** exponent

        iterations_run = i + 1

        # Elementwise relative change, so the test means the same thing
        # whatever scale u happens to sit at. Taken per entry rather than
        # against max|u| so that a small entry still has to settle -- on this
        # catalog the two agree exactly, and the per-entry form is the
        # stricter guarantee of the two.
        residual = float(np.max(np.abs(u - u_prev) / np.maximum(np.abs(u), CLIP_MIN)))
        if residual < stop_threshold:
            converged = True
            break

    T = u[:, None] * K * v[None, :]

    if return_diagnostics:
        return T, {
            "iterations_run": iterations_run,
            "converged": converged,
            "final_residual": residual,
        }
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

"""Did switching the Sinkhorn stopping rule move any number that matters?

Answers that directly instead of diffing golden baselines, which only works if
you happened to save the old ones. Runs the full catalog twice in one process
-- once with the OLD absolute stopping test, once with the current relative
one -- against the same skills and the same real CareerBERT embeddings, and
reports the difference.

    cd backend
    set PYTHONHASHSEED=0 && python scripts/investigations/verify_stop_criterion_change.py

Expect: max readiness delta around 1e-9, no role moving more than 1e-6, and an
identical ranking order. Readiness is reported to three decimals as a
percentage (1e-5 in score units), so a delta four orders below that is
invisible in every number the paper or the UI shows.

If this prints FAIL, the stopping-rule change is not output-neutral on your
data and should be reverted and re-examined -- do not re-baseline over it.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import app.ott.transport as transport  # noqa: E402
from app.services.recommender import evaluate_roles_ott, load_role_catalog  # noqa: E402

USER_SKILLS = ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"]
REG, TAU, NUM_ITERS = 0.02, 1.0, 1000

# What counts as "no practical change": readiness is shown to 3 decimal places
# as a percentage, i.e. 1e-5 in score units. Anything below 1e-6 cannot reach
# a displayed digit.
REPORTABLE_PRECISION = 1e-6

CLIP_MIN = 1e-300


def old_sinkhorn_unbalanced(
    cost_matrix, source_weights, target_weights,
    reg=0.1, tau=1.0, num_iters=100, stop_threshold=1e-6, return_diagnostics=False,
):
    """app/ott/sinkhorn.py exactly as it was before the change: an ABSOLUTE
    tolerance on u. Kept here, not in the shipping module, so the comparison
    is reproducible without a git checkout."""
    a, b = source_weights, target_weights
    K = np.clip(np.exp(-cost_matrix / reg), CLIP_MIN, None)
    u = np.ones_like(a, dtype=np.float64)
    v = np.ones_like(b, dtype=np.float64)
    exponent = tau / (tau + reg)
    converged, iterations_run = False, 0

    for i in range(num_iters):
        u_prev = u
        u = np.clip(a / np.clip(K @ v, CLIP_MIN, None), CLIP_MIN, None) ** exponent
        v = np.clip(b / np.clip(K.T @ u, CLIP_MIN, None), CLIP_MIN, None) ** exponent
        iterations_run = i + 1
        if np.max(np.abs(u - u_prev)) < stop_threshold:
            converged = True
            break

    T = u[:, None] * K * v[None, :]
    if return_diagnostics:
        return T, {"iterations_run": iterations_run, "converged": converged, "final_residual": float("nan")}
    return T


def run_catalog(sinkhorn_impl) -> dict:
    original = transport.sinkhorn_unbalanced
    transport.sinkhorn_unbalanced = sinkhorn_impl
    try:
        results = evaluate_roles_ott(USER_SKILLS, reg=REG, tau=TAU, num_iters=NUM_ITERS)
    finally:
        transport.sinkhorn_unbalanced = original
    return {entry["role"]: entry for entry in results}


def main() -> int:
    print(f"catalog: {len(load_role_catalog())} roles")
    print(f"profile: {USER_SKILLS}")
    print(f"params : reg={REG} tau={TAU} num_iters={NUM_ITERS}\n")

    print("running with the OLD absolute stopping test...")
    old = run_catalog(old_sinkhorn_unbalanced)
    print("running with the CURRENT relative stopping test...")
    new = run_catalog(transport.sinkhorn_unbalanced)

    deltas = {role: abs(old[role]["readiness_score"] - new[role]["readiness_score"]) for role in old}
    worst_role = max(deltas, key=deltas.get)

    order_old = [r for r, _ in sorted(old.items(), key=lambda kv: -kv[1]["readiness_score"])]
    order_new = [r for r, _ in sorted(new.items(), key=lambda kv: -kv[1]["readiness_score"])]

    old_iters = sum(e["transport_diagnostics"]["iterations_run"] for e in old.values())
    new_iters = sum(e["transport_diagnostics"]["iterations_run"] for e in new.values())

    over = {r: d for r, d in deltas.items() if d > REPORTABLE_PRECISION}

    print()
    print(f"  max |readiness delta|     {deltas[worst_role]:.3e}   (worst role: {worst_role})")
    print(f"  roles moving > {REPORTABLE_PRECISION:.0e}       {len(over)}")
    print(f"  ranking order identical   {order_old == order_new}")
    print(f"  total iterations          {old_iters} -> {new_iters}  ({old_iters / max(new_iters, 1):.2f}x fewer)")

    if over:
        print("\n  roles above the reportable-precision bar:")
        for role, delta in sorted(over.items(), key=lambda kv: -kv[1]):
            print(f"    {role:<45} {delta:.3e}")

    ok = not over and order_old == order_new
    print("\nRESULT:", "PASS -- no displayed number changes" if ok else "FAIL -- see above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

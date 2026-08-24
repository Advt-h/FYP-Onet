"""Regenerates the Sinkhorn convergence plot for Document Management
Specialists (SOC 15-1299.03) directly from the project's real scoring
pipeline, rather than from hardcoded trace values.

Reuses the exact same setup and sinkhorn_with_trace() logic as
scripts/investigations/investigate_document_mgmt_convergence.py, with two
differences: trace_every=1 (captures every iteration, for a smooth plotted
curve rather than the every-100 console printout) and a matplotlib figure
in place of the printed trace table.

Run from backend/ with PYTHONPATH=. :
    python scripts/investigations/generate_convergence_plot.py
Produces convergence_plot.png in the same directory as this script.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.embeddings.skill_cache import get_skill_embedding
from app.ott.sinkhorn import CLIP_MIN, build_importance_weighted_cost
from app.services.recommender import (
    _cosine_distance_matrix,
    get_required_skills_for_role,
    resolve_soc_code,
)
from app.taxonomy.onet_loader import get_importance_weights_for_skills

ROLE = "Document Management Specialists"
USER_SKILLS = ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"]
REG = 0.02
TAU = 1.0
STOP_THRESHOLD = 1e-6
MAX_ITERS = 700  # comfortably past the previously observed convergence at iteration 501


def sinkhorn_with_trace(cost_matrix, source_weights, target_weights, reg, tau, num_iters, trace_every=1):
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

    return {"iterations_run": iterations_run, "converged": converged}, trace


def main() -> None:
    print(f"Resolving {ROLE!r} skills and weights...")
    soc_code = resolve_soc_code(ROLE)
    required_skills = get_required_skills_for_role(ROLE)
    importance_weights = get_importance_weights_for_skills(soc_code, required_skills)
    print(f"  soc_code={soc_code}  n_required={len(required_skills)}")

    print("Computing cost matrix from live CareerBERT embeddings...")
    user_embeddings = np.array([get_skill_embedding(skill) for skill in USER_SKILLS])
    required_embeddings = np.array([get_skill_embedding(skill) for skill in required_skills])
    distances = _cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, importance_weights)
    print(f"  cost matrix shape: {cost_matrix.shape}")

    n_user = len(USER_SKILLS)
    n_required = len(required_skills)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    print(f"Running Sinkhorn with reg={REG}, tau={TAU}, max_iters={MAX_ITERS}...")
    diagnostics, trace = sinkhorn_with_trace(
        cost_matrix, source_weights, target_weights, reg=REG, tau=TAU, num_iters=MAX_ITERS, trace_every=1
    )
    print(f"  diagnostics: {diagnostics}")

    iterations = [t[0] for t in trace]
    max_diffs = [t[1] for t in trace]
    converged_iteration = diagnostics["iterations_run"]

    plt.rcParams.update({
        "font.size": 11,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(iterations, max_diffs, color="#3b7dd8", linewidth=1.6, label=r"$\max_i|u_i - u_i^{\mathrm{prev}}|$")
    ax.axhline(STOP_THRESHOLD, color="#b23b3b", linestyle="--", linewidth=1.3, label=r"Convergence threshold ($10^{-6}$)")
    ax.axvline(converged_iteration, color="#6ba368", linestyle=":", linewidth=1.3, label=f"Converged at iteration {converged_iteration}")

    ax.set_yscale("log")
    ax.set_xlabel("Sinkhorn iteration")
    ax.set_ylabel(r"$\max_i|u_i - u_i^{\mathrm{prev}}|$ (log scale)")
    ax.set_title(f"Sinkhorn convergence trace\n{ROLE} (SOC {soc_code})", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, which="both", axis="y", alpha=0.2)

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "convergence_plot.png")
    fig.savefig(out_path, bbox_inches="tight")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()

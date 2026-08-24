"""Sinkhorn convergence plot for Document Management Specialists (SOC 15-1299.03),
built from the exact trace values reported by investigate_document_mgmt_convergence.py
(reg=0.02, tau=1.0), not synthetic or estimated data.

Run from anywhere with matplotlib installed:
    python make_convergence_plot.py
Produces convergence_plot.png in the same directory as this script.
"""

import matplotlib.pyplot as plt
import os

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Exact trace reported: max|u - u_prev| every 100 iterations, plus the
# converged value at iteration 501 (STOP_THRESHOLD = 1e-6).
iterations = [1, 100, 200, 300, 400, 500]
max_diff = [187708.5956947751, 8.0130763388, 0.1464156998, 0.0027874492, 0.0000531087, 0.0000010119]
converged_iteration = 501
threshold = 1e-6

fig, ax = plt.subplots(figsize=(6, 4.2))

ax.plot(iterations, max_diff, marker="o", color="#3b7dd8", linewidth=1.8, markersize=6, label=r"$\max_i|u_i - u_i^{\mathrm{prev}}|$")
ax.axhline(threshold, color="#b23b3b", linestyle="--", linewidth=1.3, label=r"Convergence threshold ($10^{-6}$)")
ax.axvline(converged_iteration, color="#6ba368", linestyle=":", linewidth=1.3, label=f"Converged at iteration {converged_iteration}")

ax.set_yscale("log")
ax.set_xlabel("Sinkhorn iteration")
ax.set_ylabel(r"$\max_i|u_i - u_i^{\mathrm{prev}}|$ (log scale)")
ax.set_title("Sinkhorn convergence trace\nDocument Management Specialists (SOC 15-1299.03)", fontsize=11.5)
ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, which="both", axis="y", alpha=0.2)

fig.tight_layout()
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "convergence_plot.png")
fig.savefig(out_path, bbox_inches="tight")
print(f"saved {out_path}")

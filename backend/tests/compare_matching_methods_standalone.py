"""Head-to-head comparison of three skill-to-role matching methods, for the
paper's Results section: (1) F1 / keyword-dictionary matching, (2) cosine
similarity between mean-pooled skill embeddings ("cosine-centroid"), and
(3) the project's unbalanced, importance-weighted Sinkhorn-Knopp OTT scorer.

Follows this repo's plain-script convention (see
backend/tests/test_recommender_ott_standalone.py): no test framework, no
raised assertions, module-level constants, a main() under
`if __name__ == "__main__":`, plain print()-based reporting. Run directly
from `backend/`:

    python tests/compare_matching_methods_standalone.py

Fair-comparison note: by default this script applies the F1 baseline's
load_allowed_skills() normalize-and-intersect filter to BOTH the F1 and the
OTT required_skills lists before scoring (FAIR_COMPARISON = True below).
Without this, OTT and F1 score against different skill universes -- see the
"skill universe divergence" investigation this script's outputs were built
to close. Set FAIR_COMPARISON = False to instead reproduce each method's
*actual* production behavior (OTT unfiltered, F1 filtered) if you want to
report the raw divergence itself as a separate, disclosed footnote.

Excludes SOC 15-1299.00 (Computer Occupations, All Other) automatically --
it has zero required skills in O*NET and both scorers degenerate to a
trivial 0.0 for every profile, which is not a meaningful data point for
either method.
"""

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # headless-safe backend, no display required
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from app.embeddings.skill_cache import get_skill_embedding
from app.ott.role_fit import score_skills_against_role
from app.services.recommender import (
    EXCLUDED_SOC_CODES,
    get_required_skills_for_role,
    get_role_skills_and_weights,
    load_role_catalog,
    resolve_soc_code,
)
from app.taxonomy.curated_roles import is_curated_role
from research.f1_baseline import calculate_match_score, load_allowed_skills, normalize_skill

# ---------------------------------------------------------------------------
# Config -- edit these to change what the script scores
# ---------------------------------------------------------------------------

# Multiple named profiles with deliberately different skill compositions.
# Testing several profiles (not just one) against the same 29 roles lets us
# separate two different questions that a single profile conflates:
#   (1) does a method's score vary sensibly across ROLES for one person?
#   (2) does a method's score vary sensibly across PEOPLE for one role?
# A method could pass (1) while silently failing (2) -- e.g. if the scores
# it produces for very different skill sets end up clustered together, that
# would mean it isn't actually differentiating between candidates, only
# between roles. "general_tech" is the original fixture (reused verbatim
# from investigate_document_mgmt_convergence.py so existing convergence
# findings for it still apply); "design_heavy" and "data_science_heavy" are
# new, deliberately non-overlapping profiles added to test (2).
PROFILES: dict[str, list[str]] = {
    "general_tech": ["Python", "Django", "Postgres", "Excel", "Adobe Photoshop"],
    "design_heavy": [
        "Adobe Photoshop", "Adobe Illustrator", "Adobe InDesign", "Figma", "Sketch",
    ],
    "data_science_heavy": [
        "Python", "R", "TensorFlow", "PyTorch", "SQL", "Tableau", "Pandas",
    ],
}

# kept for backward compatibility with any code below that still expects a
# single default profile (e.g. the transport-heatmap export, which anchors
# on one profile at a time -- see HEATMAP_PROFILE below).
USER_SKILLS = PROFILES["general_tech"]

# reused from the existing convergence-investigation fixture (see
# scripts/investigations/investigate_document_mgmt_convergence.py) so the
# same (profile, role) pair anchors the score table, the worked partial-
# credit example, and the transport heatmap figure.
HEATMAP_ROLE = "Document Management Specialists"
HEATMAP_PROFILE = "general_tech"  # which entry in PROFILES the heatmap uses

# O*NET-only SOC prefix used to build the 30-role catalog (matches
# app/services/recommender.py's ONET_ROLE_SOC_PREFIX). Curated non-O*NET
# roles are excluded from this comparison since they have no O*NET-sourced
# importance weights to validate against.
ONET_SOC_PREFIX = "15-"

FAIR_COMPARISON = True  # see module docstring

REG = 0.02
TAU = 1.0
NUM_ITERS = 1000

OUTPUT_DIR = Path(__file__).resolve().parent / "comparison_output"
SCORES_CSV = OUTPUT_DIR / "method_comparison_scores.csv"
TRANSPORT_CSV = OUTPUT_DIR / "transport_plan_heatmap_role.csv"
FIGURES_DIR = OUTPUT_DIR / "figures"


# ---------------------------------------------------------------------------
# Role selection: the 30 O*NET roles, minus the confirmed-empty one
# ---------------------------------------------------------------------------


def get_onet_role_titles() -> list[str]:
    """All O*NET (non-curated) roles in the loaded catalog, minus the one
    role with zero required skills (SOC 15-1299.00), which both methods
    would score as a trivial 0.0 regardless of user profile."""
    # EXCLUDED_SOC_CODES is already applied inside load_role_catalog() at
    # catalog-load time, so this loop doesn't need to re-check SOC codes
    # against it -- it only needs to (a) skip curated non-O*NET roles and
    # (b) skip the one remaining zero-skill O*NET role (15-1299.00).
    _ = EXCLUDED_SOC_CODES  # imported for documentation/clarity only, unused directly here

    titles = []
    for title in load_role_catalog():
        if is_curated_role(title):
            continue
        soc_code = resolve_soc_code(title)
        if soc_code is None:
            continue
        if len(get_required_skills_for_role(title)) == 0:
            print(f"  excluding {title!r} ({soc_code}): 0 required skills")
            continue
        titles.append(title)
    return titles


# ---------------------------------------------------------------------------
# Cosine-centroid baseline
# ---------------------------------------------------------------------------


def cosine_centroid_score(user_skill_names: list[str], required_skills: list[str]) -> float:
    """Mean-pool embeddings on each side, then take a single cosine
    similarity between the two centroids. This is the "collapse a
    many-to-many problem into one scalar" baseline the paper argues OTT
    improves on -- deliberately the simplest possible embedding-distance
    approach, not a tuned or weighted variant."""
    if not user_skill_names or not required_skills:
        return 0.0

    user_vecs = np.array([get_skill_embedding(s) for s in user_skill_names])
    role_vecs = np.array([get_skill_embedding(s) for s in required_skills])

    user_centroid = user_vecs.mean(axis=0)
    role_centroid = role_vecs.mean(axis=0)

    denom = np.linalg.norm(user_centroid) * np.linalg.norm(role_centroid)
    if denom == 0:
        return 0.0

    similarity = float(np.dot(user_centroid, role_centroid) / denom)
    # report as a [0, 1]-ish "fit" score, matching the sign convention of
    # the other two methods (higher = better fit), not a raw distance
    return max(0.0, similarity)


# ---------------------------------------------------------------------------
# Fair-comparison filtering
# ---------------------------------------------------------------------------


def apply_fair_filter(required_skills: list[str]) -> list[str]:
    """Intersect required_skills with the F1 baseline's load_allowed_skills()
    vocabulary, the same normalize-and-intersect step build_recommendation()
    applies. Used to give F1 and OTT the same skill universe when
    FAIR_COMPARISON=True."""
    allowed = load_allowed_skills()
    return [s for s in required_skills if normalize_skill(s) in allowed]


# ---------------------------------------------------------------------------
# Per-role scoring
# ---------------------------------------------------------------------------


def score_role_all_methods(role: str, soc_code: str | None, profile_name: str, profile_skills: list[str]) -> dict[str, Any]:
    required_skills, importance_weights = get_role_skills_and_weights(role, soc_code)
    raw_required_count = len(required_skills)

    f1_required_skills = required_skills
    ott_required_skills = required_skills
    ott_importance_weights = importance_weights

    if FAIR_COMPARISON:
        filtered = apply_fair_filter(required_skills)
        filtered_set = set(filtered)
        keep_idx = [i for i, s in enumerate(required_skills) if s in filtered_set]

        f1_required_skills = filtered
        ott_required_skills = [required_skills[i] for i in keep_idx]
        if importance_weights is not None:
            ott_importance_weights = np.array([importance_weights[i] for i in keep_idx])

    normalized_user_skills = {
        normalize_skill(s) for s in profile_skills if normalize_skill(s)
    }
    f1_result = calculate_match_score(normalized_user_skills, f1_required_skills)

    cosine_score = cosine_centroid_score(profile_skills, ott_required_skills)

    ott_result = score_skills_against_role(
        role, ott_required_skills, ott_importance_weights, profile_skills, REG, TAU, NUM_ITERS
    )

    return {
        "profile": profile_name,
        "role": role,
        "soc_code": soc_code or "",
        "raw_required_skill_count": raw_required_count,
        "filtered_required_skill_count": len(ott_required_skills),
        "f1_score": f1_result["match_score"],
        "f1_precision": f1_result["precision"],
        "f1_recall": f1_result["recall"],
        "cosine_centroid_score": round(cosine_score, 4),
        "ott_readiness_score": ott_result["readiness_score"],
        "ott_uncapped_avg_fulfillment": ott_result["uncapped_avg_fulfillment"],
        "ott_converged": ott_result["transport_diagnostics"].get("converged"),
        "ott_iterations_run": ott_result["transport_diagnostics"].get("iterations_run"),
    }


# ---------------------------------------------------------------------------
# Transport plan export (for the heatmap figure)
# ---------------------------------------------------------------------------


def export_transport_plan(role: str, profile_name: str = HEATMAP_PROFILE) -> tuple[list[str], list[str], np.ndarray]:
    profile_skills = PROFILES[profile_name]

    soc_code = None if is_curated_role(role) else resolve_soc_code(role)
    required_skills, importance_weights = get_role_skills_and_weights(role, soc_code)

    if FAIR_COMPARISON:
        required_skills_filtered = apply_fair_filter(required_skills)
        filtered_set = set(required_skills_filtered)
        keep_idx = [i for i, s in enumerate(required_skills) if s in filtered_set]
        required_skills = [required_skills[i] for i in keep_idx]
        if importance_weights is not None:
            importance_weights = np.array([importance_weights[i] for i in keep_idx])

    user_embeddings = np.array([get_skill_embedding(s) for s in profile_skills])
    required_embeddings = np.array([get_skill_embedding(s) for s in required_skills])

    from app.ott.role_fit import _cosine_distance_matrix
    from app.ott.sinkhorn import build_importance_weighted_cost, sinkhorn_unbalanced

    weights = importance_weights if importance_weights is not None else np.ones(len(required_skills))
    distances = _cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, weights)

    n_user = len(profile_skills)
    n_required = len(required_skills)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    transport_plan, diagnostics = sinkhorn_unbalanced(
        cost_matrix, source_weights, target_weights, reg=REG, tau=TAU, num_iters=NUM_ITERS, return_diagnostics=True
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"transport_plan_heatmap_role_{profile_name}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_skill \\ required_skill"] + required_skills)
        for i, user_skill in enumerate(profile_skills):
            writer.writerow([user_skill] + [f"{transport_plan[i, j]:.6f}" for j in range(n_required)])

    print(f"  transport plan for {role!r} x profile {profile_name!r} ({n_user}x{n_required}) written to {out_path}")
    print(f"  diagnostics: {diagnostics}")

    return profile_skills, required_skills, transport_plan


# ---------------------------------------------------------------------------
# Figure generation -- builds directly from the in-memory `rows` list (the
# same data just scored and written to SCORES_CSV), not from a re-read of
# the CSV. Kept in this script rather than a separate plotting script so the
# figures are generated in the same run, from the same live scoring code,
# as everything else here -- no copy/paste or reconstruction step between
# scoring and plotting.
# ---------------------------------------------------------------------------

COLORS = {"f1_score": "#d94f4f", "cosine_centroid_score": "#e8a33d", "ott_readiness_score": "#3b7dd8"}


def generate_transport_heatmap(
    role: str, profile_name: str, profile_skills: list[str], required_skills: list[str], transport_plan: np.ndarray
) -> None:
    """Renders one profile's transport plan against one role as a heatmap:
    rows = user skills, columns = required skills, cell intensity = mass
    moved by the Sinkhorn solution. This is the figure that makes the
    "many-to-many partial-credit matching" argument visible rather than
    just argued in prose -- built directly from the same transport_plan
    array export_transport_plan() just computed, not re-parsed from its
    CSV output."""
    if not MATPLOTLIB_AVAILABLE:
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    n_required = len(required_skills)
    # required-skill axis gets long for large roles (e.g. 35 columns for
    # Document Management Specialists) -- scale figure width and label size
    # to the column count so labels stay legible rather than overlapping.
    fig_width = max(10, n_required * 0.32)
    fig_height = max(3.2, len(profile_skills) * 0.6 + 1.5)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(transport_plan, aspect="auto", cmap="viridis")

    ax.set_xticks(range(n_required))
    ax.set_xticklabels(required_skills, rotation=90, fontsize=7)
    ax.set_yticks(range(len(profile_skills)))
    ax.set_yticklabels(profile_skills, fontsize=10)

    ax.set_xlabel("Required skills (role)", fontsize=10)
    ax.set_ylabel("User skills (profile)", fontsize=10)
    ax.set_title(
        f"Transport plan: {profile_name!r} profile x {role!r}\n"
        f"(cell = mass moved by Sinkhorn solution; brighter = more mass transported)",
        fontsize=11,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Transported mass", fontsize=9)

    fig.tight_layout()
    out_path = FIGURES_DIR / f"fig5_transport_heatmap_{profile_name}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  heatmap for {profile_name!r} x {role!r} written to {out_path}")


def generate_figures(rows: list[dict], role_titles: list[str]) -> None:
    if not MATPLOTLIB_AVAILABLE:
        print("  matplotlib not installed -- skipping figure generation.")
        print("  install with: pip install matplotlib --break-system-packages")
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 11,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    gt_rows = sorted(
        [r for r in rows if r["profile"] == "general_tech"],
        key=lambda r: r["filtered_required_skill_count"],
    )
    sizes = np.array([r["filtered_required_skill_count"] for r in gt_rows], dtype=float)
    f1_vals = np.array([r["f1_score"] for r in gt_rows], dtype=float)
    ott_vals = np.array([r["ott_readiness_score"] for r in gt_rows], dtype=float)

    # --- Figure 1: length-sensitivity scatter (F1 vs OTT vs required-skill count) ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    xs = np.linspace(sizes.min(), sizes.max(), 50)

    ax = axes[0]
    ax.scatter(sizes, f1_vals, color=COLORS["f1_score"], s=45, alpha=0.85, edgecolor="white", linewidth=0.6)
    z = np.polyfit(sizes, f1_vals, 1)
    ax.plot(xs, np.poly1d(z)(xs), color=COLORS["f1_score"], linestyle="--", linewidth=1.5, alpha=0.7,
            label=f"trend: slope={z[0]:.5f}")
    ax.set_title("F1 score vs. required-skill count", fontsize=12)
    ax.set_xlabel("Required skill count (role size)")
    ax.set_ylabel("F1 match score")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.scatter(sizes, ott_vals, color=COLORS["ott_readiness_score"], s=45, alpha=0.85, edgecolor="white", linewidth=0.6)
    z2 = np.polyfit(sizes, ott_vals, 1)
    ax.plot(xs, np.poly1d(z2)(xs), color=COLORS["ott_readiness_score"], linestyle="--", linewidth=1.5, alpha=0.7,
            label=f"trend: slope={z2[0]:.5f}")
    ax.set_title("OTT readiness score vs. required-skill count", fontsize=12)
    ax.set_xlabel("Required skill count (role size)")
    ax.set_ylabel("OTT readiness score")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "F1 is highly sensitive to role size; OTT is far less sensitive\n"
        "(general_tech profile, live-scored O*NET roles; OTT may still show slight drift)",
        fontsize=11.5, y=1.05,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_length_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: short-vs-long skill-list bar comparison ---
    n_edge = min(5, len(gt_rows) // 2)
    shortest = gt_rows[:n_edge]
    longest = gt_rows[-n_edge:]

    groups = [
        f"Shortest {n_edge} roles\n(avg n={np.mean([r['filtered_required_skill_count'] for r in shortest]):.0f})",
        f"Longest {n_edge} roles\n(avg n={np.mean([r['filtered_required_skill_count'] for r in longest]):.0f})",
    ]
    f1_group_vals = [
        np.mean([r["f1_score"] for r in shortest]),
        np.mean([r["f1_score"] for r in longest]),
    ]
    ott_group_vals = [
        np.mean([r["ott_readiness_score"] for r in shortest]),
        np.mean([r["ott_readiness_score"] for r in longest]),
    ]

    fig, ax = plt.subplots(figsize=(7, 4.3))
    x = np.arange(len(groups))
    width = 0.32
    ax2 = ax.twinx()
    b1 = ax.bar(x - width / 2, f1_group_vals, width, color=COLORS["f1_score"], label="F1 (left axis)")
    b2 = ax2.bar(x + width / 2, ott_group_vals, width, color=COLORS["ott_readiness_score"], label="OTT (right axis)")

    ax.set_ylabel("F1 score", color=COLORS["f1_score"])
    ax2.set_ylabel("OTT readiness score", color=COLORS["ott_readiness_score"])
    ax.set_ylim(0, max(f1_group_vals) * 1.6)
    ax2.set_ylim(min(0.85, min(ott_group_vals) - 0.02), max(0.95, max(ott_group_vals) + 0.02))
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.tick_params(axis="y", labelcolor=COLORS["f1_score"])
    ax2.tick_params(axis="y", labelcolor=COLORS["ott_readiness_score"])
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)

    for rect, val in zip(b1, f1_group_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", fontsize=9, color=COLORS["f1_score"])
    for rect, val in zip(b2, ott_group_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.001, f"{val:.4f}", ha="center", fontsize=9, color=COLORS["ott_readiness_score"])

    ax.set_title("F1 drops on longer skill lists; OTT stays comparatively flat\n(general_tech profile, dual y-axis: note different scales)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_short_vs_long.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: cross-profile compression, concrete pair examples ---
    def find_row(profile: str, role: str) -> dict | None:
        for r in rows:
            if r["profile"] == profile and r["role"] == role:
                return r
        return None

    pair_specs = [
        ("design_heavy", "Database Administrators", "mismatched"),
        ("design_heavy", "Blockchain Engineers", "mismatched"),
        ("general_tech", "Software Developers", "matched"),
        ("data_science_heavy", "Data Scientists", "matched"),
    ]
    pair_labels = [
        "design_heavy\nx Database\nAdministrators",
        "design_heavy\nx Blockchain\nEngineers",
        "general_tech\nx Software\nDevelopers",
        "data_science_heavy\nx Data\nScientists",
    ]
    resolved_pairs = [(p, r, k, find_row(p, r)) for p, r, k in pair_specs]
    resolved_pairs = [(p, r, k, row) for p, r, k, row in resolved_pairs if row is not None]

    if len(resolved_pairs) == len(pair_specs):
        f1_pair_vals = [row["f1_score"] for _, _, _, row in resolved_pairs]
        ott_pair_vals = [row["ott_readiness_score"] for _, _, _, row in resolved_pairs]
        bar_colors = ["#b23b3b" if k == "mismatched" else "#3b7dd8" for _, _, k, _ in resolved_pairs]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))

        ax = axes[0]
        ax.bar(range(len(resolved_pairs)), f1_pair_vals, color=bar_colors)
        ax.set_xticks(range(len(resolved_pairs)))
        ax.set_xticklabels(pair_labels, fontsize=9)
        ax.set_ylabel("F1 score")
        ax.set_title("F1: clearly separates\nmismatched from matched pairs", fontsize=11)
        ax.set_ylim(0, max(f1_pair_vals) * 1.3 if max(f1_pair_vals) > 0 else 0.1)
        for i, v in enumerate(f1_pair_vals):
            ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

        ax = axes[1]
        ax.bar(range(len(resolved_pairs)), ott_pair_vals, color=bar_colors)
        ax.set_xticks(range(len(resolved_pairs)))
        ax.set_xticklabels(pair_labels, fontsize=9)
        ax.set_ylabel("OTT readiness score")
        ax.set_title("OTT: mismatched and matched pairs\nland in nearly the same band", fontsize=11)
        ax.set_ylim(0.85, 0.95)
        for i, v in enumerate(ott_pair_vals):
            ax.text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

        legend_elems = [Patch(facecolor="#b23b3b", label="Mismatched pair"), Patch(facecolor="#3b7dd8", label="Matched pair")]
        fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False, fontsize=10)
        fig.suptitle("Cross-profile compression: OTT is less decisive than F1 at rejecting poor fits", fontsize=12.5, y=1.14)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "fig3_cross_profile_compression.png", bbox_inches="tight")
        plt.close(fig)
    else:
        print("  fig3 skipped -- one or more example (profile, role) pairs not found in scored rows")

    # --- Figure 4: spread summary (across roles vs across profiles) ---
    def std(values: list[float]) -> float:
        return float(np.std(values))

    across_role_spread = {}
    across_profile_spread = {}
    for method, key in [("F1", "f1_score"), ("Cosine", "cosine_centroid_score"), ("OTT", "ott_readiness_score")]:
        by_profile = {}
        for r in rows:
            by_profile.setdefault(r["profile"], []).append(r[key])
        across_role_spread[method] = float(np.mean([std(v) for v in by_profile.values()]))

        by_role = {}
        for r in rows:
            by_role.setdefault(r["role"], []).append(r[key])
        by_role_std = [std(v) for v in by_role.values() if len(v) > 1]
        across_profile_spread[method] = float(np.mean(by_role_std)) if by_role_std else 0.0

    methods = ["F1", "Cosine", "OTT"]
    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.6))
    b1 = ax.bar(x - width / 2, [across_role_spread[m] for m in methods], width,
                label="Spread across roles\n(per fixed profile)", color="#6ba368")
    b2 = ax.bar(x + width / 2, [across_profile_spread[m] for m in methods], width,
                label="Spread across profiles\n(per fixed role)", color="#8b5fbf")

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Score spread (std dev)")
    ax.set_title(
        "Within each method: differentiates roles more than mismatched profiles\n"
        "(raw magnitudes not comparable across methods -- F1 and OTT live on different scales)",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    for rects in [b1, b2]:
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.0005, f"{h:.4f}", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_spread_summary.png", bbox_inches="tight")
    plt.close(fig)

    print(f"  4 figures written to {FIGURES_DIR}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 70)
    print("Method comparison: F1 vs cosine-centroid vs OTT")
    print(f"FAIR_COMPARISON={FAIR_COMPARISON}  reg={REG}  tau={TAU}  num_iters={NUM_ITERS}")
    print(f"Profiles: {list(PROFILES.keys())}")
    print("=" * 70)
    print()

    print("Resolving O*NET role catalog (excluding empty-skill roles)...")
    role_titles = get_onet_role_titles()
    print(f"Scoring {len(role_titles)} roles x {len(PROFILES)} profiles.\n")

    rows = []
    for profile_name, profile_skills in PROFILES.items():
        print(f"--- profile: {profile_name} ({', '.join(profile_skills)}) ---")
        for title in role_titles:
            soc_code = resolve_soc_code(title)
            try:
                row = score_role_all_methods(title, soc_code, profile_name, profile_skills)
            except Exception as exc:  # noqa: BLE001 -- diagnostic script, keep going
                print(f"  FAILED on {title!r}: {exc}")
                continue
            rows.append(row)
            print(
                f"  {title:<55} f1={row['f1_score']:.4f}  cosine={row['cosine_centroid_score']:.4f}  "
                f"ott={row['ott_readiness_score']:.4f}  (n_skills={row['filtered_required_skill_count']}, "
                f"converged={row['ott_converged']} @ {row['ott_iterations_run']} iters)"
            )
        print()

    if not rows:
        print("No roles scored -- nothing to write.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with SCORES_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Per-role-per-profile scores written to {SCORES_CSV}")

    def spread(values: list[float]) -> float:
        return float(np.std(values))

    print("\n" + "=" * 70)
    print("Spread across ROLES, per profile (does the method differentiate roles for one person?)")
    print("=" * 70)
    for profile_name in PROFILES:
        profile_rows = [r for r in rows if r["profile"] == profile_name]
        print(f"  {profile_name}:")
        print(f"    F1 spread:      {spread([r['f1_score'] for r in profile_rows]):.4f}")
        print(f"    Cosine spread:  {spread([r['cosine_centroid_score'] for r in profile_rows]):.4f}")
        print(f"    OTT spread:     {spread([r['ott_readiness_score'] for r in profile_rows]):.4f}")

    print("\n" + "=" * 70)
    print("Spread across PROFILES, per role (does the method differentiate people for one role?)")
    print("=" * 70)
    print("  (reporting mean +/- std across roles of the per-role cross-profile spread)")
    per_role_profile_spreads = {"f1_score": [], "cosine_centroid_score": [], "ott_readiness_score": []}
    for title in role_titles:
        role_rows = [r for r in rows if r["role"] == title]
        if len(role_rows) < 2:
            continue
        for key in per_role_profile_spreads:
            per_role_profile_spreads[key].append(spread([r[key] for r in role_rows]))
    for key, label in [
        ("f1_score", "F1"),
        ("cosine_centroid_score", "Cosine"),
        ("ott_readiness_score", "OTT"),
    ]:
        values = per_role_profile_spreads[key]
        if values:
            print(f"  {label} avg cross-profile spread per role: {float(np.mean(values)):.4f}")

    print("\n" + "=" * 70)
    print("Short-vs-long required-skill-list comparison (F1 inflation check, general_tech profile only)")
    print("=" * 70)
    baseline_rows = [r for r in rows if r["profile"] == "general_tech"]
    by_size = sorted(baseline_rows, key=lambda r: r["filtered_required_skill_count"])
    n_edge = min(5, len(by_size) // 2)
    shortest = by_size[:n_edge]
    longest = by_size[-n_edge:]

    def avg(key: str, subset: list[dict]) -> float:
        return float(np.mean([r[key] for r in subset])) if subset else 0.0

    print(f"  Shortest {n_edge} roles (avg n_skills={avg('filtered_required_skill_count', shortest):.1f}):")
    print(f"    F1 avg={avg('f1_score', shortest):.4f}  OTT avg={avg('ott_readiness_score', shortest):.4f}")
    print(f"  Longest {n_edge} roles (avg n_skills={avg('filtered_required_skill_count', longest):.1f}):")
    print(f"    F1 avg={avg('f1_score', longest):.4f}  OTT avg={avg('ott_readiness_score', longest):.4f}")

    print("\n" + "=" * 70)
    print(f"Transport plan export for heatmap figure: {HEATMAP_ROLE!r}")
    print("=" * 70)
    if HEATMAP_ROLE in role_titles:
        for profile_name in PROFILES:
            profile_skills, req_skills, plan = export_transport_plan(HEATMAP_ROLE, profile_name)
            generate_transport_heatmap(HEATMAP_ROLE, profile_name, profile_skills, req_skills, plan)
    else:
        print(f"  {HEATMAP_ROLE!r} not in scored role list -- skipping heatmap export.")

    print("\n" + "=" * 70)
    print("Generating paper figures from live-scored data")
    print("=" * 70)
    generate_figures(rows, role_titles)

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main())

"""The one place a transport plan is built.

Before this module the same seven steps -- embed both skill lists, take
cosine distances, weight them by importance, set uniform marginals, solve --
were written out three times: once in role_fit.score_skills_against_role(),
once in recommender.get_ott_missing_skills_for_role(), and once in
recommender.count_genuine_skill_matches(). Two consequences, both real:

  * Any change to how the cost matrix is built had to be made in three
    places, and silently diverged if it wasn't.
  * The pipeline called all three for the SAME role with the SAME
    parameters on every run, so the top role's transport plan was solved
    three times over to produce one answer.

TransportSolution is the shared intermediate that fixes both. Build it once,
then derive the readiness score, the missing-skill list and the genuine-match
list from it. Nothing here knows about O*NET, curated CSVs or the catalog --
callers resolve required_skills and importance_weights first, exactly as they
did before (see recommender.build_role_transport_solution() for the
catalog-resolving wrapper).
"""

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.embeddings.skill_cache import get_skill_embeddings
from app.ott.sinkhorn import build_importance_weighted_cost, compute_skill_gaps, sinkhorn_unbalanced


def cosine_distance_matrix(source_embeddings: np.ndarray, target_embeddings: np.ndarray) -> np.ndarray:
    source_norms = np.linalg.norm(source_embeddings, axis=1, keepdims=True)
    target_norms = np.linalg.norm(target_embeddings, axis=1, keepdims=True)
    similarity = (source_embeddings @ target_embeddings.T) / (source_norms @ target_norms.T)
    return 1 - similarity


@dataclass(frozen=True)
class TransportSolution:
    """One solved role-vs-user transport problem, with every intermediate the
    downstream readers need.

    cost_matrix is kept (not just the plan) because count_genuine_skill_matches
    needs the embedding cost of a column's dominant contributor, and
    get_ott_missing_skills_for_role needs each required skill's cheapest
    available match -- neither is recoverable from the plan alone, which is
    why those two functions used to rebuild everything from scratch.
    """

    role_label: str
    required_skills: list[str]
    user_skill_names: list[str]
    importance_weights: np.ndarray
    cost_matrix: np.ndarray
    transport_plan: np.ndarray
    source_weights: np.ndarray
    target_weights: np.ndarray
    skill_gaps: list[dict]
    diagnostics: dict

    def matches(self, role_label: str, user_skill_names: list[str]) -> bool:
        """True if this solution was built for exactly this role and skill
        list -- the check a caller makes before reusing one it was handed."""
        return self.role_label == role_label and self.user_skill_names == list(user_skill_names)


# Returned by score_from_solution() when there is nothing to solve. Kept
# verbatim from the pre-refactor empty-input branch: callers (and the cached
# ott_results JSON) depend on this exact shape.
EMPTY_SCORE = {
    "readiness_score": 0.0,
    "uncapped_avg_fulfillment": 0.0,
    "skill_gaps": [],
    # Same keys sinkhorn_unbalanced()'s own diagnostics carry, so a consumer
    # never has to branch on whether a role was solvable. final_residual is 0.0
    # rather than absent: nothing was iterated, so nothing is outstanding.
    "transport_diagnostics": {"iterations_run": 0, "converged": True, "final_residual": 0.0},
}


def build_transport_solution(
    role_label: str,
    required_skills: list[str],
    user_skill_names: list[str],
    importance_weights: np.ndarray | None,
    reg: float,
    tau: float,
    num_iters: int,
    timing_accumulator: dict[str, float] | None = None,
) -> TransportSolution | None:
    """Solve one role against one user's skills, or return None if there is
    nothing to solve.

    None covers both empty required_skills and empty user_skill_names.
    np.array([]) is 1-D, and cosine_distance_matrix()'s axis=1 calls crash on
    a 1-D input -- a ReAct control-flow bug reached this with an empty skill
    list in practice, so the guard is load-bearing, not defensive decoration.

    importance_weights=None means every required skill is weighted equally
    (uniform 1.0) -- the product path's default when the caller has no
    curated-tier or O*NET-importance data. The paper path always resolves
    real weights before calling in.
    """

    def record_stage(stage: str, elapsed: float) -> None:
        if timing_accumulator is not None:
            timing_accumulator[stage] = timing_accumulator.get(stage, 0.0) + elapsed

    if not required_skills or not user_skill_names:
        return None

    if importance_weights is None:
        importance_weights = np.ones(len(required_skills))

    stage_start = time.perf_counter()
    # Both sides in one call. Encoding per skill paid the model's fixed
    # per-call overhead once per skill; a role with 200 required skills made
    # 205 calls where one suffices. get_skill_embeddings() de-duplicates and
    # only encodes what isn't already cached, so the overlap between the two
    # lists costs nothing.
    split = len(user_skill_names)
    embeddings = get_skill_embeddings(list(user_skill_names) + list(required_skills))
    user_embeddings = np.array(embeddings[:split])
    required_embeddings = np.array(embeddings[split:])
    distances = cosine_distance_matrix(user_embeddings, required_embeddings)
    cost_matrix = build_importance_weighted_cost(distances, importance_weights)
    record_stage("embeddings", time.perf_counter() - stage_start)

    n_user = len(user_skill_names)
    n_required = len(required_skills)
    source_weights = np.full(n_user, 1 / n_user)
    target_weights = np.full(n_required, 1 / n_required)

    stage_start = time.perf_counter()
    transport_plan, diagnostics = sinkhorn_unbalanced(
        cost_matrix,
        source_weights,
        target_weights,
        reg=reg,
        tau=tau,
        num_iters=num_iters,
        return_diagnostics=True,
    )
    record_stage("sinkhorn", time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    skill_gaps = compute_skill_gaps(transport_plan, target_weights, required_skills)
    record_stage("gaps_and_score", time.perf_counter() - stage_start)

    return TransportSolution(
        role_label=role_label,
        required_skills=list(required_skills),
        user_skill_names=list(user_skill_names),
        importance_weights=importance_weights,
        cost_matrix=cost_matrix,
        transport_plan=transport_plan,
        source_weights=source_weights,
        target_weights=target_weights,
        skill_gaps=skill_gaps,
        diagnostics=diagnostics,
    )


def score_from_solution(
    solution: TransportSolution | None,
    role_label: str,
    timing_accumulator: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Importance-weighted readiness score for an already-solved problem.

    The result is a plain JSON-serialisable dict, deliberately -- it is cached
    as UserMetadata.ott_results, so the numpy-bearing TransportSolution must
    never leak into it.
    """
    if solution is None:
        return {"role": role_label, **EMPTY_SCORE}

    stage_start = time.perf_counter()

    gap_by_skill = {entry["skill"]: entry for entry in solution.skill_gaps}
    importance_weights = solution.importance_weights
    required_skills = solution.required_skills

    weight_sum = float(np.sum(importance_weights))
    if weight_sum > 0:
        capped_weighted_fulfillment = sum(
            weight * min(1.0, gap_by_skill[skill]["fulfillment_ratio"])
            for weight, skill in zip(importance_weights, required_skills)
        )
        uncapped_weighted_fulfillment = sum(
            weight * gap_by_skill[skill]["fulfillment_ratio"]
            for weight, skill in zip(importance_weights, required_skills)
        )
        readiness_score = capped_weighted_fulfillment / weight_sum
        uncapped_avg_fulfillment = uncapped_weighted_fulfillment / weight_sum
    else:
        readiness_score = 0.0
        uncapped_avg_fulfillment = 0.0
    readiness_score = float(np.clip(readiness_score, 0.0, 1.0))

    if timing_accumulator is not None:
        timing_accumulator["gaps_and_score"] = (
            timing_accumulator.get("gaps_and_score", 0.0) + time.perf_counter() - stage_start
        )

    return {
        "role": role_label,
        "readiness_score": readiness_score,
        "uncapped_avg_fulfillment": float(uncapped_avg_fulfillment),
        "skill_gaps": solution.skill_gaps,
        "transport_diagnostics": solution.diagnostics,
    }


# The fulfillment bar a required skill has to clear before it stops counting
# as missing. A skill the user genuinely has (e.g. "mysql") still rarely lands
# at exactly 1.0 -- entropic Sinkhorn diffuses some of its mass across other
# required skills in a dense synonym cluster, so an essentially-satisfied
# skill can sit at ~0.99. Filtering on gap > 0 therefore flagged skills the
# user demonstrably had. 0.90 was chosen empirically: low enough to clear real
# exact-match skills (lowest observed case sat at 0.9962), high enough to
# still catch skills the user clearly lacks.
DEFAULT_FULFILLMENT_THRESHOLD = 0.90

# A required skill counts as genuinely matched only if ONE user skill supplies
# most of its mass AND sits close in embedding space. fulfillment_ratio alone
# is not the same claim: 15-20 unrelated skills can each leak a little mass
# into a required skill and sum past the 0.90 bar with no close match behind
# it (confirmed: 52 of 60 skills clearing 0.90 for one test case had no
# contributor under cost 0.05). Intentionally stricter than, and independent
# of, the missing-skills threshold above.
DEFAULT_DOMINANT_SHARE_THRESHOLD = 0.50
DEFAULT_CLOSE_COST_THRESHOLD = 0.05


def missing_skills_from_solution(
    solution: TransportSolution | None,
    fulfillment_threshold: float = DEFAULT_FULFILLMENT_THRESHOLD,
) -> list[dict]:
    """Under-covered required skills, worst-covered first, each annotated with
    the cheapest available match cost from the user's skill list."""
    if solution is None:
        return []

    skill_to_index = {skill: j for j, skill in enumerate(solution.required_skills)}
    # Copied, not aliased. These dicts are the same objects score_from_solution()
    # hands back as the result's "skill_gaps" (and that result is cached as
    # ott_results JSON), so annotating them in place would leak a "cost" key
    # into the scoring output -- a silent change to the API response shape.
    missing = [dict(gap) for gap in solution.skill_gaps if gap["fulfillment_ratio"] < fulfillment_threshold]
    for gap in missing:
        j = skill_to_index[gap["skill"]]
        gap["cost"] = float(solution.cost_matrix[:, j].min())

    missing.sort(key=lambda gap: gap["fulfillment_ratio"])
    return missing


def genuine_matches_from_solution(
    solution: TransportSolution | None,
    dominant_share_threshold: float = DEFAULT_DOMINANT_SHARE_THRESHOLD,
    close_cost_threshold: float = DEFAULT_CLOSE_COST_THRESHOLD,
) -> list[dict]:
    """Required skills matched by one close, dominant contributor -- a real
    match rather than accumulated diffusion noise."""
    if solution is None:
        return []

    genuine_matches = []
    for j, skill in enumerate(solution.required_skills):
        column = solution.transport_plan[:, j]
        total_mass = float(column.sum())
        if total_mass <= 0:
            continue

        top_idx = int(np.argmax(column))
        top_share = float(column[top_idx]) / total_mass
        top_cost = float(solution.cost_matrix[top_idx, j])

        if top_share > dominant_share_threshold and top_cost < close_cost_threshold:
            genuine_matches.append(
                {
                    "skill": skill,
                    "top_contributor": solution.user_skill_names[top_idx],
                    "top_share": top_share,
                    "top_cost": top_cost,
                }
            )

    return genuine_matches


def genuine_fit_score_from_solution(
    solution: TransportSolution | None,
    genuine_skills: set[str] | None = None,
) -> float:
    """Best-fit score that only credits genuinely matched required skills.

    The raw score (score_from_solution) credits every required skill by its
    fulfillment ratio. Entropic transport diffuses mass, so a skill can be
    credited -- even past the 0.90 missing-skill bar -- by many small leaks
    from unrelated user skills with no close match behind it. This applies
    the same genuine-match test already used for genuine_match_count:

        genuine_fit = sum_j  w_j * min(1, f_j) * [j genuine]  /  sum_j w_j

    Same weights, same cap, same denominator as the raw score; the only
    change is that a non-genuine skill contributes nothing. So it is always
    <= the raw score, and equal to it when every credited skill is genuine.

    Post-hoc, like the missing-skill and genuine-match filters: it reads the
    solved plan and changes nothing about how the plan is built. sinkhorn.py,
    role_fit.py and the paper's evaluate_roles_ott() are untouched, which is
    what keeps the paper/product bit-identity tests valid.

    `genuine_skills` lets a caller that has already run
    genuine_matches_from_solution() pass the result in instead of repeating it.
    """
    if solution is None:
        return 0.0

    if genuine_skills is None:
        genuine_skills = {match["skill"] for match in genuine_matches_from_solution(solution)}

    weight_sum = float(np.sum(solution.importance_weights))
    if weight_sum <= 0:
        return 0.0

    fulfillment = {gap["skill"]: gap["fulfillment_ratio"] for gap in solution.skill_gaps}
    credited = sum(
        float(weight) * min(1.0, fulfillment[skill])
        for weight, skill in zip(solution.importance_weights, solution.required_skills)
        if skill in genuine_skills
    )
    return float(np.clip(credited / weight_sum, 0.0, 1.0))


def prioritize_missing_skills(
    solution: TransportSolution | None,
    missing_skills: list[dict],
    genuine_skills: set[str],
) -> list[dict]:
    """Missing skills re-ordered by how much closing each one would raise the
    genuine-fit score -- a learning priority that comes straight out of the
    score formula above rather than a separate heuristic:

        genuine_fit = sum_j w_j * credit_j / W,   credit_j = min(1, f_j) if j genuine else 0

    so learning skill j to a genuine match (credit -> 1), all else equal,
    raises it by

        estimated_gain_j = w_j * (1 - credit_j) / W

    A missing skill is almost never genuine (credit 0), so in practice this is
    w_j / W: the most important missing skill is the one worth most. Each
    entry gets `importance` (its raw weight) and `estimated_gain` (a 0-1
    fraction of the score) added; sorted by gain, then worst-covered first,
    then name, so the order is fully deterministic. With uniform weights
    (importance_weights=None upstream) every gain is equal and this reduces to
    the old worst-covered-first order.

    "Estimated": re-solving the transport after the user gains a skill shifts
    the other skills' coverage slightly, so the true change can differ a
    little. Post-hoc like every other correction in this module -- reads the
    solved plan only; sinkhorn.py, role_fit.py and the paper path are
    untouched, and get_ott_missing_skills_for_role() keeps its own order
    (the golden regression tests pin it)."""
    if solution is None or not missing_skills:
        return [dict(gap) for gap in missing_skills]

    weight_sum = float(np.sum(solution.importance_weights))
    weight_by_skill = {
        skill: float(weight)
        for skill, weight in zip(solution.required_skills, solution.importance_weights)
    }

    prioritized = []
    for gap in missing_skills:
        entry = dict(gap)
        weight = weight_by_skill.get(entry["skill"], 0.0)
        credit = min(1.0, entry["fulfillment_ratio"]) if entry["skill"] in genuine_skills else 0.0
        entry["importance"] = weight
        entry["estimated_gain"] = weight * (1.0 - credit) / weight_sum if weight_sum > 0 else 0.0
        prioritized.append(entry)

    prioritized.sort(key=lambda e: (-e["estimated_gain"], e["fulfillment_ratio"], e["skill"]))
    return prioritized

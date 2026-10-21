"""The AI report names the same top-10 missing skills the page shows."""

from app.pipeline.pipeline import REPORT_MISSING_SKILLS_LIMIT, _build_synthesis_payload
from app.pipeline.state import create_initial_state


def test_report_lists_only_the_ten_worst_covered_missing_skills():
    state = create_initial_state(b"", "Web Developers")
    state["ranked_roles"] = [{"role": "Web Developers", "readiness_score": 0.9}]
    state["genuine_fit_score"] = 0.15
    # Already sorted worst-covered first, as get_ott_missing_skills_for_role returns them.
    state["missing_skills"] = [{"skill": f"skill-{i:02d}", "fulfillment_ratio": i / 100} for i in range(25)]

    payload = _build_synthesis_payload(state)

    assert REPORT_MISSING_SKILLS_LIMIT == 10
    assert payload["missing_skills"] == [f"skill-{i:02d}" for i in range(10)]
    assert payload["best_fit_percent"] == "15.000"

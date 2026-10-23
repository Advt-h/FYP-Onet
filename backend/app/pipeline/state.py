from typing import TypedDict

from app.services.resume_profile import ParsedResumeProfile


class PipelineState(TypedDict):
    # Input plumbing, not one of the requested result fields. It carries the
    # uploaded PDF bytes so parse_resume_tool can share the same
    # (state) -> state signature as every other stage tool.
    resume_pdf_bytes: bytes

    # Optional: a specific catalog role name to evaluate instead of ranking
    # all 38. None (the default) preserves the original auto-rank-everything
    # behavior -- passed straight through to evaluate_roles_ott().
    target_role: str | None

    raw_resume_text: str
    extracted_skills: list[dict]
    # en_cv_info_extr NER output (see certification_extractor.py), flattened
    # from resume_profile.certifications the same way extracted_skills is
    # flattened from resume_profile.skills. Persisted to UserMetadata via
    # save_extracted_certifications() (user_metadata_service.py) after a
    # real-fixture spot-check -- see NOTES.md for the recall/precision
    # findings that justified accepting this write path.
    extracted_certifications: list[str]
    # Deterministic date-anchor segmentation (extract_education_section(),
    # see section_extractor.py), flattened from resume_profile.education the
    # same way extracted_skills is flattened from resume_profile.skills.
    # Each dict is {date_start, date_end, raw_text} only -- no institution/
    # degree fields, see EducationEntry's own comment (resume_profile.py)
    # for why. Persisted via save_extracted_education()
    # (user_metadata_service.py), fully deterministic -- no non-determinism
    # caveat here, unlike extracted_certifications above.
    extracted_education: list[dict]
    user_profile: dict
    # Full section-aware parse (skills, experience/projects entries with
    # per-bullet skills, raw education/certifications/unclassified text) --
    # kept for a later stage (e.g. synthesize_report) that might want the
    # richer structure. Not persisted anywhere; extracted_skills/user_profile
    # (flattened from this) remain the only cached representation.
    resume_profile: ParsedResumeProfile
    ranked_roles: list[dict]
    # Cost-ordered, fulfillment_threshold=0.90-filtered missing skills for
    # the top-ranked role (get_ott_missing_skills_for_role). This, not
    # _raw_skill_gaps, is what a real skill-gap consumer should read.
    missing_skills: list[dict]
    # Count of required skills genuinely matched by one close, dominant
    # contributor (count_genuine_skill_matches, dominant_share>0.50,
    # cost<0.05) for the top-ranked role -- same function the dashboard uses
    # for its "Best Fit Rank" match-count stat.
    genuine_match_count: int
    # The headline best-fit score: ranked_roles[0]["readiness_score"] with
    # credit kept only for genuinely matched required skills (same test as
    # genuine_match_count). See genuine_fit_score_from_solution() in
    # app/ott/transport.py. The raw score stays in ranked_roles for the paper
    # path and for comparison.
    genuine_fit_score: float
    # Raw, unfiltered compute_skill_gaps() output for the top-ranked role --
    # every required skill's fulfillment_ratio/gap, no thresholding or
    # genuine-match classification applied. Kept for debugging only.
    _raw_skill_gaps: list[dict]
    recommended_jobs: list[dict]
    # Deterministic skill-resource lookups (app/services/skill_resources.py)
    # driven off missing_skills, split by resource_type -- {skill,
    # resource_type, resource_name, provider} per entry. Never LLM-generated;
    # the synthesis prompt narrates around this data, same as recommended_jobs.
    recommended_courses: list[dict]
    recommended_certifications: list[dict]
    final_report: str
    # Which path actually produced final_report: "groq" (primary LLM
    # succeeded), "ollama" (Groq unavailable/failed, local Mistral
    # succeeded), or "fallback_template" (both unavailable, deterministic
    # string) -- mirrors the is_ai_generated honesty flag used on the
    # dashboard's report endpoints.
    report_source: str
    stage_errors: dict[str, str]
    # Per-iteration tool-call log from run_pipeline_react() (pipeline.py) --
    # {iteration, tool_name, args, result_summary} per entry, empty for the
    # non-agentic run_pipeline()/run_pipeline_cached() paths. Kept here (not
    # a separate return value) so it rides along on the same PipelineState
    # shape everything else already uses.
    react_trace: list[dict]
    # ReAct path only. True once the agent's enrich_with_github tool has
    # merged GitHub skills into this run's profile. In the agentic path GitHub
    # is a decision the model makes after seeing resume-only coverage, not a
    # step bundled into skill loading -- so this records whether it chose to.
    # Always False for run_pipeline()/run_pipeline_cached(), which still merge
    # GitHub unconditionally and never read this flag.
    github_enriched: bool
    # ReAct path only. The skill_names the current ranked_roles/missing_skills
    # were computed from, so a later tool can tell when the profile changed
    # (e.g. GitHub merged) after scoring and the results are stale.
    _scored_skill_names: list[str]
    # ReAct path only. False when run_pipeline_react() was called without an
    # upload (resume_pdf_bytes=None) and works from the cached resume skills;
    # tells reparse_resume/_ensure_skills_loaded not to hash or parse the
    # empty placeholder bytes. True for every other path.
    _resume_file_provided: bool


def create_initial_state(resume_pdf_bytes: bytes, target_role: str | None = None) -> PipelineState:
    return PipelineState(
        resume_pdf_bytes=resume_pdf_bytes,
        target_role=target_role,
        raw_resume_text="",
        extracted_skills=[],
        extracted_certifications=[],
        extracted_education=[],
        user_profile={},
        resume_profile=ParsedResumeProfile(),
        ranked_roles=[],
        missing_skills=[],
        genuine_match_count=0,
        genuine_fit_score=0.0,
        _raw_skill_gaps=[],
        recommended_jobs=[],
        recommended_courses=[],
        recommended_certifications=[],
        final_report="",
        report_source="",
        stage_errors={},
        react_trace=[],
        github_enriched=False,
        _scored_skill_names=[],
        _resume_file_provided=True,
    )

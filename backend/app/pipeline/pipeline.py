"""Fixed-sequence orchestration pipeline, not an agent.

Wraps four existing, independently-tested stages — resume parsing,
skill extraction/profiling, OTT-based skill-gap analysis and role
ranking, and job scraping — behind a shared PipelineState and a uniform
(state) -> state tool signature. The call order is hardcoded in
run_pipeline(); no LLM decides routing or sequence.
"""

import json
import logging
import os
import time
from functools import wraps

import requests
from sqlalchemy.orm import Session

from app.pipeline.state import PipelineState, create_initial_state
from app.models.models import User
from app.services.job_scraper import scrape_jobs
from app.services.recommender import (
    count_genuine_skill_matches,
    evaluate_roles_ott,
    generate_career_readiness_report,
    get_ott_missing_skills_for_role,
    is_known_role,
)
from app.services.resume_parser import extract_text_from_pdf
from app.services.resume_profile import ParsedResumeProfile, SkillMatch, build_resume_profile
from app.services.section_detector import detect_sections
from app.services.user_metadata_service import (
    compute_resume_hash,
    get_or_create_metadata,
    needs_ott_recompute,
    needs_skill_reextraction,
    save_extracted_skills,
    save_ott_results,
)

# Same defaults evaluate_roles_ott() already uses -- named here only so the
# cached path's needs_ott_recompute()/save_ott_results() cache-key checks
# have explicit values to compare against.
OTT_REG = 0.02
OTT_TAU = 1.0
OTT_NUM_ITERS = 1000

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_TIMEOUT = 20

SYNTHESIS_SYSTEM_PROMPT = """You are the synthesis agent in an AI-based career growth system.
You do not parse resumes, predict roles, or compute skill gaps yourself — that
work has already been done by upstream tools and is given to you as structured
JSON. Your only job is to turn that structured data into a clear, encouraging,
and accurate career fit report for the user.

Rules:
- Use ONLY the facts present in the JSON provided. Never invent a skill, role,
  course, job listing, or score that isn't in the input data.
- If a field is missing or empty (e.g. no job listings were scraped), say so
  plainly instead of making something up to fill the gap.
- Keep tone professional and encouraging, never discouraging, even when the
  best fit score is low — frame gaps as a roadmap, not a verdict.
- Do not repeat raw JSON keys or field names in the output; translate them
  into natural language.
- Never use the words "readiness," "ready," or "prepared" to describe the
  percentage score. Refer to it consistently as "best fit rank" or "best fit
  score" instead -- e.g. "Your top match is [Role] with a best fit score of
  X%, ranking ahead of the other evaluated roles."
- The percentage is a relative ranking signal, not a literal measure of the
  user's preparedness. Always frame it as showing how this role compares to
  the other evaluated roles -- NOT as the percentage of skills the person
  already has, and NOT as how ready or prepared they are to start the job.
- Quote best_fit_percent exactly as given, to 3 decimal places -- do not
  round it further (e.g. "95.735%", not "95.7%" or "96%").
- Output must follow this exact structure with these exact headings:

## Best fit overview
## Top recommended role(s)
## Skill gap analysis
## Relevant job openings
## Suggested next steps

- Keep each section under 120 words. Use bullet points where listing items
  (skills, courses, jobs). Do not add extra sections or a conclusion.
"""

class NoCachedResumeError(Exception):
    """Raised by run_pipeline_cached() when no file is given and this user
    has no valid cached resume/skills yet to fall back on -- the API layer
    turns this into a 400 asking them to upload a resume first."""


logger = logging.getLogger("app.pipeline.pipeline")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def stage(name: str):
    """Times a stage tool, logs the transition, and turns any exception into
    a recorded state["stage_errors"][name] entry instead of a crash — this is
    what lets a later stage degrade gracefully (e.g. run with empty job
    listings) instead of aborting the whole pipeline."""

    def decorator(fn):
        @wraps(fn)
        def wrapped(state: PipelineState, *args, **kwargs) -> PipelineState:
            start = time.perf_counter()
            logger.info("stage=%s status=start", name)
            try:
                result = fn(state, *args, **kwargs)
            except Exception as exc:
                duration = time.perf_counter() - start
                state["stage_errors"][name] = f"{type(exc).__name__}: {exc}"
                logger.info("stage=%s status=failed duration=%.3fs error=%s", name, duration, exc)
                return state

            duration = time.perf_counter() - start
            logger.info("stage=%s status=success duration=%.3fs", name, duration)
            return result

        return wrapped

    return decorator


@stage("parse_resume")
def parse_resume_tool(state: PipelineState) -> PipelineState:
    state["raw_resume_text"] = extract_text_from_pdf(state["resume_pdf_bytes"])
    return state


def _build_user_profile(extracted_skills: list[dict]) -> dict:
    skills_by_tier: dict[int, list[str]] = {}
    for match in extracted_skills:
        skills_by_tier.setdefault(match["tier"], []).append(match["skill"])

    return {
        "skill_names": sorted({match["skill"] for match in extracted_skills}),
        "skill_count": len(extracted_skills),
        "skills_by_tier": skills_by_tier,
    }


def _flatten_profile_skills(profile: ParsedResumeProfile) -> list[dict]:
    """Flattens every skill mention across the profile -- the SKILLS section
    plus each EXPERIENCE/PROJECTS entry's own bullet-level matches -- into
    one deduplicated list[dict] in extract_skills()'s original raw shape, so
    _build_user_profile() and the UserMetadata.extracted_skills cache don't
    need to change shape. On a name collision, the lowest tier (most
    confident match method) wins, ties broken by higher score."""
    all_matches: list[SkillMatch] = list(profile.skills)
    for entry in profile.experience + profile.projects:
        all_matches.extend(entry.skills)

    best_by_skill: dict[str, SkillMatch] = {}
    for match in all_matches:
        current = best_by_skill.get(match.skill)
        if current is None or (match.tier, -match.score) < (current.tier, -current.score):
            best_by_skill[match.skill] = match

    return [
        {
            "skill": match.skill,
            "tier": match.tier,
            "method": match.method,
            "score": match.score,
            "in_vocabulary": match.in_vocabulary,
        }
        for match in sorted(best_by_skill.values(), key=lambda m: m.skill)
    ]


@stage("extract_and_profile")
def extract_and_profile_tool(state: PipelineState) -> PipelineState:
    blocks = detect_sections(state["resume_pdf_bytes"])
    profile = build_resume_profile(blocks)
    extracted_skills = _flatten_profile_skills(profile)

    state["resume_profile"] = profile
    state["extracted_skills"] = extracted_skills
    state["user_profile"] = _build_user_profile(extracted_skills)
    return state


def _populate_gap_analysis(state: PipelineState, skill_names: list[str], ranked_roles: list[dict]) -> PipelineState:
    """Shared by both the uncached and cached rank/gap stages so the two
    paths can never drift apart on how missing_skills/genuine_match_count
    get computed."""
    state["ranked_roles"] = ranked_roles

    if not ranked_roles:
        state["_raw_skill_gaps"] = []
        state["missing_skills"] = []
        state["genuine_match_count"] = 0
        return state

    top_role = ranked_roles[0]["role"]
    # Raw evaluate_roles_ott() output, kept for debugging only -- every
    # required skill's fulfillment_ratio with no thresholding, same data the
    # dashboard used to expose before it was fixed to use the two functions
    # below instead.
    state["_raw_skill_gaps"] = ranked_roles[0]["skill_gaps"]
    # Same functions, same thresholds as /recommend/ott-roles: cost-ordered,
    # fulfillment_threshold=0.90-filtered missing skills, and a genuine
    # dominant-close-match count -- not the raw, undifferentiated gap list.
    state["missing_skills"] = get_ott_missing_skills_for_role(top_role, skill_names)
    state["genuine_match_count"] = len(count_genuine_skill_matches(top_role, skill_names))
    return state


@stage("analyze_gaps_and_rank_roles")
def analyze_gaps_and_rank_roles_tool(state: PipelineState) -> PipelineState:
    skill_names = state["user_profile"].get("skill_names", [])
    # target_role=None (the default) preserves the original rank-all-38
    # behavior; a specific name scores/returns just that one role, per
    # evaluate_roles_ott()'s own existing target_role parameter.
    ranked_roles = evaluate_roles_ott(skill_names, target_role=state.get("target_role"))
    return _populate_gap_analysis(state, skill_names, ranked_roles)


def _get_cached_or_fresh_ott_ranking(db: Session, user: User, skill_names: list[str]) -> list[dict]:
    """Always caches/reuses the FULL 38-role ranking (never a target_role-
    narrowed one), so a later single-role request can be served by filtering
    this cached list instead of forcing a recompute. Reuses the existing,
    previously-unwired needs_ott_recompute()/save_ott_results() functions
    from user_metadata_service.py as-is."""
    if needs_ott_recompute(db, user.id, OTT_REG, OTT_TAU, OTT_NUM_ITERS):
        ranked_roles = evaluate_roles_ott(skill_names, reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS)
        save_ott_results(db, user.id, ranked_roles, OTT_REG, OTT_TAU, OTT_NUM_ITERS)
        return ranked_roles

    metadata = get_or_create_metadata(db, user.id)
    return metadata.ott_results or []


@stage("analyze_gaps_and_rank_roles")
def _analyze_gaps_and_rank_roles_cached_tool(state: PipelineState, db: Session, user: User) -> PipelineState:
    skill_names = state["user_profile"].get("skill_names", [])
    ranked_roles = _get_cached_or_fresh_ott_ranking(db, user, skill_names)

    target_role = state.get("target_role")
    if target_role:
        # Mirrors evaluate_roles_ott()'s own target_role behavior: an
        # unresolvable name yields empty results, not an error. Uses
        # is_known_role() (not resolve_soc_code()) so curated roles --
        # which have no soc_code -- don't get incorrectly treated as
        # unresolvable.
        ranked_roles = (
            [r for r in ranked_roles if r["role"] == target_role]
            if is_known_role(target_role)
            else []
        )

    return _populate_gap_analysis(state, skill_names, ranked_roles)


@stage("fetch_jobs_and_courses")
def fetch_jobs_and_courses_tool(state: PipelineState) -> PipelineState:
    top_role = state["ranked_roles"][0]["role"] if state["ranked_roles"] else None
    state["recommended_jobs"] = scrape_jobs(top_role) if top_role else []

    # No real course-recommendation function exists yet — recommender.py's
    # build_recommendation() only ever returns recommended_courses=[] itself
    # (a TODO for a future Coursera dataset), so there is nothing to wrap.
    state["recommended_courses"] = []
    return state


def _build_synthesis_payload(state: PipelineState) -> dict:
    ranked_roles = state.get("ranked_roles") or []
    top_role = ranked_roles[0]["role"] if ranked_roles else None
    # Pulls from ranked_roles[0]["readiness_score"] -- evaluate_roles_ott()'s
    # own field name, left as-is (recommender.py internals are out of scope
    # here). Only the label handed to the LLM is renamed, so the model isn't
    # working from a JSON key that contradicts the "not readiness" framing
    # instructed in SYNTHESIS_SYSTEM_PROMPT.
    # Formatted as a fixed-3-decimal string (not a bare float) so json.dumps()
    # can't drop trailing zeros (e.g. 96.0 -> "96.0") -- this must match the
    # UI's format_match_score() rendering (streamlit_app.py) exactly.
    best_fit_percent = (
        f"{ranked_roles[0]['readiness_score'] * 100:.3f}" if ranked_roles else None
    )

    return {
        "top_recommended_role": top_role,
        "best_fit_percent": best_fit_percent,
        "genuine_match_count": state.get("genuine_match_count", 0),
        "missing_skills": [
            {"skill": m["skill"], "fulfillment_ratio": round(m["fulfillment_ratio"], 3)}
            for m in (state.get("missing_skills") or [])
        ],
        "job_listings": state.get("recommended_jobs") or [],
        "recommended_courses": state.get("recommended_courses") or [],
    }


def _call_groq(user_prompt: str, api_key: str) -> str:
    response = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=GROQ_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


@stage("synthesize_report")
def synthesize_report(state: PipelineState) -> PipelineState:
    payload = _build_synthesis_payload(state)
    user_prompt = (
        "Here is the structured data for this user's career fit report:\n\n"
        + json.dumps(payload, indent=2)
    )

    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        try:
            state["final_report"] = _call_groq(user_prompt, api_key)
            state["report_source"] = "groq"
            return state
        except Exception as exc:
            logger.info("stage=synthesize_report groq_call_failed error=%s -- falling back to Ollama", exc)
    else:
        logger.info("stage=synthesize_report groq_skipped reason=no_api_key -- falling back to Ollama")

    # Groq unavailable (no key, or the call itself failed) -- fall back to
    # the existing Ollama/Mistral report function. That function already has
    # its own internal fallback to a deterministic template, so this single
    # call covers both the "ollama" and "fallback_template" outcomes. Passes
    # the same recommended_jobs the Groq path would have used (via
    # _build_synthesis_payload's job_listings), so the fallback report
    # doesn't silently drop job data that was actually scraped this run.
    ranked_roles = state.get("ranked_roles") or []
    top_role = ranked_roles[0]["role"] if ranked_roles else "your target role"
    readiness_score = ranked_roles[0]["readiness_score"] if ranked_roles else 0.0
    missing_skill_names = [m["skill"] for m in (state.get("missing_skills") or [])]
    user_skill_names = state.get("user_profile", {}).get("skill_names", [])

    report_result = generate_career_readiness_report(
        top_role,
        readiness_score,
        missing_skill_names,
        user_skill_names,
        job_listings=state.get("recommended_jobs") or [],
    )
    state["final_report"] = report_result["report"]
    state["report_source"] = "ollama" if report_result["is_ai_generated"] else "fallback_template"
    return state


def run_pipeline(resume_file: bytes, target_role: str | None = None) -> PipelineState:
    state = create_initial_state(resume_file, target_role)
    state = parse_resume_tool(state)
    state = extract_and_profile_tool(state)
    state = analyze_gaps_and_rank_roles_tool(state)
    state = fetch_jobs_and_courses_tool(state)
    state = synthesize_report(state)
    return state


def run_pipeline_cached(
    db: Session,
    user: User,
    resume_pdf_bytes: bytes | None,
    target_role: str | None = None,
) -> PipelineState:
    """Same five stages as run_pipeline(), but resume parsing/extraction and
    OTT ranking are each skipped and served from UserMetadata when nothing
    relevant has changed -- mirroring /resume/upload's existing resume-hash
    + extractor-version cache, plus the previously-unwired OTT result cache.
    job scraping and report synthesis are unchanged, always run fresh.

    resume_pdf_bytes=None means the caller has no file for this request at
    all (e.g. a fresh session after a server restart) and wants to reuse
    whatever is already cached for this user -- distinct from an empty-bytes
    upload, which still goes through the normal hash-mismatch/reparse path
    below unchanged."""
    state = create_initial_state(resume_pdf_bytes or b"", target_role)

    if resume_pdf_bytes is None:
        metadata = get_or_create_metadata(db, user.id)
        if metadata.extracted_skills is None or metadata.resume_hash is None:
            raise NoCachedResumeError(
                f"No cached resume/skills for user_id={user.id}; a file must be uploaded"
            )
        logger.info("stage=parse_resume status=skipped reason=no_file_given_using_cache")
        logger.info("stage=extract_and_profile status=skipped reason=no_file_given_using_cache")
        state["extracted_skills"] = metadata.extracted_skills or []
        state["user_profile"] = _build_user_profile(state["extracted_skills"])
    else:
        resume_hash = compute_resume_hash(resume_pdf_bytes)
        if needs_skill_reextraction(db, user.id, resume_hash):
            state = parse_resume_tool(state)
            state = extract_and_profile_tool(state)
            if not state["stage_errors"]:
                save_extracted_skills(db, user.id, resume_hash, state["extracted_skills"])
        else:
            logger.info("stage=parse_resume status=skipped reason=cached")
            logger.info("stage=extract_and_profile status=skipped reason=cached")
            metadata = get_or_create_metadata(db, user.id)
            state["extracted_skills"] = metadata.extracted_skills or []
            state["user_profile"] = _build_user_profile(state["extracted_skills"])

    state = _analyze_gaps_and_rank_roles_cached_tool(state, db, user)
    state = fetch_jobs_and_courses_tool(state)
    state = synthesize_report(state)
    return state

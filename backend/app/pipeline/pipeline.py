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
from datetime import datetime, timezone
from dataclasses import asdict
from functools import wraps

import requests
from sqlalchemy.orm import Session

from app.ott.transport import genuine_fit_score_from_solution, prioritize_missing_skills
from app.pipeline.state import PipelineState, create_initial_state
from app.models.models import User, UserProfile, UserSkill
from app.services.github_client import GitHubFetchError, fetch_github_skill_text, fetch_recent_pushes
from app.services.job_scraper import scrape_jobs
from app.services.recommender import (
    build_role_transport_solution,
    count_genuine_skill_matches,
    evaluate_roles_ott,
    generate_career_readiness_report,
    get_ott_missing_skills_for_role,
    get_role_skills_and_weights,
    resolve_soc_code,
)
from app.services.resume_parser import extract_text_from_pdf
from app.services.resume_profile import ParsedResumeProfile, SkillMatch, build_resume_profile
from app.services.role_scoring import score_role_for_user_with_solution
from app.services.section_detector import detect_sections
from app.services.skill_extractor import EXTRACTOR_VERSION, extract_skills_with_skillner
from app.services.skill_resources import get_resources_for_missing_skills
from app.services.user_metadata_service import (
    compute_resume_hash,
    get_cache_status,
    get_or_create_metadata,
    needs_github_refetch,
    needs_ott_recompute,
    needs_skill_reextraction,
    save_extracted_certifications,
    save_extracted_education,
    save_extracted_skills,
    save_github_skills,
    save_ott_results,
)
from app.taxonomy.curated_roles import is_curated_role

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
  course, certification, job listing, or score that isn't in the input data.
- If a field is missing or empty (e.g. no job listings were scraped, or no
  courses/certifications matched this user's missing skills), say so plainly
  instead of making something up to fill the gap.
- Keep tone professional and encouraging, never discouraging, even when the
  best fit score is low — frame gaps as a roadmap, not a verdict.
- Do not repeat raw JSON keys or field names in the output; translate them
  into natural language.
- In "Skill gap analysis", refer to missing skills by name only (a short
  bulleted or inline list). Never attach a number, ratio, percentage, score,
  or "coverage"/"fulfillment" value to an individual skill -- that per-skill
  data is not provided and must not be invented or implied. The missing_skills
  list is already ordered by learning priority (the most important skills for
  this role first), so keep that order and present the first few as what to
  learn first.
- Never use the words "readiness," "ready," or "prepared" to describe the
  percentage score. Refer to it consistently as "best fit score" instead --
  e.g. "Your best fit score for [Role] is X%."
- Exactly one role is evaluated per report -- there is no ranking or
  comparison against other roles. The percentage reflects how well this
  user's current skills align with what this specific role typically
  requires, based on optimal-transport matching against the role's known
  skill profile -- NOT the percentage of skills the person already has, and
  NOT how ready or prepared they are to start the job. Never describe it as
  "ranking ahead of" or "comparing favorably to" other roles.
- Quote best_fit_percent exactly as given, to 3 decimal places -- do not
  round it further (e.g. "95.735%", not "95.7%" or "96%").
- In "Suggested next steps," if recommended_courses/recommended_certifications
  are non-empty, name specific entries from those lists as concrete actions --
  never suggest a course or certification that isn't in that data. If both
  are empty, give a generic next step (e.g. practicing the top missing
  skill) without naming a specific resource.
- Output must follow this exact structure with these exact headings:

## Best fit overview
## Top recommended role(s)
## Skill gap analysis
## Relevant job openings
## Suggested next steps

- Keep each section under 120 words. Use bullet points where listing items
  (skills, courses, certifications, jobs). Do not add extra sections or a
  conclusion.
"""

class NoCachedResumeError(Exception):
    """Raised by run_pipeline_cached() when no file is given and this user
    has no valid cached resume/skills yet to fall back on -- the API layer
    turns this into a 400 asking them to upload a resume first."""


class AgentLLMUnavailableError(Exception):
    """Raised by run_pipeline_react() when the Groq call that drives tool
    selection fails before the agent has produced any readiness result --
    there is nothing worth salvaging from the run, so run_pipeline_agentic()
    falls back to the fixed run_pipeline_cached() sequence instead of forcing
    a report on empty state."""


class MissingGroqApiKeyError(Exception):
    """Raised by run_pipeline_react() before doing any work if GROQ_API_KEY
    isn't set. The ReAct loop's tool-selection reasoning has no fallback
    provider (unlike synthesize_report's Groq -> Ollama -> template chain --
    that's a different, downstream decision), so it must fail clearly up
    front rather than attempting to run and failing unpredictably mid-loop."""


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
            # Everything ParsedResumeProfile.skills/experience/projects ever
            # holds is resume-derived by construction -- tagged here, the one
            # place all of it already gets flattened to plain dicts, rather
            # than threading a source param through skill_extractor.py's
            # functions (Step 2's already-shipped signatures stay untouched).
            "source": "resume",
        }
        for match in sorted(best_by_skill.values(), key=lambda m: m.skill)
    ]


def _extract_github_skills(username: str) -> list[dict]:
    """Runs each of GitHub's three text signals (repo names, primary
    languages, cleaned READMEs -- see github_client.py) through the same
    extract_skills_with_skillner() used for resume text, tags every match
    source="github", and merges the three signals' results together (all
    already "github"-sourced, so this reuses _merge_skill_sources() on
    itself). No new skill-matching path -- same tiers (0-4), same ALIAS_MAP/
    SkillNER merge, only the input text and the source tag differ."""
    text_by_signal = fetch_github_skill_text(username)

    per_signal_matches = []
    for text in text_by_signal.values():
        if not text.strip():
            continue
        matches = extract_skills_with_skillner(text)
        for match in matches:
            match["source"] = "github"
        per_signal_matches.append(matches)

    return _merge_skill_sources(*per_signal_matches)


def _merge_skill_sources(*skill_lists: list[dict]) -> list[dict]:
    """Combines multiple already-tagged skill lists (e.g. resume-derived +
    GitHub-derived) into the single unified profile the rest of the pipeline
    (and OTT scoring) consumes -- not two parallel stores a downstream
    consumer would need to know about. Keeps the most confident (lowest
    tier, tie-broken by higher score) match per skill name regardless of
    which list produced it: tier encodes match confidence/method, not
    provenance, so a GitHub-sourced tier-0 alias hit can legitimately outrank
    a resume-sourced tier-3 fuzzy hit for the same skill name. `source` is
    preserved on whichever match wins, for future UI/provenance use."""
    best_by_skill: dict[str, dict] = {}
    for skills in skill_lists:
        for match in skills:
            current = best_by_skill.get(match["skill"])
            if current is None or (match["tier"], -match["score"]) < (current["tier"], -current["score"]):
                best_by_skill[match["skill"]] = match

    return sorted(best_by_skill.values(), key=lambda m: m["skill"])


def _flatten_profile_education(profile: ParsedResumeProfile) -> list[dict]:
    """EducationEntry -> plain dicts, same reason SkillMatch gets flattened
    for extracted_skills: UserMetadata.extracted_education is a JSON column,
    and dataclass instances aren't JSON-serializable as-is. No merging logic
    needed here (unlike skills) -- education only ever comes from the one
    EDUCATION section, no per-entry sub-extraction to combine."""
    return [asdict(entry) for entry in profile.education]


@stage("extract_and_profile")
def extract_and_profile_tool(state: PipelineState) -> PipelineState:
    blocks = detect_sections(state["resume_pdf_bytes"])
    profile = build_resume_profile(blocks)
    extracted_skills = _flatten_profile_skills(profile)

    state["resume_profile"] = profile
    state["extracted_skills"] = extracted_skills
    state["extracted_certifications"] = profile.certifications
    state["extracted_education"] = _flatten_profile_education(profile)
    state["user_profile"] = _build_user_profile(extracted_skills)
    return state


class ResumeExtractionError(Exception):
    """A resume could not be turned into a profile. `stage` names the step
    that failed ("parse_resume" = the PDF itself is unreadable,
    "extract_and_profile" = the PDF read fine but extraction crashed), so the
    API layer can tell the user's problem apart from the server's."""

    def __init__(self, stage: str, detail: str):
        super().__init__(f"{stage}: {detail}")
        self.stage = stage
        self.detail = detail


def _extract_resume_into(state: PipelineState) -> PipelineState:
    """The one resume-extraction path: PDF text, section-aware parsing,
    ALIAS_MAP tiers + SkillNER per section, certifications, education.

    Used by both run_pipeline_cached() and POST /resume/upload (through
    extract_and_cache_resume()). The upload route used to run only
    extract_skills() over the whole text -- no sections, no SkillNER, no
    certifications or education -- and cache that, and the React app's
    Generate button scores straight from the cache, so the deployed product
    never ran the extraction described in the paper. Sharing this function is
    what stops the two paths drifting apart again."""
    state = parse_resume_tool(state)
    if "parse_resume" in state["stage_errors"]:
        return state
    return extract_and_profile_tool(state)


def _save_resume_extraction(db: Session, user_id: int, resume_hash: str, state: PipelineState) -> None:
    """Cache one successful extraction. Skills are saved LAST on purpose:
    save_extracted_skills() is what stamps resume_hash/extractor_version, the
    fields needs_skill_reextraction() checks. If anything fails before that
    commit, the cache still looks stale and the next upload redoes the work,
    instead of serving new certifications next to old skills (audit #16)."""
    save_extracted_certifications(db, user_id, state["extracted_certifications"])
    save_extracted_education(db, user_id, state["extracted_education"])
    save_extracted_skills(db, user_id, resume_hash, state["extracted_skills"])


def extract_and_cache_resume(db: Session, user_id: int, pdf_bytes: bytes) -> dict:
    """Extract a resume (or reuse the cached result for this exact file and
    extractor version) and cache it. Raises ResumeExtractionError instead of
    caching a partial result.

    Returns {"extracted_skills", "extracted_certifications",
    "extracted_education", "from_cache"}."""
    resume_hash = compute_resume_hash(pdf_bytes)

    if not needs_skill_reextraction(db, user_id, resume_hash):
        metadata = get_or_create_metadata(db, user_id)
        return {
            "extracted_skills": metadata.extracted_skills or [],
            "extracted_certifications": metadata.extracted_certifications or [],
            "extracted_education": metadata.extracted_education or [],
            "from_cache": True,
        }

    state = _extract_resume_into(create_initial_state(pdf_bytes))
    for failed_stage in ("parse_resume", "extract_and_profile"):
        if failed_stage in state["stage_errors"]:
            raise ResumeExtractionError(failed_stage, state["stage_errors"][failed_stage])

    _save_resume_extraction(db, user_id, resume_hash, state)
    return {
        "extracted_skills": state["extracted_skills"],
        "extracted_certifications": state["extracted_certifications"],
        "extracted_education": state["extracted_education"],
        "from_cache": False,
    }


@stage("enrich_with_github_skills")
def enrich_with_github_skills_tool(
    state: PipelineState, db: Session, user: User, force_github_refresh: bool = False
) -> PipelineState:
    """Cached-path only (needs db/user for the github_username lookup and
    the TTL cache -- mirrors _analyze_gaps_and_rank_roles_cached_tool's own
    db/user-taking variant vs. the plain, uncached stage functions above).
    A no-op if the user hasn't set a GitHub username -- state is left
    exactly as extract_and_profile_tool() produced it.

    Merges GitHub-derived skills into state["extracted_skills"]/
    ["user_profile"] in place, so every downstream stage (OTT scoring
    included) sees one unified profile without needing to know GitHub was
    ever involved -- not a second, parallel skill store.

    Reads the DESIRED username from UserProfile.github_username. The
    cached counterpart, UserMetadata.github_fetched_username, is the username
    the stored data was actually fetched under and is written only by
    save_github_skills() -- so needs_github_refetch() has two genuinely
    independent values to compare. The two used to share a name, which is why
    this needed explaining at all."""
    profile = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
    username = profile.github_username if profile else None
    if not username:
        return state

    if needs_github_refetch(db, user.id, username, force=force_github_refresh):
        try:
            github_skills = _extract_github_skills(username)
        except GitHubFetchError as exc:
            # A real GitHub failure (rate limit, bad username, auth, network).
            # github_client used to swallow these and return [], which was
            # indistinguishable from "this user has no extractable GitHub
            # skills" -- record the concrete reason here, and persist
            # fetch_status="failed" so needs_github_refetch() retries on the
            # next run instead of serving this empty result for the 24h TTL.
            state["stage_errors"]["enrich_with_github_skills"] = (
                f"GitHub fetch failed for {username!r}: {exc}"
            )
            save_github_skills(db, user.id, username, [], fetch_status="failed")
            return state
        save_github_skills(db, user.id, username, github_skills, fetch_status="success")
    else:
        metadata = get_or_create_metadata(db, user.id)
        github_skills = metadata.extracted_github_skills or []

    state["extracted_skills"] = _merge_skill_sources(state["extracted_skills"], github_skills)
    state["user_profile"] = _build_user_profile(state["extracted_skills"])
    return state


def _manual_skills_as_matches(db: Session, user: User) -> list[dict]:
    """Converts a user's manually-added skills (UserSkill rows with
    source="manual_input", added via POST /profile/skills -- see
    _render_skill_management_section() in streamlit_app.py) into the same
    match-dict shape resume/GitHub skills already use, so
    _merge_skill_sources() can fold them into the single unified profile OTT
    scoring consumes. Previously these were saved to UserSkill and displayed
    back to the user on the Onboarding page, but never reached scoring at
    all -- adding a skill by hand had no effect on missing_skills/readiness_score
    (see NOTES.md's Step 9 entry). tier=0/score=confidence*100: a skill the
    user deliberately typed by hand is at least as confident a signal as an
    exact ALIAS_MAP resume match, which is also tier 0."""
    manual_skills = (
        db.query(UserSkill)
        .filter(UserSkill.user_id == user.id, UserSkill.source == "manual_input")
        .all()
    )
    # Normalised the same way every extractor normalises (strip + lower):
    # _merge_skill_sources() and _build_user_profile() dedupe on the exact
    # string, so a typed "Python" next to the resume's "python" used to be
    # scored as two skills. Each got its own share of transport mass, which
    # can split one required skill's supply ~50/50 between them -- and then
    # neither passes the >0.50 dominant-share genuine-match test, so adding
    # a skill you already had could LOWER the genuine-match score.
    # Empty names (whitespace only) are dropped rather than scored.
    return [
        {
            "skill": skill.skill_name.strip().lower(),
            "tier": 0,
            "method": "manual_input",
            "score": (skill.confidence or 1.0) * 100,
            "in_vocabulary": True,
            "source": "manual",
        }
        for skill in manual_skills
        if skill.skill_name and skill.skill_name.strip()
    ]


@stage("enrich_with_manual_skills")
def enrich_with_manual_skills_tool(state: PipelineState, db: Session, user: User) -> PipelineState:
    """Cached-path only, mirrors enrich_with_github_skills_tool()'s db/user-
    taking shape. A no-op if the user has no manually-added skills -- state
    is left exactly as the prior stage produced it. Merges manual skills into
    state["extracted_skills"]/["user_profile"] in place, same as GitHub, so
    OTT scoring sees one unified profile regardless of source."""
    manual_skills = _manual_skills_as_matches(db, user)
    if not manual_skills:
        return state

    state["extracted_skills"] = _merge_skill_sources(state["extracted_skills"], manual_skills)
    state["user_profile"] = _build_user_profile(state["extracted_skills"])
    return state


def _score_catalog_role(target_role: str, skill_names: list[str]) -> tuple[list[dict], object | None]:
    """Single-role product path: resolves target_role's required skills/
    weights from the catalog (get_role_skills_and_weights() -- the only
    implemented skill-list source today, see NOTES.md's Step 5 entry on the
    deferred manual-add stub) and scores them via the catalog-agnostic
    score_role_for_user(), not evaluate_roles_ott() -- that function stays
    reserved for the paper's catalog-wide benchmark (see NOTES.md's Step 6
    entry). Mirrors evaluate_roles_ott(target_role=...)'s own resolution
    exactly (same is_curated_role()/resolve_soc_code() branch, same
    get_role_skills_and_weights() call), so results are bit-identical --
    verified by tests/test_ott_regression.py's product-vs-paper check.

    Returns ([], None) for an unresolvable target_role, same as
    evaluate_roles_ott(). Otherwise returns the single-entry ranking plus the
    TransportSolution behind it, so _populate_gap_analysis() can derive
    missing skills and genuine matches from this plan instead of solving the
    same problem twice more."""
    if is_curated_role(target_role):
        soc_code = None
    else:
        soc_code = resolve_soc_code(target_role)
        if soc_code is None:
            return [], None

    required_skills, importance_weights = get_role_skills_and_weights(target_role, soc_code)
    result, solution = score_role_for_user_with_solution(
        target_role, required_skills, skill_names, importance_weights,
        reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS,
    )
    return [result], solution


def _populate_gap_analysis(
    state: PipelineState,
    skill_names: list[str],
    ranked_roles: list[dict],
    solution: object | None = None,
) -> PipelineState:
    """Shared by both the uncached and cached rank/gap stages so the two
    paths can never drift apart on how missing_skills/genuine_match_count
    get computed.

    `solution` is the TransportSolution the caller already built for the top
    role, when it has one (the single-target-role path does). Missing skills
    and genuine matches are both read off that same plan. Without it -- the
    full-catalog path, or a ranking served from the ott_results cache -- one
    plan is built here and shared between the two, rather than each rebuilding
    its own."""
    state["ranked_roles"] = ranked_roles

    if not ranked_roles:
        state["_raw_skill_gaps"] = []
        state["missing_skills"] = []
        state["genuine_match_count"] = 0
        state["genuine_fit_score"] = 0.0
        return state

    top_role = ranked_roles[0]["role"]
    # Raw evaluate_roles_ott() output, kept for debugging only -- every
    # required skill's fulfillment_ratio with no thresholding, same data the
    # dashboard used to expose before it was fixed to use the two functions
    # below instead.
    state["_raw_skill_gaps"] = ranked_roles[0]["skill_gaps"]

    # One transport plan, read twice. These two functions and the role scoring
    # above all solve the identical problem for the top role at identical
    # reg/tau/num_iters, so before this the plan was built three times per run
    # to produce one answer. Reusing it changes no output -- that is what
    # tests/test_ott_regression.py's golden baselines exist to prove.
    if solution is None or not solution.matches(top_role, skill_names):
        solution = build_role_transport_solution(
            top_role, skill_names, reg=OTT_REG, tau=OTT_TAU, num_iters=OTT_NUM_ITERS
        )

    # get_ott_missing_skills_for_role/count_genuine_skill_matches: cost-ordered,
    # fulfillment_threshold=0.90-filtered missing skills, and a genuine
    # dominant-close-match count -- not the raw, undifferentiated gap list.
    missing_skills = get_ott_missing_skills_for_role(top_role, skill_names, solution=solution)
    genuine_matches = count_genuine_skill_matches(top_role, skill_names, solution=solution)
    genuine_skill_names = {match["skill"] for match in genuine_matches}
    state["genuine_match_count"] = len(genuine_matches)
    # Learning priority: re-order the missing skills by estimated gain to the
    # genuine-fit score (importance-weighted, see prioritize_missing_skills()).
    # Everything downstream -- the UI list, the report's top 10, the
    # course/cert lookup, the agent's observation -- reads this order. The
    # underlying get_ott_missing_skills_for_role() keeps its worst-covered-
    # first order for the paper path and its golden tests.
    state["missing_skills"] = prioritize_missing_skills(solution, missing_skills, genuine_skill_names)
    # The headline score: the raw readiness_score (still in ranked_roles[0])
    # with every non-genuine skill's credit removed -- see
    # genuine_fit_score_from_solution(). Read off the same plan as the two
    # lines above, so the count and the score can never disagree about which
    # skills are genuine.
    state["genuine_fit_score"] = genuine_fit_score_from_solution(solution, genuine_skill_names)
    return state


@stage("analyze_gaps_and_rank_roles")
def analyze_gaps_and_rank_roles_tool(state: PipelineState) -> PipelineState:
    skill_names = state["user_profile"].get("skill_names", [])
    target_role = state.get("target_role")
    # target_role=None (the default) preserves the original rank-all-42
    # catalog-wide behavior via the paper's evaluate_roles_ott(); a specific
    # name goes through the product path (_score_catalog_role()) instead --
    # see NOTES.md's Step 6 entry for why evaluate_roles_ott() itself no
    # longer handles the single-role case.
    solution = None
    if target_role:
        ranked_roles, solution = _score_catalog_role(target_role, skill_names)
    else:
        ranked_roles = evaluate_roles_ott(skill_names)
    return _populate_gap_analysis(state, skill_names, ranked_roles, solution)


def _get_cached_or_fresh_ott_ranking(db: Session, user: User, skill_names: list[str]) -> list[dict]:
    """Full-catalog OTT ranking, cached against this user's UserMetadata.
    Only used for the no-target_role case (e.g. run_pipeline()'s uncached
    path, or future catalog-wide research use) -- the product's single-role
    flow scores just the requested role directly instead, via
    _score_catalog_role() in the caller below. Reuses the existing,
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
    target_role = state.get("target_role")

    solution = None
    if target_role:
        # Score only the requested role via the product path --
        # _score_catalog_role() already returns [] for an unresolvable
        # target_role, so no separate validity check is needed here. It also
        # hands back the transport plan it just solved, which is the one
        # _populate_gap_analysis() would otherwise rebuild.
        ranked_roles, solution = _score_catalog_role(target_role, skill_names)
    else:
        ranked_roles = _get_cached_or_fresh_ott_ranking(db, user, skill_names)

    return _populate_gap_analysis(state, skill_names, ranked_roles, solution)


@stage("fetch_jobs_and_courses")
def fetch_jobs_and_courses_tool(state: PipelineState) -> PipelineState:
    top_role = state["ranked_roles"][0]["role"] if state["ranked_roles"] else None
    state["recommended_jobs"] = scrape_jobs(top_role) if top_role else []

    # Deterministic skill-resource lookup (Step 8) driven off missing_skills
    # -- same worst-first list Step 7 already computes, not a fresh scrape or
    # role-keyed lookup, so this covers curated roles too (see
    # skill_resources.py's docstring for why role-keyed onet_certifications.csv
    # doesn't). Split by resource_type into the two separate state fields the
    # frontend/report already expect.
    resources = get_resources_for_missing_skills(state["missing_skills"])
    state["recommended_certifications"] = [
        r for r in resources if r["resource_type"] == "certification"
    ]
    state["recommended_courses"] = [r for r in resources if r["resource_type"] == "course"]
    return state


# How many missing skills the report names: the same ten the Recommendation
# page shows (frontend-react/app/recommendation/page.tsx, .slice(0, 10)).
# state["missing_skills"] is sorted by learning priority (estimated gain to the
# genuine-fit score, see prioritize_missing_skills()), so these are the ten
# most valuable to close. Listing all of them (often 25+, including O*NET tools such as
# video-editing software for web roles) made the report disagree with the
# page it sits on.
REPORT_MISSING_SKILLS_LIMIT = 10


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
    # The genuine-match score, not ranked_roles[0]["readiness_score"]: it is
    # the number the UI shows as "best fit", and the report must quote the
    # same number the user is looking at.
    best_fit_percent = (
        f"{state.get('genuine_fit_score', 0.0) * 100:.3f}" if ranked_roles else None
    )

    return {
        "top_recommended_role": top_role,
        "best_fit_percent": best_fit_percent,
        "genuine_match_count": state.get("genuine_match_count", 0),
        # Plain skill names only, in learning-priority order
        # (state["missing_skills"] is pre-sorted by prioritize_missing_skills()).
        # fulfillment_ratio is deliberately NOT handed to the LLM: it's an
        # internal embedding-transport coverage signal, and including it led to
        # reports verbalizing it as "kubernetes - fulfillment ratio 0.759" -- a
        # raw internal number the user shouldn't see. state["missing_skills"]
        # itself keeps the ratio untouched for the API response, debug views,
        # and the deterministic "Missing Skills" pills in the frontend.
        "missing_skills": [
            m["skill"] for m in (state.get("missing_skills") or [])[:REPORT_MISSING_SKILLS_LIMIT]
        ],
        "job_listings": state.get("recommended_jobs") or [],
        "recommended_courses": state.get("recommended_courses") or [],
        "recommended_certifications": state.get("recommended_certifications") or [],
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
    # the same recommended_jobs/recommended_certifications/recommended_courses
    # the Groq path would have used (via _build_synthesis_payload), so the
    # fallback report doesn't silently drop data that was actually computed
    # this run.
    ranked_roles = state.get("ranked_roles") or []
    top_role = ranked_roles[0]["role"] if ranked_roles else "your target role"
    # Same headline number the UI and the Groq payload use.
    readiness_score = state.get("genuine_fit_score", 0.0) if ranked_roles else 0.0
    missing_skill_names = [
        m["skill"] for m in (state.get("missing_skills") or [])[:REPORT_MISSING_SKILLS_LIMIT]
    ]
    user_skill_names = state.get("user_profile", {}).get("skill_names", [])
    recommended_resources = (
        (state.get("recommended_certifications") or []) + (state.get("recommended_courses") or [])
    )

    report_result = generate_career_readiness_report(
        top_role,
        readiness_score,
        missing_skill_names,
        user_skill_names,
        job_listings=state.get("recommended_jobs") or [],
        recommended_resources=recommended_resources,
    )
    state["final_report"] = report_result["report"]
    state["report_source"] = "ollama" if report_result["is_ai_generated"] else "fallback_template"
    return state


def run_pipeline(resume_file: bytes, target_role: str | None = None) -> PipelineState:
    state = create_initial_state(resume_file, target_role)
    state = _extract_resume_into(state)
    state = analyze_gaps_and_rank_roles_tool(state)
    state = fetch_jobs_and_courses_tool(state)
    state = synthesize_report(state)
    return state


def run_pipeline_cached(
    db: Session,
    user: User,
    resume_pdf_bytes: bytes | None,
    target_role: str | None = None,
    force_github_refresh: bool = False,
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
        # Skills cached by an older extractor (including the basic-matcher-only
        # results the upload route used to store) must not be scored as if
        # current. With no file to re-extract from, ask for one.
        if metadata.extractor_version != EXTRACTOR_VERSION:
            raise NoCachedResumeError(
                f"Cached skills for user_id={user.id} came from extractor version "
                f"{metadata.extractor_version}, current is {EXTRACTOR_VERSION}; re-upload needed"
            )
        logger.info("stage=parse_resume status=skipped reason=no_file_given_using_cache")
        logger.info("stage=extract_and_profile status=skipped reason=no_file_given_using_cache")
        state["extracted_skills"] = metadata.extracted_skills or []
        state["extracted_certifications"] = metadata.extracted_certifications or []
        state["extracted_education"] = metadata.extracted_education or []
        state["user_profile"] = _build_user_profile(state["extracted_skills"])
    else:
        resume_hash = compute_resume_hash(resume_pdf_bytes)
        if needs_skill_reextraction(db, user.id, resume_hash):
            state = _extract_resume_into(state)
            if not state["stage_errors"]:
                _save_resume_extraction(db, user.id, resume_hash, state)
        else:
            logger.info("stage=parse_resume status=skipped reason=cached")
            logger.info("stage=extract_and_profile status=skipped reason=cached")
            metadata = get_or_create_metadata(db, user.id)
            state["extracted_skills"] = metadata.extracted_skills or []
            state["extracted_certifications"] = metadata.extracted_certifications or []
            state["extracted_education"] = metadata.extracted_education or []
            state["user_profile"] = _build_user_profile(state["extracted_skills"])

    # After state["extracted_skills"] is finalized as resume-only data (every
    # branch above lands here) -- merges in GitHub-derived skills if the user
    # has set a username, a no-op otherwise. Deliberately outside the
    # if/else above rather than duplicated into each branch, since it applies
    # uniformly regardless of which resume-caching path was taken.
    # force_github_refresh (from the "Resync GitHub" UI action) bypasses the
    # 24h TTL in needs_github_refetch().
    state = enrich_with_github_skills_tool(
        state, db, user, force_github_refresh=force_github_refresh
    )
    # Same reasoning, for manually-added skills (Step 9) -- a no-op if the
    # user hasn't added any.
    state = enrich_with_manual_skills_tool(state, db, user)

    state = _analyze_gaps_and_rank_roles_cached_tool(state, db, user)
    state = fetch_jobs_and_courses_tool(state)
    state = synthesize_report(state)
    return state


# --- ReAct orchestration loop (additive, alongside run_pipeline()/
# run_pipeline_cached() above -- neither is modified or replaced) ---
#
# The LLM (Groq) may only decide WHICH of the 8 tools below to call next and
# in what order -- genuine ReAct-style reasoning over pipeline state. Its
# outcome-changing decisions are about GitHub evidence. First, whether it is
# worth gathering at all:
# compute_readiness first scores resume (+ manual) skills only and reports
# coverage, the missing skills, and what a GitHub fetch would cost; the model
# then chooses whether to call enrich_with_github and re-score. When the
# GitHub data is cached, it can also probe freshness cheaply
# (check_github_freshness, one API call) and decide whether a full
# refresh_github re-fetch is worth it -- the agentic replacement for the
# manual 'Resync GitHub' button. It can
# never influence skill matching, importance weights, OTT hyperparameters, or
# anything inside the transport-plan computation. Every tool schema is
# zero-parameter (no reg/tau/num_iters/target_role or any other field), and
# _dispatch_react_tool() never parses or reads the model's tool-call
# arguments for dispatch -- each handler below calls the existing stage
# function(s) using only state/db/user from pipeline context. That is the
# actual enforcement mechanism: there is no code path from "parsed LLM
# tool-call arguments" to compute_readiness's evaluate_roles_ott() call, not
# just an omitted schema field.

REACT_MODEL = GROQ_MODEL

REACT_SYSTEM_PROMPT = """You are the orchestration agent for an AI-based career growth pipeline.
You do not parse resumes, extract skills, or compute role-readiness scores yourself -- \
that work is done by existing, independently-tested tools. Your job is to decide, step by \
step, which tool to call next based on what the tools have returned so far.

Available tools:
- check_cache_status: read-only. Tells you whether this user's extracted resume skills are \
already cached and valid, or whether the resume would be re-parsed.
- reparse_resume: parses the uploaded resume PDF into an extracted skill list (resume + \
manually-added skills; GitHub is NOT included). Use when skills aren't cached or the resume \
has changed.
- compute_readiness: scores the user's CURRENT skill profile against the target role with a \
fixed optimal-transport engine. Reports how many required skills are genuinely matched, which \
are missing, whether GitHub evidence is included, and what a GitHub fetch would cost. Loads \
resume skills itself if needed, so it is always safe to call. Call it again after the skill \
profile changes.
- enrich_with_github: adds skills inferred from the user's public GitHub repos (repo names, \
primary languages, READMEs). Uses cached GitHub data when it is valid (no API call); otherwise \
fetches live (slower, uses rate-limit budget). Unavailable if the user has no GitHub username.
- check_github_freshness: cheap (1 API call), read-only. When cached GitHub data exists, shows \
which repos were pushed since it was fetched, with their language and description.
- refresh_github: expensive full re-fetch of GitHub (1 + one API call per repo), bypassing the \
cache, then merges it into the profile. Only worth it when check_github_freshness shows new \
pushes that look relevant to the missing skills.
- fetch_market_data: fetches job listings and learning resources for the user's missing \
skills. Requires a compute_readiness result.
- generate_report: writes the final report from the data available. Ends the run.

The key decision is yours: after seeing resume-only readiness, decide whether GitHub evidence \
is worth gathering. Weigh (1) how much of the role is already genuinely covered, (2) whether \
the MISSING skills are the kind a code repository could plausibly evidence (programming \
languages, frameworks, libraries, developer tools) or not (certifications, cloud/admin \
platforms, soft skills, domain knowledge), and (3) the stated cost of fetching. If you enrich \
and the profile changes, re-run compute_readiness before reporting.

If GitHub data is cached and might be out of date, a second decision follows: a cheap \
check_github_freshness tells you whether anything was pushed since the cache. Refresh only if \
there are new pushes AND they look relevant to the missing skills (by repo name, language, or \
description); otherwise the cached data is good enough. Do not refresh blindly.

Before each tool call, state your reasoning in one or two sentences.

You have a limited number of steps. Do not call a tool again without a new reason. If a tool \
fails, choose a different next step or move on to generate_report rather than retrying it \
repeatedly."""

REACT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_cache_status",
            "description": (
                "Read-only. Check whether this user's extracted resume skills are already "
                "cached and valid, or whether the resume would be re-parsed. Use this to "
                "decide whether reparse_resume is necessary."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reparse_resume",
            "description": (
                "Parse the user's uploaded resume PDF into an extracted skill list "
                "(resume + manually-added skills; GitHub is not included). Use when skills "
                "aren't already cached, or when the resume has genuinely changed."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_readiness",
            "description": (
                "Score the user's CURRENT skill profile against the target role fixed for "
                "this session, using the system's fixed optimal-transport scoring engine. "
                "Reports genuine-match coverage, the missing skills, whether GitHub evidence "
                "is included, and what a GitHub fetch would cost. Takes no parameters -- the "
                "scoring algorithm and the target role are not configurable by you. Loads "
                "resume skills itself if needed, so it is always safe to call. Call it again "
                "after the skill profile changes."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enrich_with_github",
            "description": (
                "Add skills inferred from the user's public GitHub repos (repo names, primary "
                "languages, README text) to the skill profile. Worth it when the missing "
                "skills are ones code could evidence (languages, frameworks, libraries, dev "
                "tools); not worth it when coverage is already high or the gaps are "
                "certifications, cloud/admin platforms, or soft skills. Costs time and GitHub "
                "API budget unless cached data exists. If it adds skills, re-run "
                "compute_readiness."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_github_freshness",
            "description": (
                "Cheap, read-only (1 GitHub API call). When cached GitHub data exists, lists "
                "the repos pushed since it was fetched, with language and a short description, "
                "so you can judge whether a full refresh_github is worth its cost."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refresh_github",
            "description": (
                "Expensive: re-fetch the user's GitHub data from scratch (1 + one API call per "
                "repo), bypassing the cache, and merge it into the skill profile in place of "
                "any older GitHub data. Only worth it when check_github_freshness shows new "
                "pushes that look relevant to the missing skills. If it adds skills, re-run "
                "compute_readiness."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_market_data",
            "description": (
                "Fetch real job listings and matched learning resources (certifications/"
                "courses for the user's missing skills) for the current target role. "
                "Requires compute_readiness to have produced a result first."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": (
                "Produce the final career fit report from whatever role-ranking, skill-gap, "
                "and job-listing data is currently available. Calling this tool successfully "
                "ends the run."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def _call_groq_chat(messages: list[dict], api_key: str) -> dict:
    """Single Groq chat-completions turn with tool-calling enabled. Returns
    the raw assistant message dict (role/content/tool_calls) exactly as
    Groq/OpenAI-compatible APIs shape it, so it can be appended straight back
    onto `messages` for the next turn. parallel_tool_calls=False keeps this a
    strictly one-tool-call-per-turn loop, matching run_pipeline_react()'s
    single-tool-per-iteration bookkeeping."""
    response = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": REACT_MODEL,
            "messages": messages,
            "tools": REACT_TOOLS,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        },
        timeout=GROQ_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]


def _react_check_cache_status(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    status = get_cache_status(db, user.id)
    summary = (
        f"resume_cached={status.resume_hash is not None}, "
        f"extracted_skills_populated={status.extracted_skills_populated} "
        f"(count={status.extracted_skills_count}), "
        f"would_reextract_skills={status.would_reextract_skills}, "
        f"ott_results_populated={status.ott_results_populated}, "
        f"would_recompute_ott={status.would_recompute_ott}."
    )
    return state, summary


def _react_reparse_resume(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    if not state["_resume_file_provided"]:
        return state, (
            "No resume file was uploaded in this request -- the cached skills from the user's "
            "last upload are the current resume and are loaded automatically by "
            "compute_readiness. There is nothing to re-parse."
        )

    state = _extract_resume_into(state)

    parse_error = state["stage_errors"].get("parse_resume")
    profile_error = state["stage_errors"].get("extract_and_profile")
    if parse_error or profile_error:
        return state, f"reparse_resume failed: {parse_error or profile_error}"

    resume_hash = compute_resume_hash(state["resume_pdf_bytes"])
    _save_resume_extraction(db, user.id, resume_hash, state)

    # After the resume-only save above -- merges in manually-added skills, same
    # as run_pipeline_cached(). (The manual-skills merge was missing here until
    # Step 11.) GitHub is deliberately NOT merged here: in the agentic path it
    # is the model's decision, via the separate enrich_with_github tool. A
    # fresh parse replaces extracted_skills, so any earlier GitHub merge in
    # this run is gone too.
    state = enrich_with_manual_skills_tool(state, db, user)
    state["github_enriched"] = False

    skill_names = state["user_profile"].get("skill_names", [])
    preview = ", ".join(skill_names[:15]) + ("..." if len(skill_names) > 15 else "")
    return state, f"Parsed resume, extracted {len(skill_names)} skills: {preview}"


def _ensure_skills_loaded(state: PipelineState, db: Session, user: User) -> PipelineState:
    """Guarantees state["user_profile"]/["extracted_skills"] reflect this
    user's resume + manual skills before scoring runs (GitHub is added only
    if the model calls enrich_with_github),
    regardless of which ReAct tool sequence the model chose. A no-op if
    skills are already populated (the model called reparse_resume first, the
    normal/suggested sequence).

    check_cache_status is deliberately read-only and never populates state --
    so a model that reasonably trusts its "cache is valid, no reparse needed"
    message and calls compute_readiness directly would otherwise leave state
    empty here. Confirmed live (Step 11): this crashed score_skills_against_role()
    with an AxisError (np.array([]) from an empty skill list is 1-D, not the
    2-D shape _cosine_distance_matrix() expects) -- not a rare edge case, but
    the second most common real scenario (regenerating against an unchanged
    resume). This is the structural fix: state population no longer lives
    exclusively inside the one tool a cache-hit run is designed to skip.

    Mirrors run_pipeline_cached()'s own cache-hit branch: if valid cached
    skills exist, load them; otherwise parse fresh from
    state["resume_pdf_bytes"] (always present -- run_pipeline_react()
    requires an uploaded file, unlike run_pipeline_cached())."""
    if state["user_profile"].get("skill_names"):
        return state

    metadata = get_or_create_metadata(db, user.id)
    if not state["_resume_file_provided"]:
        # No upload this request: serve the cached resume skills, already
        # validated (present, current extractor version) by
        # _require_cached_resume() before the loop started.
        state["extracted_skills"] = metadata.extracted_skills or []
        state["extracted_certifications"] = metadata.extracted_certifications or []
        state["extracted_education"] = metadata.extracted_education or []
        state["user_profile"] = _build_user_profile(state["extracted_skills"])
        return enrich_with_manual_skills_tool(state, db, user)

    resume_hash = compute_resume_hash(state["resume_pdf_bytes"])
    if metadata.extracted_skills is not None and not needs_skill_reextraction(db, user.id, resume_hash):
        state["extracted_skills"] = metadata.extracted_skills or []
        state["extracted_certifications"] = metadata.extracted_certifications or []
        state["extracted_education"] = metadata.extracted_education or []
        state["user_profile"] = _build_user_profile(state["extracted_skills"])
    else:
        state = _extract_resume_into(state)
        if not state["stage_errors"]:
            _save_resume_extraction(db, user.id, resume_hash, state)

    state = enrich_with_manual_skills_tool(state, db, user)
    return state


# How many missing-skill names compute_readiness shows the model. Enough for
# it to judge what kind of gaps they are (languages vs. certifications etc.)
# without flooding the context on a 25+-gap role.
REACT_MISSING_SKILLS_SHOWN = 12


def _github_username(db: Session, user: User) -> str | None:
    profile = db.query(UserProfile).filter(UserProfile.user_id == user.id).first()
    return profile.github_username if profile else None


def _github_status_note(state: PipelineState, db: Session, user: User) -> str:
    """The cost/availability side of the GitHub decision, as the model sees
    it: is GitHub already in the profile, is it possible at all, and would
    enriching be a free cache read or a live, rate-limited API call. Read-only
    -- uses the same needs_github_refetch() check enrich_with_github_skills_tool
    itself uses, so what the model is told matches what would happen."""
    if state["github_enriched"]:
        return "GitHub evidence: already merged into this profile."

    username = _github_username(db, user)
    if not username:
        return (
            "GitHub evidence: unavailable -- no GitHub username on this profile, "
            "so enrich_with_github would do nothing."
        )

    metadata = get_or_create_metadata(db, user.id)
    if not needs_github_refetch(db, user.id, username):
        fetched_at = metadata.github_data_fetched_at
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        hours = (datetime.now(timezone.utc) - fetched_at).total_seconds() / 3600
        return (
            f"GitHub evidence: NOT included. Username {username!r} has cached GitHub data "
            f"from ~{hours:.0f}h ago ({len(metadata.extracted_github_skills or [])} skills read) "
            "-- enrich_with_github would be a cache read, no API call. If newer work may "
            "matter, check_github_freshness (1 API call) shows whether anything was pushed "
            "since the cache."
        )

    last_failed = (
        " The previous fetch attempt for this user FAILED, so a live fetch may fail again."
        if metadata.github_fetch_status == "failed"
        else ""
    )
    return (
        f"GitHub evidence: NOT included. Username {username!r} has no valid cached data "
        "-- enriching would call the GitHub API live (slower, uses rate-limit budget)."
        f"{last_failed}"
    )


def _score_current_profile(state: PipelineState) -> PipelineState:
    """Scores whatever skill profile is in state right now and records which
    skills that was, so a later tool can detect stale results.

    Deliberately the UNCACHED stage: in the agentic path the same run can
    score twice on different profiles (resume-only, then resume + GitHub).
    The full-catalog ott_results cache (no-target-role case) is keyed on
    skills_extracted_at, not on the skill set, so it would serve the
    resume-only ranking back after a GitHub merge -- and persist a resume-only
    ranking for run_pipeline_cached() to reuse later. With a target role set
    (every Streamlit run) both stages are identical: _score_catalog_role(),
    no cache involved. Same OTT_REG/OTT_TAU/OTT_NUM_ITERS defaults either way."""
    state["stage_errors"].pop("analyze_gaps_and_rank_roles", None)
    state = analyze_gaps_and_rank_roles_tool(state)
    state["_scored_skill_names"] = list(state["user_profile"].get("skill_names", []))
    return state


def _rescore_if_stale(state: PipelineState) -> tuple[PipelineState, str]:
    """Correctness guard, not a decision: if the model changed the skill
    profile (e.g. enrich_with_github added skills) and then skipped straight
    to fetch_market_data/generate_report without re-running
    compute_readiness, re-score first so jobs, resources and the report never
    describe a profile that no longer exists. Returns a note for the tool
    result so the trace shows it happened."""
    if not state["ranked_roles"]:
        return state, ""
    if state["_scored_skill_names"] == state["user_profile"].get("skill_names", []):
        return state, ""
    state = _score_current_profile(state)
    return state, (
        " (The skill profile had changed since the last compute_readiness, so readiness "
        "was re-scored automatically first.)"
    )


def _react_compute_readiness(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    state = _ensure_skills_loaded(state, db, user)

    load_errors = {
        key: value
        for key, value in state["stage_errors"].items()
        if key in ("parse_resume", "extract_and_profile")
    }
    if load_errors and not state["user_profile"].get("skill_names"):
        return state, f"compute_readiness failed: could not load skills -- {load_errors}"

    state = _score_current_profile(state)

    stage_error = state["stage_errors"].get("analyze_gaps_and_rank_roles")
    if stage_error:
        return state, f"compute_readiness failed: {stage_error}"

    ranked_roles = state["ranked_roles"]
    if not ranked_roles:
        return state, "No roles could be ranked -- no extracted skills available yet, or no matching roles."

    top = ranked_roles[0]
    skill_count = len(state["user_profile"].get("skill_names", []))
    sources = "resume + manual + GitHub" if state["github_enriched"] else "resume + manual only"
    scope = (
        f"Target role '{top['role']}'"
        if state.get("target_role")
        else f"Ranked {len(ranked_roles)} roles; top '{top['role']}'"
    )

    required = len(top.get("skill_gaps") or [])
    genuine = state["genuine_match_count"]
    coverage = (
        f"{genuine}/{required} required skills genuinely matched ({genuine / required:.0%})"
        if required
        else f"{genuine} required skills genuinely matched"
    )

    # Names only -- per-skill fulfillment ratios stay out of the model's
    # context, same rule as the synthesis payload (_build_synthesis_payload).
    missing_names = [gap["skill"] for gap in state["missing_skills"]]
    if missing_names:
        missing_text = ", ".join(missing_names[:REACT_MISSING_SKILLS_SHOWN])
        if len(missing_names) > REACT_MISSING_SKILLS_SHOWN:
            missing_text += f", ... (+{len(missing_names) - REACT_MISSING_SKILLS_SHOWN} more)"
    else:
        missing_text = "none"

    return state, (
        f"{scope}, scored on {skill_count} skills ({sources}). "
        f"Coverage: {coverage}; genuine-match best fit={state['genuine_fit_score']:.2f}. "
        f"Missing skills, highest learning priority first: {missing_text}. "
        f"{_github_status_note(state, db, user)}"
    )


def _merge_github_into_profile(
    state: PipelineState, db: Session, user: User, *, force: bool, tool_name: str
) -> tuple[PipelineState, str]:
    """Shared body of enrich_with_github (force=False: serve the 24h cache if
    valid) and refresh_github (force=True: bypass it, the same
    force_github_refresh path the 'Resync GitHub' button uses). Both reuse the
    existing enrich_with_github_skills_tool() unchanged -- same TTL cache, same
    failed-fetch bookkeeping, same _merge_skill_sources() merge. What's new is
    only that the model decides whether, and how freshly, it runs. Reports
    which skill NAMES were new so the model can judge whether to re-score."""
    username = _github_username(db, user)
    if not username:
        return state, (
            "No GitHub username on this user's profile -- nothing to fetch. "
            "The resume-based results stand."
        )

    before = set(state["user_profile"].get("skill_names", []))

    if state["github_enriched"]:
        # A refresh after an earlier (cached) merge this run: rebuild the
        # resume + manual base first, so the profile ends up as base + FRESH
        # GitHub rather than base + stale GitHub + fresh GitHub.
        state["extracted_skills"] = []
        state["user_profile"] = {}
        state["github_enriched"] = False
        state = _ensure_skills_loaded(state, db, user)

    state["stage_errors"].pop("enrich_with_github_skills", None)
    state = enrich_with_github_skills_tool(state, db, user, force_github_refresh=force)

    error = state["stage_errors"].get("enrich_with_github_skills")
    if error:
        return state, (
            f"{tool_name} failed: {error}. GitHub evidence not merged; "
            "the resume-based results stand."
        )

    state["github_enriched"] = True
    source = "freshly re-fetched" if force else "merged"
    added = sorted(set(state["user_profile"].get("skill_names", [])) - before)
    if not added:
        return state, (
            f"GitHub ({username!r}) {source}, but it added no skills beyond the previous profile. "
            "The current readiness results remain valid."
        )

    preview = ", ".join(added[:15]) + ("..." if len(added) > 15 else "")
    return state, (
        f"GitHub ({username!r}) {source}: {len(added)} new skill(s): {preview}. The skill "
        "profile changed, so the current readiness results are stale -- re-run compute_readiness."
    )


def _react_enrich_with_github(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    """The agent's first GitHub choice: whether GitHub evidence is worth
    adding at all, after seeing resume-only coverage. Serves the 24h cache
    when it's valid (the cost the model was told in _github_status_note)."""
    state = _ensure_skills_loaded(state, db, user)
    if state["github_enriched"]:
        return state, (
            "GitHub skills are already merged into this run's profile. "
            "Use refresh_github only if check_github_freshness shows newer pushes."
        )
    return _merge_github_into_profile(state, db, user, force=False, tool_name="enrich_with_github")


# How many recently-pushed repos check_github_freshness asks GitHub for --
# one request either way; enough to see whether recent work is relevant.
GITHUB_FRESHNESS_PROBE_SIZE = 5
# Cap on a repo description shown to the model -- context for relevance,
# not a channel for arbitrary user-written text.
GITHUB_DESCRIPTION_MAX_CHARS = 80


def _hours_ago(moment: datetime) -> float:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - moment).total_seconds() / 3600


def _react_check_github_freshness(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    """The agent's cheap look before an expensive re-fetch -- this is what
    replaces the manual 'Resync GitHub' button in agentic mode. ONE GitHub
    request (fetch_recent_pushes) vs. a full fetch's 1 + one README call per
    repo. Compares each repo's last push with when the cached GitHub data was
    fetched, and reports which repos changed since -- with language and a
    short description, so the model can judge whether that new work is
    relevant to the missing skills before paying for refresh_github.
    Read-only: changes no state."""
    username = _github_username(db, user)
    if not username:
        return state, "No GitHub username on this user's profile -- nothing to check."

    metadata = get_or_create_metadata(db, user.id)
    has_valid_cache = not needs_github_refetch(db, user.id, username)
    if not has_valid_cache:
        return state, (
            "There is no valid cached GitHub data for this user (never fetched, username changed, "
            "expired, or last fetch failed), so enrich_with_github would already fetch live -- "
            "a freshness check adds nothing."
        )

    try:
        recent = fetch_recent_pushes(username, limit=GITHUB_FRESHNESS_PROBE_SIZE)
    except GitHubFetchError as exc:
        return state, (
            f"check_github_freshness failed ({exc.kind}): {exc}. Freshness unknown; the cached "
            "GitHub data is still usable via enrich_with_github."
        )

    cache_hours = _hours_ago(metadata.github_data_fetched_at)
    fetched_at = metadata.github_data_fetched_at
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=timezone.utc)

    changed = []
    for repo in recent:
        if not repo.get("pushed_at"):
            continue
        pushed_at = datetime.fromisoformat(repo["pushed_at"].replace("Z", "+00:00"))
        if pushed_at > fetched_at:
            description = (repo.get("description") or "").strip()
            if len(description) > GITHUB_DESCRIPTION_MAX_CHARS:
                description = description[:GITHUB_DESCRIPTION_MAX_CHARS].rstrip() + "..."
            detail = ", ".join(
                part for part in (
                    f"pushed ~{_hours_ago(pushed_at):.0f}h ago",
                    repo.get("language") or "",
                    f'"{description}"' if description else "",
                ) if part
            )
            changed.append(f"'{repo['name']}' ({detail})")

    if not changed:
        return state, (
            f"Cached GitHub data for {username!r} is ~{cache_hours:.0f}h old and no repo has been "
            "pushed since -- the cache is current. A refresh would cost a full re-fetch for "
            "nothing new; enrich_with_github (cache read) is enough."
        )

    return state, (
        f"Cached GitHub data for {username!r} is ~{cache_hours:.0f}h old. {len(changed)} repo(s) "
        f"pushed since then: {'; '.join(changed)}. refresh_github would re-fetch everything "
        "(1 + one call per repo) to pick this up."
    )


def _react_refresh_github(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    """Full re-fetch bypassing the 24h cache -- the agentic counterpart to the
    'Resync GitHub & Regenerate' button. Worth it only when
    check_github_freshness found relevant new pushes; the model decides."""
    state = _ensure_skills_loaded(state, db, user)
    return _merge_github_into_profile(state, db, user, force=True, tool_name="refresh_github")


def _react_fetch_market_data(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    state, rescore_note = _rescore_if_stale(state)
    state = fetch_jobs_and_courses_tool(state)

    stage_error = state["stage_errors"].get("fetch_jobs_and_courses")
    if stage_error:
        return state, f"fetch_market_data failed: {stage_error}{rescore_note}"

    top_role = state["ranked_roles"][0]["role"] if state["ranked_roles"] else None
    if not top_role:
        return state, "No top-ranked role available yet -- nothing to search job listings for."
    return state, f"Found {len(state['recommended_jobs'])} job listing(s) for '{top_role}'.{rescore_note}"


def _react_generate_report(state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    state, rescore_note = _rescore_if_stale(state)
    state = synthesize_report(state)

    stage_error = state["stage_errors"].get("synthesize_report")
    if stage_error:
        return state, f"generate_report failed: {stage_error}{rescore_note}"

    return state, (
        f"Report generated via '{state['report_source']}' "
        f"({len(state['final_report'])} chars).{rescore_note}"
    )


_REACT_TOOL_HANDLERS = {
    "check_cache_status": _react_check_cache_status,
    "reparse_resume": _react_reparse_resume,
    "compute_readiness": _react_compute_readiness,
    "enrich_with_github": _react_enrich_with_github,
    "check_github_freshness": _react_check_github_freshness,
    "refresh_github": _react_refresh_github,
    "fetch_market_data": _react_fetch_market_data,
    "generate_report": _react_generate_report,
}


def _dispatch_react_tool(tool_name: str, state: PipelineState, db: Session, user: User) -> tuple[PipelineState, str]:
    """Executes one ReAct tool call by name, using only pipeline-context
    values (state/db/user) -- deliberately never reads the model's parsed
    tool-call arguments, since every tool schema is zero-parameter and every
    handler above ignores whatever the model sent. Mirrors @stage's
    catch-and-record behavior for the (rare) handler that isn't itself
    @stage-wrapped: an exception here is caught, recorded into
    state["stage_errors"], and turned into an error string fed back to the
    model instead of propagating and crashing the whole request."""
    handler = _REACT_TOOL_HANDLERS.get(tool_name)
    if handler is None:
        return state, f"error: unknown tool '{tool_name}'"

    try:
        return handler(state, db, user)
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        state["stage_errors"][f"react:{tool_name}"] = error_message
        logger.info("stage=react:%s status=failed error=%s", tool_name, error_message)
        return state, f"error: tool '{tool_name}' failed -- {error_message}"


# Cap on the per-step reasoning text kept in react_trace -- enough for the UI
# to show why a step was chosen, not a full chain of thought.
REACT_REASONING_MAX_CHARS = 600


def _assistant_reasoning(assistant_message: dict) -> str:
    """The model's stated reason for its tool call, for the trace/UI. The
    system prompt asks for a one-or-two-sentence rationale in `content`;
    gpt-oss on Groq may instead (or also) return its reasoning in a separate
    `reasoning` field, used as the fallback. Empty string if neither."""
    text = (assistant_message.get("content") or assistant_message.get("reasoning") or "").strip()
    if len(text) > REACT_REASONING_MAX_CHARS:
        text = text[:REACT_REASONING_MAX_CHARS].rstrip() + "..."
    return text


def run_pipeline_react(
    db: Session,
    user: User,
    resume_pdf_bytes: bytes | None,
    target_role: str | None = None,
    max_iterations: int = 12,
) -> PipelineState:
    """ReAct-style variant of run_pipeline_cached(): Groq decides which of
    the 8 tools above to call next, based on tool results fed back into the
    conversation, instead of the hardcoded stage order. See the module
    comment above REACT_MODEL for the OTT-opacity guarantee this preserves.

    Terminates when generate_report is called successfully, or after
    max_iterations tool calls (default 12 -- the longest sensible path, cache
    check -> reparse -> score -> check_github_freshness -> refresh_github ->
    re-score -> market data -> report, is 8) -- whichever comes first. If the
    cap is hit without a report, generate_report is force-called once on
    whatever partial state exists, so this function always returns a
    final_report (possibly a degraded one), never an empty-handed result.

    resume_pdf_bytes=None means no upload this request: the agent works from
    the user's cached resume skills (same contract as run_pipeline_cached()),
    and reparse_resume reports there is nothing to re-parse.

    Raises MissingGroqApiKeyError immediately, before any tool runs, if
    GROQ_API_KEY isn't set; NoCachedResumeError if no file is given and
    nothing valid is cached; and AgentLLMUnavailableError if the Groq call
    fails before any readiness result exists. run_pipeline_agentic() turns
    all but the second into a fallback to the fixed pipeline."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise MissingGroqApiKeyError(
            "GROQ_API_KEY is not set -- the ReAct loop requires Groq for its tool-selection "
            "reasoning and has no fallback provider for that decision-making role."
        )

    if resume_pdf_bytes is None:
        _require_cached_resume(db, user)

    state = create_initial_state(resume_pdf_bytes or b"", target_role)
    state["_resume_file_provided"] = resume_pdf_bytes is not None
    messages: list[dict] = [{"role": "system", "content": REACT_SYSTEM_PROMPT}]
    report_generated = False

    for iteration in range(1, max_iterations + 1):
        try:
            assistant_message = _call_groq_chat(messages, api_key)
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            state["stage_errors"]["react:groq_call"] = error_message
            logger.info("stage=react_loop status=groq_call_failed iteration=%d error=%s", iteration, error_message)
            if not state["ranked_roles"]:
                raise AgentLLMUnavailableError(error_message) from exc
            break

        messages.append(assistant_message)
        tool_calls = assistant_message.get("tool_calls") or []

        if not tool_calls:
            # Model responded in plain text instead of calling a tool -- nudge
            # it back toward tool use rather than silently ending the run here,
            # since only generate_report is allowed to end it.
            messages.append({
                "role": "user",
                "content": (
                    "Please continue by calling one of the available tools. "
                    "Call generate_report when you are ready to finish."
                ),
            })
            continue

        tool_call = tool_calls[0]
        tool_name = tool_call["function"]["name"]
        raw_arguments = tool_call["function"].get("arguments", "{}")

        state, result_summary = _dispatch_react_tool(tool_name, state, db, user)

        state["react_trace"].append({
            "iteration": iteration,
            "tool_name": tool_name,
            "args": raw_arguments,
            "reasoning": _assistant_reasoning(assistant_message),
            "result_summary": result_summary,
        })

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": result_summary,
        })

        if tool_name == "generate_report" and not state["stage_errors"].get("synthesize_report"):
            report_generated = True
            break

    if not report_generated:
        logger.info("stage=react_loop status=max_iterations_or_error_reached forcing_generate_report")
        state, result_summary = _dispatch_react_tool("generate_report", state, db, user)
        state["react_trace"].append({
            "iteration": len(state["react_trace"]) + 1,
            "tool_name": "generate_report",
            "args": "{}",
            "result_summary": result_summary,
            "forced": True,
        })

    return state


def _require_cached_resume(db: Session, user: User) -> None:
    """Same no-file preconditions as run_pipeline_cached(): cached skills and
    a resume hash must exist, from the current extractor version."""
    metadata = get_or_create_metadata(db, user.id)
    if metadata.extracted_skills is None or metadata.resume_hash is None:
        raise NoCachedResumeError(
            f"No cached resume/skills for user_id={user.id}; a file must be uploaded"
        )
    if metadata.extractor_version != EXTRACTOR_VERSION:
        raise NoCachedResumeError(
            f"Cached skills for user_id={user.id} came from extractor version "
            f"{metadata.extractor_version}, current is {EXTRACTOR_VERSION}; re-upload needed"
        )


def run_pipeline_agentic(
    db: Session,
    user: User,
    resume_pdf_bytes: bytes | None,
    target_role: str | None = None,
) -> tuple[PipelineState, dict]:
    """The default recommendation path: the ReAct agent, with an automatic
    fallback to the fixed run_pipeline_cached() sequence when the agent's LLM
    can't run at all (no GROQ_API_KEY, or Groq failing before any result).
    Returns (state, orchestration) where orchestration is
    {"mode": "agent" | "standard_fallback", "reason": str | None} so the UI
    can say which one produced the result.

    NoCachedResumeError propagates from either path unchanged -- that's a
    user problem (upload a resume), not an agent outage."""
    try:
        state = run_pipeline_react(db, user, resume_pdf_bytes, target_role)
        return state, {"mode": "agent", "reason": None}
    except (MissingGroqApiKeyError, AgentLLMUnavailableError) as exc:
        reason = (
            "GROQ_API_KEY is not configured"
            if isinstance(exc, MissingGroqApiKeyError)
            else f"the agent's LLM call failed ({exc})"
        )
        logger.info("stage=agentic status=fallback_to_standard reason=%s", reason)
        state = run_pipeline_cached(db, user, resume_pdf_bytes, target_role)
        return state, {"mode": "standard_fallback", "reason": reason}

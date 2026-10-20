import hashlib
import inspect
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.models.models import UserMetadata
from app.services.recommender import evaluate_roles_ott
from app.services.skill_extractor import EXTRACTOR_VERSION

# Read out of evaluate_roles_ott()'s own signature rather than hardcoding
# reg/tau/num_iters here, so get_cache_status()'s dry-run check can't
# silently drift from whatever the live pipeline actually uses.
_ott_defaults = inspect.signature(evaluate_roles_ott).parameters
_DEFAULT_OTT_REG = _ott_defaults["reg"].default
_DEFAULT_OTT_TAU = _ott_defaults["tau"].default
_DEFAULT_OTT_NUM_ITERS = _ott_defaults["num_iters"].default


def get_or_create_metadata(db: Session, user_id: int) -> UserMetadata:
    metadata = db.query(UserMetadata).filter(UserMetadata.user_id == user_id).first()
    if metadata is None:
        metadata = UserMetadata(user_id=user_id)
        db.add(metadata)
        db.commit()
        db.refresh(metadata)

    return metadata


def compute_resume_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def needs_skill_reextraction(db: Session, user_id: int, new_resume_hash: str) -> bool:
    metadata = get_or_create_metadata(db, user_id)
    return (
        metadata.resume_hash is None
        or metadata.resume_hash != new_resume_hash
        or metadata.extractor_version != EXTRACTOR_VERSION
    )


def save_extracted_skills(
    db: Session,
    user_id: int,
    resume_hash: str,
    extracted_skills: list,
) -> UserMetadata:
    metadata = get_or_create_metadata(db, user_id)
    metadata.resume_hash = resume_hash
    metadata.extracted_skills = extracted_skills
    metadata.skills_extracted_at = datetime.now(timezone.utc)
    metadata.extractor_version = EXTRACTOR_VERSION

    db.commit()
    db.refresh(metadata)
    return metadata


def save_extracted_certifications(
    db: Session,
    user_id: int,
    certifications: list,
) -> UserMetadata:
    """Persists resume-derived certifications (en_cv_info_extr NER, see
    certification_extractor.py) to UserMetadata.extracted_certifications.

    Wired into pipeline.py's save call sites (alongside save_extracted_skills())
    after a real-fixture spot-check confirmed zero false positives across every
    synthetic and real test case run to date, with recall around 60% on a
    realistic multi-certification resume (worse on comma-listed certs, better
    on standalone/bulleted ones) -- see NOTES.md's certification-extraction
    known-issues section for the full findings. Accepted as "useful
    supplementary data with visible limitations," not production-grade
    precision -- certifications don't feed OTT scoring, so this is the one
    deliberately non-deterministic/imperfect component in the pipeline.
    """
    metadata = get_or_create_metadata(db, user_id)
    metadata.extracted_certifications = certifications

    db.commit()
    db.refresh(metadata)
    return metadata


def save_extracted_education(
    db: Session,
    user_id: int,
    education: list,
) -> UserMetadata:
    """Persists resume-derived education entries (deterministic date-anchor
    segmentation, see extract_education_section() in section_extractor.py)
    to UserMetadata.extracted_education.

    Deliberately not to be confused with UserProfile.education, a
    manually-typed form field unrelated to resume parsing. UserMetadata holds
    only derived data now, so that distinction is structural rather than
    something a comment has to carry (see migration 0002). Each entry is {date_start, date_end, raw_text} only, no
    separate institution/degree fields -- see EducationEntry's own comment
    (resume_profile.py) and NOTES.md's Step 3 section for why: real-fixture
    testing showed the title-resolution heuristic produces a wrong value
    (not a missing one) on roughly half of real resumes, so it isn't claimed
    as a clean field. Fully deterministic, unlike certification extraction --
    no non-determinism caveat applies here.
    """
    metadata = get_or_create_metadata(db, user_id)
    metadata.extracted_education = education

    db.commit()
    db.refresh(metadata)
    return metadata


# A user's GitHub profile can change (new repos, edited READMEs, new commits)
# without any action in this app, unlike a resume -- there's no equivalent of
# a file hash to key invalidation off. 24h balances staleness against not
# burning API budget/latency on every pipeline run; force=True (an explicit
# user-triggered refresh) bypasses it. Chosen based on how often a GitHub
# profile realistically changes in ways that matter for skill inference
# (rarely multiple times a day) against the real API cost of re-fetching
# (see github_client.py's docstring for the rate-limit math).
GITHUB_CACHE_TTL = timedelta(hours=24)


def needs_github_refetch(
    db: Session,
    user_id: int,
    username: str,
    force: bool = False,
) -> bool:
    if force:
        return True

    metadata = get_or_create_metadata(db, user_id)
    # Only a fetch that actually succeeded counts as a cache hit. A prior
    # *failed* fetch (rate limit, bad username, network error) also persists
    # extracted_github_skills=[] with a recent github_data_fetched_at -- without
    # this check that empty result would be served as valid for the full 24h
    # TTL with no way to retry, which is exactly the silent-failure bug this
    # guards against. "failed" or NULL (never fetched / pre-Step-12 rows) both
    # force a retry regardless of TTL.
    if metadata.github_fetch_status != "success":
        return True
    if metadata.github_fetched_username != username:
        return True
    if metadata.extracted_github_skills is None or metadata.github_data_fetched_at is None:
        return True

    fetched_at = metadata.github_data_fetched_at
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - fetched_at > GITHUB_CACHE_TTL


def save_github_skills(
    db: Session,
    user_id: int,
    username: str,
    skills: list,
    fetch_status: str = "success",
) -> UserMetadata:
    """Persists GitHub-derived skill matches (repo names + primary languages
    + README text, each run through extract_skills_with_skillner() and
    tagged source="github" -- see github_client.py and
    pipeline.py's _merge_skill_sources()) to
    UserMetadata.extracted_github_skills.

    Deliberately separate from extracted_skills (resume-only) -- see the
    column's own comment in models.py for why. Callers merge this with
    extracted_skills at read time to build the single unified skill profile
    the rest of the pipeline (and OTT scoring) actually consumes.

    fetch_status records whether the fetch that produced `skills` actually
    succeeded ("success") or failed ("failed" -- in which case `skills` is
    typically []). needs_github_refetch() only treats a "success" row as a
    valid cache hit, so a "failed" write here means the next pipeline run
    retries instead of serving the empty list for 24h.
    """
    metadata = get_or_create_metadata(db, user_id)
    metadata.github_fetched_username = username
    metadata.extracted_github_skills = skills
    metadata.github_data_fetched_at = datetime.now(timezone.utc)
    metadata.github_fetch_status = fetch_status

    db.commit()
    db.refresh(metadata)
    return metadata


def needs_ott_recompute(
    db: Session,
    user_id: int,
    current_reg: float,
    current_tau: float,
    current_num_iters: int,
) -> bool:
    metadata = get_or_create_metadata(db, user_id)

    if metadata.ott_results is None:
        return True

    if (
        metadata.skills_extracted_at is not None
        and metadata.ott_computed_at is not None
        and metadata.skills_extracted_at > metadata.ott_computed_at
    ):
        return True

    if (
        metadata.ott_reg != current_reg
        or metadata.ott_tau != current_tau
        or metadata.ott_num_iters != current_num_iters
    ):
        return True

    return False


def save_ott_results(
    db: Session,
    user_id: int,
    ott_results: list,
    reg: float,
    tau: float,
    num_iters: int,
) -> UserMetadata:
    metadata = get_or_create_metadata(db, user_id)
    metadata.ott_results = ott_results
    metadata.ott_computed_at = datetime.now(timezone.utc)
    metadata.ott_reg = reg
    metadata.ott_tau = tau
    metadata.ott_num_iters = num_iters

    db.commit()
    db.refresh(metadata)
    return metadata


@dataclass
class CacheStatus:
    """Framework-agnostic bundle of a user's resume/skills + OTT cache state
    -- same fields the /debug/cache-state API response exposes, but plain
    enough to be called from a future in-process tool (e.g. a ReAct loop
    deciding whether to re-parse/recompute), not just HTTP handlers."""
    resume_hash: str | None
    extractor_version: int | None
    skills_extracted_at: datetime | None
    extracted_skills_populated: bool
    extracted_skills_count: int | None
    ott_results_populated: bool
    ott_results_size_bytes: int | None
    ott_computed_at: datetime | None
    ott_reg: float | None
    ott_tau: float | None
    ott_num_iters: int | None
    would_reextract_skills: bool
    would_recompute_ott: bool
    # GitHub-enrichment cache state -- lets the silent-failure class be
    # diagnosed from /debug/cache-state without opening the DB.
    github_fetched_username: str | None
    github_fetch_status: str | None
    github_data_fetched_at: datetime | None
    github_skills_count: int | None


def get_cache_status(db: Session, user_id: int) -> CacheStatus:
    """Dry-run cache status for `user_id`: what's currently cached, and
    whether re-extraction/recomputation would happen given the metadata's
    own current values -- no side effects, reuses needs_skill_reextraction()/
    needs_ott_recompute() exactly as-is."""
    metadata = get_or_create_metadata(db, user_id)

    ott_results_populated = metadata.ott_results is not None
    ott_results_size_bytes = (
        len(json.dumps(metadata.ott_results).encode("utf-8"))
        if ott_results_populated
        else None
    )

    extracted_skills_populated = metadata.extracted_skills is not None
    extracted_skills_count = (
        len(metadata.extracted_skills) if extracted_skills_populated else None
    )

    github_skills_count = (
        len(metadata.extracted_github_skills)
        if metadata.extracted_github_skills is not None
        else None
    )

    would_reextract_skills = needs_skill_reextraction(db, user_id, metadata.resume_hash)
    would_recompute_ott = needs_ott_recompute(
        db,
        user_id,
        current_reg=_DEFAULT_OTT_REG,
        current_tau=_DEFAULT_OTT_TAU,
        current_num_iters=_DEFAULT_OTT_NUM_ITERS,
    )

    return CacheStatus(
        resume_hash=metadata.resume_hash,
        extractor_version=metadata.extractor_version,
        skills_extracted_at=metadata.skills_extracted_at,
        extracted_skills_populated=extracted_skills_populated,
        extracted_skills_count=extracted_skills_count,
        ott_results_populated=ott_results_populated,
        ott_results_size_bytes=ott_results_size_bytes,
        ott_computed_at=metadata.ott_computed_at,
        ott_reg=metadata.ott_reg,
        ott_tau=metadata.ott_tau,
        ott_num_iters=metadata.ott_num_iters,
        would_reextract_skills=would_reextract_skills,
        would_recompute_ott=would_recompute_ott,
        github_fetched_username=metadata.github_fetched_username,
        github_fetch_status=metadata.github_fetch_status,
        github_data_fetched_at=metadata.github_data_fetched_at,
        github_skills_count=github_skills_count,
    )

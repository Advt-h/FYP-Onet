import os
import threading
from contextlib import contextmanager
from pathlib import Path

from app.services.skillner_determinism import make_deterministic
from app.taxonomy.onet_loader import (
    get_all_skill_vocabulary,
    get_priority_skill_vocabulary,
)

BASE_DIR = Path(__file__).resolve().parents[2]
SKILLNER_DATA_DIR = BASE_DIR / "data" / "skillner"

TIER = 4
METHOD = "skillner"
CERTIFICATION_SKILL_TYPE = "Certification"


def _normalize(skill: str) -> str:
    return skill.strip().lower()


# Own copy of skill_extractor.py's normalized-vocabulary construction rather
# than importing it from there -- skill_extractor.py's merge function
# imports extract_skillner_skills() from this module, so importing the other
# direction too would create a circular import.
PRIORITY_VOCABULARY: set[str] = {_normalize(s) for s in get_priority_skill_vocabulary()}
FULL_VOCABULARY: set[str] = {_normalize(s) for s in get_all_skill_vocabulary()}


@contextmanager
def _temporary_cwd(path: Path):
    """skillNer.general_params does a bare-relative open('skill_db_relax_20.json')
    at import time (no constructor param to point it elsewhere), so this is
    the only way to make it read our vendored copy instead of live-fetching
    from raw.githubusercontent.com and writing into whatever the process's
    real CWD happens to be. Only ever exercised once per process, under
    _get_skill_extractor()'s lock, so no two threads are inside it at once.
    Every other CWD-sensitive path
    in this codebase already uses Path(__file__)-based absolute paths, so
    nothing else here is expected to race against it.
    """
    original = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


_skill_extractor = None
_skill_extractor_lock = threading.Lock()


def _get_skill_extractor():
    """The process-wide SkillNER extractor, loaded once.

    Locked rather than @lru_cache'd: lru_cache lets two threads that miss
    at the same moment BOTH run the load, and the load changes the
    process-wide working directory (_temporary_cwd). Two overlapping loads
    can restore each other's directory in the wrong order and leave the
    whole process in data/skillner/ (audit #21). Requests run in a
    threadpool, so two first-time uploads arriving together could trigger
    it. The double check keeps the lock off the path once loaded.
    """
    global _skill_extractor
    if _skill_extractor is None:
        with _skill_extractor_lock:
            if _skill_extractor is None:
                _skill_extractor = _load_skill_extractor()
    return _skill_extractor


def _load_skill_extractor():
    with _temporary_cwd(SKILLNER_DATA_DIR):
        import spacy
        from spacy.matcher import PhraseMatcher
        from skillNer.general_params import SKILL_DB
        from skillNer.skill_extractor_class import SkillExtractor

        nlp = spacy.load("en_core_web_sm")
        skill_extractor = SkillExtractor(nlp, SKILL_DB, PhraseMatcher)

    # Without this, SkillNER breaks score ties in set()-iteration order, which
    # depends on the per-process hash seed -- see skillner_determinism.py.
    make_deterministic(skill_extractor)
    return skill_extractor, SKILL_DB


def _in_vocabulary(skill_name: str) -> bool:
    normalized = _normalize(skill_name)
    return normalized in PRIORITY_VOCABULARY or normalized in FULL_VOCABULARY


def extract_skillner_skills(text: str) -> list[dict]:
    """Runs SkillNER (dictionary/PhraseMatcher matching against its
    EMSI-linked skill DB) over `text` as a second, independent skill
    matcher alongside skill_extractor.py's ALIAS_MAP-based extract_skills()
    -- not a replacement for it. Deterministic dictionary matching, same as
    the rest of the skill-extraction pipeline -- deterministic across
    processes too, but only because _get_skill_extractor() patches SkillNER's
    hash-seed-dependent tie-break (skillner_determinism.py).

    Certification-type matches are filtered out -- certification extraction
    is exclusively certification_extractor.py's job; SkillNER only ever
    contributes skills here.

    Output is already shaped like skill_extractor.py's tiers
    ({skill, tier, method, score, in_vocabulary}) at tier=4, below all four
    ALIAS_MAP tiers (0-3) -- see extract_skills_with_skillner() in
    skill_extractor.py for how a name collision is resolved.
    """
    if not text.strip():
        return []

    skill_extractor, skill_db = _get_skill_extractor()
    annotations = skill_extractor.annotate(text)
    raw_matches = annotations["results"]["full_matches"] + annotations["results"]["ngram_scored"]

    matches: dict[str, dict] = {}
    for raw_match in raw_matches:
        db_entry = skill_db.get(raw_match["skill_id"])
        if db_entry is None or db_entry.get("skill_type") == CERTIFICATION_SKILL_TYPE:
            continue

        skill_name = db_entry.get("skill_name")
        if not skill_name:
            continue

        # SkillNER's score isn't reliably bounded to [0, 1] for multi-token
        # ngram_scored matches -- confirmed empirically (a 2-token
        # low-surface-form match scored 2, not e.g. 0.9), not assumed from
        # its docs. Clamp before scaling onto the existing 0-100 convention
        # so a tier-4 match can never land above what tiers 0-3 use.
        clamped_score = min(float(raw_match.get("score", 1.0)), 1.0)
        score = round(clamped_score * 100, 2)

        normalized_name = _normalize(skill_name)
        existing = matches.get(normalized_name)
        if existing is not None and existing["score"] >= score:
            continue

        matches[normalized_name] = {
            "skill": normalized_name,
            "tier": TIER,
            "method": METHOD,
            "score": score,
            "in_vocabulary": _in_vocabulary(skill_name),
        }

    return list(matches.values())

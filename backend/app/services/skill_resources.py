"""Deterministic skill -> learning-resource lookup, driven off Step 7's
missing_skills output. Static/curated (backend/data/raw/skill_resources.csv),
no live scraping or ML-driven matching. Same trust tier as job listings and
missing_skills itself -- the LLM narrates around this data (see
SYNTHESIS_SYSTEM_PROMPT's "never invent" rule) but never selects or invents
a resource itself; selection is entirely deterministic Python.
"""

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
SKILL_RESOURCES_FILE = BASE_DIR / "data" / "raw" / "skill_resources.csv"


@lru_cache
def _load_resources_by_skill() -> dict[str, dict[str, str]]:
    df = pd.read_csv(SKILL_RESOURCES_FILE)
    return {
        row["skill"].strip().lower(): {
            "resource_type": row["resource_type"],
            "resource_name": row["resource_name"],
            "provider": row["provider"],
        }
        for _, row in df.iterrows()
    }


def get_resource_for_skill(skill: str) -> dict | None:
    """Exact case-insensitive match first -- how curated-role required_skills
    are already named (e.g. "docker", "kubernetes"). Falls back to a
    whole-token match against the raw skill string for O*NET's verbose
    workplace-example names (e.g. "Cascading style sheets CSS" contains the
    "css" token), so the same small mapping covers both catalog sources
    without hand-listing every O*NET variant. "Whole-token" is checked by
    requiring non-alphanumeric (or start/end-of-string) on both sides of the
    match, not \\b -- \\b alone breaks on keys ending in punctuation (e.g.
    "c#": \\b never matches directly after "#" when followed by whitespace,
    since neither side of that position is a word character).

    Returns None (never a guess) if nothing matches -- consistent with the
    project's honest-or-empty pattern used for job listings and Step 5/7's
    no-data messages.
    """
    resources = _load_resources_by_skill()
    skill_lower = skill.strip().lower()

    if skill_lower in resources:
        return {"skill": skill, **resources[skill_lower]}

    for key, entry in resources.items():
        pattern = rf"(?:^|[^a-z0-9]){re.escape(key)}(?:$|[^a-z0-9])"
        if re.search(pattern, skill_lower):
            return {"skill": skill, **entry}

    return None


def get_resources_for_missing_skills(missing_skills: list[dict], limit: int = 5) -> list[dict]:
    """missing_skills is Step 7's worst-first list ({skill, fulfillment_ratio,
    ...}). Returns up to `limit` resources in that same worst-first order,
    skipping any skill with no mapped resource -- never fabricates one.
    Deduplicates by resource_name since several closely-related skills (e.g.
    the NLP curated skills) legitimately map to the same course -- showing
    it once per unique resource instead of repeatedly."""
    resources = []
    seen_names = set()
    for gap in missing_skills:
        resource = get_resource_for_skill(gap["skill"])
        if resource is None or resource["resource_name"] in seen_names:
            continue
        seen_names.add(resource["resource_name"])
        resources.append(resource)
        if len(resources) >= limit:
            break
    return resources

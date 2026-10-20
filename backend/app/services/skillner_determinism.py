"""Makes SkillNER's tie-breaking independent of the interpreter's hash seed.

Why this exists
---------------
SkillNER resolves overlapping candidate skills in Utils.process_n_gram(): it
builds one corpus row per candidate skill_id, scores each, and keeps
``np.array(scores).argmax()`` -- the FIRST of any tied maxima. The row order
comes from Utils.get_corpus(), which does::

    unique_skills = list(set([match['skill_id'] for match in matches]))

skill_ids are strings, and string hashing is randomised per process, so set
iteration order -- and therefore which of two equally-scored skills wins --
changed from one process to the next. Measured with
scripts/investigations/measure_hash_seed_sensitivity.py over 8 hash seeds:
"jenkins" vs "jenkins 2" split 4/4, "jira" vs "jira studio" 5/3, "git flow" vs
"git (version control system)" 5/3.

The old mitigation was to require PYTHONHASHSEED=0 at startup. That pinned one
arbitrary order rather than defining one, could not be set from .env, and
crashed the server on any host that didn't export it (the Procfile doesn't).

The fix
-------
Replace get_corpus() on the extractor's Utils instance with an identical copy
that orders rows by an explicit key instead of ``set()`` iteration, so ties
resolve the same way in every process.

The key is (skill_len, skill_name, skill_id): shortest skill first, so
argmax() prefers the shorter of two tied candidates. skill_name and skill_id
only make the order total. Sorting by skill_id alone was also deterministic,
but measured on the same texts it turned "Jenkins" into "jenkins 2". With
shortest-first: "Jenkins" -> "jenkins", "Jira" -> "jira", "Git" -> "git
(version control system)".

Known limit: when every tied candidate is wrong, this still picks one. "risk
assessment" ties between "flood" / "health" / "probabilistic risk
assessments" and resolves to "flood risk assessments". That is now stable
but still a bad match -- a matching-quality issue, not a determinism one.

Deliberately has no app.* imports, so it can be tested without the O*NET
vocabulary build.
"""

from importlib.metadata import PackageNotFoundError, version
from types import MethodType

import numpy as np

# get_corpus() below is a copy of this exact version's implementation. A
# different version may have changed the method (or fixed the bug), so refuse
# to patch blindly -- the version is pinned in requirements.txt.
PATCHED_SKILLNER_VERSION = "1.0.3"


def row_order_key(skills_db: dict, skill_id: str) -> tuple:
    """Shortest skill first, then name, then id (so the order is total).

    skill_ids in SkillNER's matches carry a match-type suffix, e.g.
    "KS1200364C9C1LK3V5Q1_fullUni"; the DB is keyed by the part before it.
    """
    entry = skills_db[skill_id.split("_")[0]]
    return (entry["skill_len"], entry["skill_name"].lower(), skill_id)


def deterministic_get_corpus(self, text, matches):
    """skillNer 1.0.3 Utils.get_corpus(), with a fixed row order in place of
    set() iteration order.

    Returns the same (corpus, look_up) shapes and values as the original:
    corpus is an (n_skills x n_tokens) 0/1 matrix, look_up maps row index ->
    skill_id. Only the row order differs, and now it is fixed.
    """
    token_count = len(text)
    corpus = []
    look_up = {}

    unique_skills = sorted(
        {match["skill_id"] for match in matches},
        key=lambda skill_id: row_order_key(self.skills_db, skill_id),
    )
    for index, skill_id in enumerate(unique_skills):
        on_indices = {
            token_index
            for match in matches
            if match["skill_id"] == skill_id
            for token_index in match["doc_node_id"]
        }
        corpus.append([1 if i in on_indices else 0 for i in range(token_count)])
        look_up[index] = skill_id

    return np.array(corpus), look_up


def make_deterministic(skill_extractor) -> None:
    """Patch one SkillExtractor instance in place. Instance-level, not a
    monkeypatch of the Utils class, so nothing else that imports skillNer is
    affected."""
    try:
        installed = version("skillNer")
    except PackageNotFoundError:
        installed = "unknown"

    if installed != PATCHED_SKILLNER_VERSION:
        raise RuntimeError(
            f"skillNer {installed} is installed, but app/services/skillner_determinism.py "
            f"patches the {PATCHED_SKILLNER_VERSION} implementation of Utils.get_corpus(). "
            "Check whether the new version still orders candidates via set(), update the "
            "copy, then update PATCHED_SKILLNER_VERSION."
        )

    skill_extractor.utils.get_corpus = MethodType(deterministic_get_corpus, skill_extractor.utils)

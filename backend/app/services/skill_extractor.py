import re

from rapidfuzz import fuzz, process

from app.taxonomy.onet_loader import (
    get_all_skill_vocabulary,
    get_priority_skill_vocabulary,
)

# Bump this any time extract_skills()'s matching logic changes -- it's
# compared against UserMetadata.extractor_version to invalidate stale cached
# skill lists (see needs_skill_reextraction() in user_metadata_service.py),
# even when the same resume file is re-uploaded.
EXTRACTOR_VERSION = 2

FUZZY_THRESHOLD = 85
FUZZY_MIN_TOKEN_LENGTH = 3
FUZZY_MIN_VOCAB_LENGTH = 4
FUZZY_MIN_LENGTH_RATIO = 0.6

TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9+#./-]*")

# Excluded from fuzzy matching: short and frequently a substring of longer
# skill names (e.g. "and" inside "pandas"), which produces false positives
# under partial-ratio scoring.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "our", "that", "the", "this",
    "to", "was", "were", "will", "with", "years", "year",
}

ALIAS_MAP: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "py": "python",
    "aws": "amazon web services",
    "gcp": "google cloud platform",
    "ci/cd": "continuous integration and deployment",
    "rest api": "representational state transfer api",
    "html5": "html",
    "css3": "css",
}


def _normalize(skill: str) -> str:
    return skill.strip().lower()


def _compile_patterns(vocabulary: set[str]) -> list[tuple[re.Pattern, str]]:
    return [
        (re.compile(rf"(?<!\w){re.escape(normalized)}(?!\w)"), normalized)
        for normalized in vocabulary
    ]


def _compile_alias_patterns(alias_map: dict[str, str]) -> list[tuple[re.Pattern, str, str]]:
    return [
        (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)"), alias, canonical)
        for alias, canonical in alias_map.items()
    ]


def _required_length_ratio(vocab_entry: str) -> float:
    return 0.85


def _length_ratio_ok(a: str, b: str) -> bool:
    shorter, longer = sorted([len(a), len(b)])
    return shorter / longer >= _required_length_ratio(b)


PRIORITY_VOCABULARY: set[str] = {_normalize(s) for s in get_priority_skill_vocabulary()}
FULL_VOCABULARY: set[str] = {_normalize(s) for s in get_all_skill_vocabulary()}

_PRIORITY_PATTERNS = _compile_patterns(PRIORITY_VOCABULARY)
_FULL_PATTERNS = _compile_patterns(FULL_VOCABULARY - PRIORITY_VOCABULARY)
_FUZZY_CANDIDATES = {s for s in PRIORITY_VOCABULARY if len(s) >= FUZZY_MIN_VOCAB_LENGTH}
_ALIAS_PATTERNS = _compile_alias_patterns(ALIAS_MAP)


def _extract_tokens(text: str) -> set[str]:
    tokens = {match.rstrip(".") for match in TOKEN_PATTERN.findall(text)}
    return {t for t in tokens if len(t) >= FUZZY_MIN_TOKEN_LENGTH} - STOPWORDS


def extract_skills(text: str) -> list[dict]:
    normalized_text = text.lower()
    matches: dict[str, dict] = {}
    matched_alias_tokens: set[str] = set()

    for pattern, alias, canonical in _ALIAS_PATTERNS:
        if canonical not in matches and pattern.search(normalized_text):
            matches[canonical] = {
                "skill": canonical,
                "tier": 0,
                "method": "alias",
                "score": 100.0,
                "in_vocabulary": canonical in PRIORITY_VOCABULARY or canonical in FULL_VOCABULARY,
            }
            matched_alias_tokens.add(alias)

    for pattern, skill in _PRIORITY_PATTERNS:
        if skill not in matches and pattern.search(normalized_text):
            matches[skill] = {
                "skill": skill,
                "tier": 1,
                "method": "exact_priority",
                "score": 100.0,
            }

    # Known limitation, not a bug: some FULL_VOCABULARY entries are
    # context-free generic English words (e.g. "diameter", "reduce") that
    # match ordinary sentence usage unrelated to the actual skill/technology
    # meaning, since this exact-match tier has no surrounding-context
    # awareness. Potential future fix: a stopword/generic-noun exclusion
    # list for FULL_VOCABULARY, similar to the existing STOPWORDS set --
    # deferred until a validation pass across a broader resume sample scopes
    # how many other generic-word vocabulary entries actually exist.
    for pattern, skill in _FULL_PATTERNS:
        if skill not in matches and pattern.search(normalized_text):
            matches[skill] = {
                "skill": skill,
                "tier": 2,
                "method": "exact_full",
                "score": 100.0,
            }

    for token in _extract_tokens(normalized_text) - matched_alias_tokens:
        candidates = [s for s in _FUZZY_CANDIDATES if s not in matches and _length_ratio_ok(token, s)]
        if not candidates:
            continue

        result = process.extractOne(
            token, candidates, scorer=fuzz.ratio, score_cutoff=FUZZY_THRESHOLD
        )
        if result is None:
            continue

        skill, score, _ = result
        matches[skill] = {
            "skill": skill,
            "tier": 3,
            "method": "fuzzy_priority",
            "score": round(score, 2),
        }

    return list(matches.values())

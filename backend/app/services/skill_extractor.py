import re

from rapidfuzz import fuzz, process

from app.services.skillner_matcher import extract_skillner_skills
from app.taxonomy.onet_loader import (
    get_all_skill_vocabulary,
    get_priority_skill_vocabulary,
)

# Bump this any time extract_skills()'s matching logic changes, OR any time
# something else that runs in the same extract_and_profile_tool() pass
# changes (e.g. certification_extractor.py) -- it's compared against
# UserMetadata.extractor_version to invalidate the whole cached
# resume-derived bundle (see needs_skill_reextraction() in
# user_metadata_service.py), even when the same resume file is re-uploaded.
# Bumped 3->4 when certification extraction was added: certifications and
# skills are always extracted together in one pass, so they share this one
# version gate rather than each having their own.
# Bumped 4->5 when extraction stopped depending on PYTHONHASHSEED: SkillNER
# ties are now broken shortest-skill-first rather than by hash-seed-0 set
# order, so a cached result can differ from what extraction now returns for
# the same resume (e.g. "jenkins 2" -> "jenkins"). Re-extract rather than mix.
# Bumped 5->6 when POST /resume/upload switched from extract_skills() alone
# to the full section-aware + SkillNER extraction the pipeline uses. Uploads
# before that were stamped with the same version number as full extractions,
# so without this bump re-uploading the same file would keep serving the
# basic-matcher result from cache.
EXTRACTOR_VERSION = 6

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

    # AI/ML curated skill list additions (roadmap step 3 cross-check --
    # see NOTES.md / conversation history). None of these have a matching
    # FULL_VOCABULARY entry at all, so most map to themselves as a
    # normalized canonical name rather than to an existing vocab entry that
    # doesn't exist. True acronyms with a widely-recognized full name are
    # expanded (cnn, etl, rag, rlhf); product/brand names that are always
    # referred to by their short form even in official docs are not
    # (onnx, tensorrt, opencv, mlops, langgraph, llamaindex).
    "3d computer vision": "3d computer vision",
    "agentic workflows": "agentic workflows",
    "ai architecture": "ai architecture",
    "bias detection": "bias detection",
    "cloud platforms": "cloud platforms",
    "cnn": "convolutional neural network",
    "data analysis": "data analysis",
    "data modeling": "data modeling",
    "data preprocessing": "data preprocessing",
    "data quality": "data quality",
    "deep learning": "deep learning",
    "distributed systems": "distributed systems",
    "etl": "extract transform load",
    "evaluation frameworks": "evaluation frameworks",
    "fairness frameworks": "fairness frameworks",
    "feature engineering": "feature engineering",
    "feature store": "feature store",
    "fine-tuning": "fine-tuning",
    "image processing": "image processing",
    "java": "java",
    "langgraph": "langgraph",
    "llamaindex": "llamaindex",
    "machine learning algorithms": "machine learning algorithms",
    "machine learning fundamentals": "machine learning fundamentals",
    "mathematical modeling": "mathematical modeling",
    "ml fundamentals": "machine learning fundamentals",  # consolidated with the entry above
    "mlops": "mlops",
    "model auditing": "model auditing",
    "model evaluation": "model evaluation",
    "model registry": "model registry",
    "named entity recognition": "named entity recognition",
    "neural networks": "neural networks",
    "onnx": "onnx",
    "opencv": "opencv",
    "product roadmapping": "product roadmapping",
    "prompt engineering": "prompt engineering",
    "rag": "retrieval augmented generation",
    "regulatory compliance": "regulatory compliance",
    "research publications": "research publications",
    "risk assessment": "risk assessment",
    "rlhf": "reinforcement learning from human feedback",
    "security architecture": "security architecture",
    "sentiment analysis": "sentiment analysis",
    "sql": "structured query language",
    "stakeholder communication": "stakeholder communication",
    "stakeholder management": "stakeholder management",
    "statistical analysis": "statistical analysis",
    "statistics": "statistics",
    "system design": "system design",
    "tensorrt": "tensorrt",
    "text classification": "text classification",
    "tokenization": "tokenization",
    "tool calling": "tool calling",
    # CAUTION: "transformers" is also common electrical/mechanical
    # engineering terminology ("power transformers", "voltage
    # transformers"), unrelated to the AI architecture. This alias fires on
    # that literal word anywhere in resume text -- a real false-positive
    # risk on non-AI/ML resumes, not just a naming nicety. Kept per the
    # approved list; revisit if it causes bad matches in practice.
    "transformers": "transformers",
    "vector databases": "vector databases",

    # Vendor-qualified aliases -- bare/common term -> the existing
    # FULL_VOCABULARY entry, reusing what O*NET already has rather than
    # creating a duplicate canonical name. (IBM Terraform's vendor label is
    # O*NET's own data-quality issue -- Terraform is actually a HashiCorp
    # product -- not corrected here.)
    "spark": "apache spark",
    "hadoop": "apache hadoop",
    "kafka": "apache kafka",
    "airflow": "apache airflow",
    "terraform": "ibm terraform",
}


def _normalize(skill: str) -> str:
    return skill.strip().lower()


def _compile_patterns(vocabulary: set[str]) -> list[tuple[re.Pattern, str]]:
    # sorted(): iterating the set directly made the order of extract_skills()'s
    # output depend on the per-process hash seed. Order is not cosmetic -- it
    # becomes the row order of the OTT cost matrix downstream.
    return [
        (re.compile(rf"(?<!\w){re.escape(normalized)}(?!\w)"), normalized)
        for normalized in sorted(vocabulary)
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
# A sorted tuple, not a set: process.extractOne() keeps the first of tied
# scores, so candidate order decides fuzzy ties.
_FUZZY_CANDIDATES = tuple(sorted(s for s in PRIORITY_VOCABULARY if len(s) >= FUZZY_MIN_VOCAB_LENGTH))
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

    # sorted(): a token that matches first removes that skill from every later
    # token's candidates, so iteration order can change WHICH skills match,
    # not just their order.
    for token in sorted(_extract_tokens(normalized_text) - matched_alias_tokens):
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


_TRAILING_PARENTHETICAL = re.compile(r"\s*\([^)]*\)\s*$")


def _strip_trailing_parenthetical(name: str) -> str:
    """Strips a trailing "(...)" qualifier, e.g. "python (programming
    language)" -> "python". Scoped to extract_skills_with_skillner()'s
    collision check only -- SkillNER's EMSI-sourced skill_name values
    routinely carry this category-qualifier suffix where ALIAS_MAP/O*NET's
    canonical names never do (confirmed empirically: "python" from
    extract_skills() and "python (programming language)" from SkillNER
    landed as two separate entries with the exact-name check alone). Not a
    general fuzzy match -- a blind substring/containment check would risk
    false positives elsewhere (e.g. "java" wrongly swallowing "javascript"),
    so this only strips the one specific, common EMSI naming pattern.
    """
    return _TRAILING_PARENTHETICAL.sub("", name).strip()


def extract_skills_with_skillner(text: str) -> list[dict]:
    """extract_skills() (ALIAS_MAP tiers 0-3, deterministic dictionary/regex/
    fuzzy matching) plus skillner_matcher.py's SkillNER results (tier 4) --
    two independent matchers, not a replacement of either. On a name
    collision the ALIAS_MAP tiers always win: SkillNER only ever fills in
    skill names extract_skills() didn't already find, never overrides one.
    """
    matches = extract_skills(text)
    covered_names = {match["skill"] for match in matches}
    covered_stripped = {_strip_trailing_parenthetical(name) for name in covered_names}

    skillner_matches = extract_skillner_skills(text)
    for match in skillner_matches:
        name = match["skill"]
        if name in covered_names:
            continue
        if _strip_trailing_parenthetical(name) in covered_stripped:
            continue
        matches.append(match)

    return matches

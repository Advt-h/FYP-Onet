import re
import statistics
from dataclasses import dataclass

import fitz
from rapidfuzz import fuzz, process

# Headers are short by construction on a resume; this cap keeps a bolded
# paragraph or a bolded company name inside a bullet from being mistaken
# for a section header just because it's bold or oversized.
HEADER_MAX_WORDS = 8
ALL_CAPS_MAX_CHARS = 40
FONT_SIZE_OUTLIER_RATIO = 1.15
BOLD_FLAG = 1 << 4  # PyMuPDF span flags: bit 4 = bold

# A >=15% drop in font size between two distinct candidate sizes starts a
# new tier. Same ratio as FONT_SIZE_OUTLIER_RATIO by coincidence of tuning
# against real resumes, not a required relationship -- kept as a separate
# constant since the two checks answer different questions (is this line a
# candidate at all vs. which candidates may start a new top-level section).
TIER_GAP_RATIO = 1.15

FUZZY_THRESHOLD = 85
# Guards the fuzz.partial_ratio fallback (see match_header_to_section):
# partial_ratio finds the best-aligned substring, so without a length floor
# a short alias like "employment" can spuriously match deep inside an
# unrelated long line (e.g. a project title). 0.35 was tuned to keep
# "EDUCATION QUALIFICATION" -> "education" (ratio 0.375) while rejecting
# "Secondary Aircraft Deployment System - Assailing Falcons" -> "employment"
# (ratio 0.18) and "Hotel Management System (Software Project)" ->
# "key projects" (ratio 0.31), both observed as false positives in testing.
PARTIAL_MATCH_MIN_LENGTH_RATIO = 0.35

# Lines starting with any of these (after stripping leading whitespace) are
# never treated as section-boundary candidates, regardless of font/bold --
# they're bullet content, not headers. Extend this list as new resume bullet
# styles turn up.
BULLET_PREFIXES: list[str] = ["•", "-", "o ", "–"]

# "Label: value" lines (e.g. "Title:", "Programming Languages:") read as
# bold/short in some resumes but are field labels within a section, not
# section headers.
_LABEL_COLON_PATTERN = re.compile(r"^[A-Za-z][\w /&()-]{0,40}:")

SECTION_ALIASES: dict[str, list[str]] = {
    "SKILLS": ["skills", "technical skills", "core competencies", "skills & tools"],
    "EXPERIENCE": ["experience", "work experience", "professional experience", "employment"],
    "EDUCATION": [
        "education",
        "academic background",
        "academic qualifications",
        "educational background",
        "education & qualifications",
        "qualifications",
        "academic details",
    ],
    "PROJECTS": ["projects", "personal projects", "academic projects", "key projects"],
    "CERTIFICATIONS": [
        "certifications",
        "certificates",
        "licenses",
        "licenses & certifications",
        "certifications & licenses",
        "courses & certifications",
        "professional certifications",
    ],
}

# Intentionally excluded (observed as real resume headers during testing,
# e.g. "Objective", "Personal Details", "Awards and Achievements",
# "Co-Curricular & Extra Curricular Activities", "Competitions & Activities",
# "Additional Information"): out of scope for OTT, which only cares about
# skills/experience/education/projects/certifications. They fall through to
# UNCLASSIFIED (or fold into whatever section precedes them -- see Fix 1 in
# detect_sections) rather than being force-mapped to one of the categories
# above.

_VARIANT_TO_CANONICAL: dict[str, str] = {
    variant: canonical
    for canonical, variants in SECTION_ALIASES.items()
    for variant in variants
}
_ALL_VARIANTS: list[str] = list(_VARIANT_TO_CANONICAL.keys())

# "key projects" defaults to folding into an already-open EXPERIENCE section
# rather than starting a new PROJECTS segment -- see the override in
# detect_sections. Judgment call: on the fixture resume this phrasing is
# used for a sub-section of one job entry, not a resume-level projects
# section. Revisit if real data shows "Key Projects" more often standing on
# its own as a top-level section unrelated to the preceding job.
KEY_PROJECTS_ALIAS = "key projects"

UNCLASSIFIED = "UNCLASSIFIED"


@dataclass
class Line:
    text: str
    font_size: float
    is_bold: bool
    page_num: int


@dataclass
class SectionMatch:
    canonical: str | None
    matched_alias: str | None
    score: float | None


@dataclass
class HeaderCandidate:
    line_index: int
    text: str
    font_size: float
    is_bold: bool
    tier_rank: int  # 0 = largest candidate font-size tier in the document
    in_eligible_tier: bool
    canonical: str | None
    matched_alias: str | None
    match_score: float | None
    is_boundary: bool  # True if this candidate actually started a new section


@dataclass
class SectionBlock:
    label: str
    header_text: str | None
    matched_alias: str | None
    match_score: float | None
    text: str
    start_line_index: int
    end_line_index: int


def _is_bold_span(span: dict) -> bool:
    return bool(span.get("flags", 0) & BOLD_FLAG) or "bold" in span.get("font", "").lower()


def _is_all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and text == text.upper()


def _has_negative_prefix(text: str) -> bool:
    stripped = text.lstrip()
    if any(stripped.startswith(prefix) for prefix in BULLET_PREFIXES):
        return True
    return bool(_LABEL_COLON_PATTERN.match(stripped))


def _extract_lines(document: fitz.Document) -> list[Line]:
    lines: list[Line] = []

    for page_num, page in enumerate(document):
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:  # skip non-text (e.g. image) blocks
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                text = "".join(span.get("text", "") for span in spans).strip()
                if not text:
                    continue
                font_size = max((span.get("size", 0.0) for span in spans), default=0.0)
                is_bold = any(_is_bold_span(span) for span in spans)
                lines.append(Line(text=text, font_size=font_size, is_bold=is_bold, page_num=page_num))

    return lines


def _is_header_candidate(line: Line, body_median_size: float) -> bool:
    if _has_negative_prefix(line.text):
        return False

    word_count = len(line.text.split())
    if word_count == 0 or word_count > HEADER_MAX_WORDS:
        return False

    is_font_outlier = body_median_size > 0 and line.font_size >= body_median_size * FONT_SIZE_OUTLIER_RATIO
    is_all_caps_short = len(line.text) <= ALL_CAPS_MAX_CHARS and _is_all_caps(line.text)

    return is_font_outlier or line.is_bold or is_all_caps_short


def _group_into_tiers(sizes: set[float]) -> list[list[float]]:
    ordered = sorted(sizes, reverse=True)
    tiers: list[list[float]] = []
    for size in ordered:
        if tiers and size > 0 and tiers[-1][-1] / size < TIER_GAP_RATIO:
            tiers[-1].append(size)
        else:
            tiers.append([size])
    return tiers


def _normalize_header(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9&\s]", "", text.lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _length_ratio_ok(a: str, b: str, min_ratio: float = PARTIAL_MATCH_MIN_LENGTH_RATIO) -> bool:
    shorter, longer = sorted([len(a), len(b)])
    return longer > 0 and shorter / longer >= min_ratio


def match_header_to_section(text: str) -> SectionMatch:
    normalized = _normalize_header(text)
    if not normalized:
        return SectionMatch(None, None, None)

    result = process.extractOne(normalized, _ALL_VARIANTS, scorer=fuzz.token_sort_ratio, score_cutoff=FUZZY_THRESHOLD)

    if result is None:
        # Fallback for headers with an extra qualifying word, e.g.
        # "EDUCATION QUALIFICATION" -> "education". Length-guarded (see
        # PARTIAL_MATCH_MIN_LENGTH_RATIO) since partial_ratio otherwise finds
        # spurious substring matches in unrelated long lines.
        length_ok_variants = [v for v in _ALL_VARIANTS if _length_ratio_ok(normalized, v)]
        if length_ok_variants:
            result = process.extractOne(
                normalized, length_ok_variants, scorer=fuzz.partial_ratio, score_cutoff=FUZZY_THRESHOLD
            )

    if result is None:
        return SectionMatch(None, None, None)

    variant, score, _ = result
    return SectionMatch(_VARIANT_TO_CANONICAL[variant], variant, round(score, 2))


def _select_eligible_tier(
    candidate_indices: list[int], lines: list[Line], matches: dict[int, SectionMatch]
) -> tuple[set[float], list[list[float]]]:
    sizes = {lines[i].font_size for i in candidate_indices}
    tiers = _group_into_tiers(sizes)

    # Walk tiers largest-first and use the first one that actually contains
    # an alias match as the section-starting tier. A strict "top tier only"
    # rule breaks as soon as a resume's name/title renders in a larger font
    # than its section headers (e.g. a 26pt name above 14pt bold headers) --
    # that singleton top tier never matches anything, so without this
    # fallback real headers one tier down would never be eligible to start
    # a section. Observed on a real fixture resume, not a hypothetical.
    for tier in tiers:
        tier_set = set(tier)
        if any(lines[i].font_size in tier_set and matches[i].canonical is not None for i in candidate_indices):
            return tier_set, tiers

    return set(), tiers


def _analyze(pdf_content: bytes) -> tuple[list[Line], list[HeaderCandidate]]:
    with fitz.open(stream=pdf_content, filetype="pdf") as document:
        lines = _extract_lines(document)

    if not lines:
        return lines, []

    body_median_size = statistics.median(line.font_size for line in lines)
    candidate_indices = [i for i, line in enumerate(lines) if _is_header_candidate(line, body_median_size)]

    if not candidate_indices:
        return lines, []

    matches = {i: match_header_to_section(lines[i].text) for i in candidate_indices}
    eligible_sizes, tiers = _select_eligible_tier(candidate_indices, lines, matches)
    tier_rank_by_size = {size: rank for rank, tier in enumerate(tiers) for size in tier}

    boundary_indices: list[int] = []
    current_label: str | None = None
    for i in candidate_indices:
        match = matches[i]
        is_top_tier = lines[i].font_size in eligible_sizes
        is_boundary = is_top_tier and match.canonical is not None

        # Default: "Key Projects" nested inside an already-open EXPERIENCE
        # section folds into it instead of starting a new PROJECTS segment
        # (see KEY_PROJECTS_ALIAS comment above).
        if is_boundary and match.matched_alias == KEY_PROJECTS_ALIAS and current_label == "EXPERIENCE":
            is_boundary = False

        # Tried making an unmatched top-tier candidate (e.g. "AWARDS AND
        # ACHIEVEMENTS" after the last real section) break out into its own
        # UNCLASSIFIED segment instead of folding -- reverted. On real
        # resumes where font size can't distinguish a section header from a
        # bold job/degree sub-entry (either because the whole document is
        # one font size, or because sub-entries render at the same size as
        # real headers), that shredded genuine skill/experience content into
        # UNCLASSIFIED, which is worse than an out-of-scope tail folding
        # into the wrong section label. See conversation history for the
        # measured regression (UNCLASSIFIED share hit 86-88% on two fixture
        # resumes) before changing this again.
        if is_boundary:
            current_label = match.canonical
            boundary_indices.append(i)

    boundary_set = set(boundary_indices)
    candidates = [
        HeaderCandidate(
            line_index=i,
            text=lines[i].text,
            font_size=lines[i].font_size,
            is_bold=lines[i].is_bold,
            tier_rank=tier_rank_by_size[lines[i].font_size],
            in_eligible_tier=lines[i].font_size in eligible_sizes,
            canonical=matches[i].canonical,
            matched_alias=matches[i].matched_alias,
            match_score=matches[i].score,
            is_boundary=i in boundary_set,
        )
        for i in candidate_indices
    ]

    return lines, candidates


def detect_header_candidates(pdf_content: bytes) -> list[HeaderCandidate]:
    _, candidates = _analyze(pdf_content)
    return candidates


def detect_sections(pdf_content: bytes) -> list[SectionBlock]:
    lines, candidates = _analyze(pdf_content)

    if not lines:
        return [SectionBlock(UNCLASSIFIED, None, None, None, "", 0, 0)]

    boundary_indices = sorted(c.line_index for c in candidates if c.is_boundary)

    if not boundary_indices:
        full_text = "\n".join(line.text for line in lines)
        return [SectionBlock(UNCLASSIFIED, None, None, None, full_text, 0, len(lines) - 1)]

    candidates_by_index = {c.line_index: c for c in candidates}
    blocks: list[SectionBlock] = []

    if boundary_indices[0] > 0:
        preamble_text = "\n".join(line.text for line in lines[: boundary_indices[0]])
        blocks.append(SectionBlock(UNCLASSIFIED, None, None, None, preamble_text, 0, boundary_indices[0] - 1))

    for i, start_idx in enumerate(boundary_indices):
        end_idx = boundary_indices[i + 1] - 1 if i + 1 < len(boundary_indices) else len(lines) - 1
        header_candidate = candidates_by_index[start_idx]
        block_text = "\n".join(line.text for line in lines[start_idx : end_idx + 1])

        blocks.append(
            SectionBlock(
                label=header_candidate.canonical or UNCLASSIFIED,
                header_text=header_candidate.text,
                matched_alias=header_candidate.matched_alias,
                match_score=header_candidate.match_score,
                text=block_text,
                start_line_index=start_idx,
                end_line_index=end_idx,
            )
        )

    return blocks

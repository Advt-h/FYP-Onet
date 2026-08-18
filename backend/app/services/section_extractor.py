import re
from dataclasses import dataclass

from app.services.certification_extractor import extract_certifications
from app.services.section_detector import SectionBlock
from app.services.skill_extractor import extract_skills, extract_skills_with_skillner

MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
DASH = r"[-–—]"
PRESENT = r"[Pp]resent"

# Tried in this order per line. BRACKET is tried before MONTH_YYYY because a
# bracketed range like "[November 2024-June 2025]" also satisfies MONTH_YYYY
# on its own (without the brackets) -- trying BRACKET first gives a match
# that includes the brackets, so the leftover "[" doesn't get mistaken for
# inline title text by _extract_title_for_anchor.
_MM_YYYY_RANGE = re.compile(rf"(?P<s>\d{{1,2}}/\d{{4}})\s*{DASH}\s*(?P<e>\d{{1,2}}/\d{{4}}|{PRESENT})")
_BRACKET_RANGE = re.compile(rf"\[(?P<sm>{MONTH})(?:\s+(?P<sy>\d{{4}}))?\s*{DASH}\s*(?P<em>{MONTH})\s+(?P<ey>\d{{4}})\]")
_MONTH_YYYY_RANGE = re.compile(rf"(?P<s>{MONTH}\.?\s+\d{{4}})\s*{DASH}\s*(?P<e>{MONTH}\.?\s+\d{{4}}|{PRESENT})")
_YEAR_RANGE = re.compile(rf"(?P<s>\d{{4}})\s*{DASH}\s*(?P<e>\d{{4}}|{PRESENT})")

_DATE_PATTERNS = (_MM_YYYY_RANGE, _BRACKET_RANGE, _MONTH_YYYY_RANGE, _YEAR_RANGE)

# Stripped from a date match's line-prefix before treating it as an inline
# title (e.g. the leftover "[" when BRACKET's match doesn't start at index 0).
_TITLE_PREFIX_JUNK = " \t[](){}:-–—"


@dataclass
class DateAnchor:
    line_index: int
    match_start: int
    date_start: str
    date_end: str | None


def _normalize_date_end(date_end: str | None) -> str | None:
    if date_end is None:
        return None
    return "Present" if date_end.lower() == "present" else date_end


def _match_date_range(line: str) -> tuple[re.Match, str, str | None] | tuple[None, None, None]:
    for pattern in _DATE_PATTERNS:
        match = pattern.search(line)
        if match is None:
            continue
        if pattern is _BRACKET_RANGE:
            start_year = match.group("sy") or match.group("ey")
            date_start = f'{match.group("sm")} {start_year}'
            date_end = f'{match.group("em")} {match.group("ey")}'
        else:
            date_start = match.group("s")
            date_end = match.group("e")
        return match, date_start, _normalize_date_end(date_end)
    return None, None, None


def _find_date_anchors(lines: list[str]) -> list[DateAnchor]:
    anchors = []
    for i, line in enumerate(lines):
        match, date_start, date_end = _match_date_range(line)
        if match is not None:
            anchors.append(DateAnchor(i, match.start(), date_start, date_end))
    return anchors


def _extract_title_for_anchor(lines: list[str], anchor: DateAnchor) -> tuple[str | None, int]:
    inline_prefix = lines[anchor.line_index][: anchor.match_start].strip(_TITLE_PREFIX_JUNK)
    if inline_prefix:
        return inline_prefix, anchor.line_index

    if anchor.line_index > 0:
        prev_line = lines[anchor.line_index - 1].strip()
        if prev_line:
            return prev_line, anchor.line_index - 1

    return None, anchor.line_index


def _build_entry(title: str | None, date_start: str | None, date_end: str | None, raw_text: str) -> dict:
    return {
        "title": title,
        "date_start": date_start,
        "date_end": date_end,
        "raw_text": raw_text,
        "skills": extract_skills(raw_text) if raw_text else [],
    }


def _segment_entries(text: str) -> list[dict]:
    lines = text.split("\n")
    anchors = _find_date_anchors(lines)

    if not anchors:
        return [_build_entry(None, None, None, text.strip())]

    resolved = [(anchor, *_extract_title_for_anchor(lines, anchor)) for anchor in anchors]

    entries = []
    for idx, (anchor, title, _title_line) in enumerate(resolved):
        body_start = anchor.line_index + 1
        if idx + 1 < len(resolved):
            # Stop this entry's body right before the next entry's title
            # line so the next title doesn't get folded into this body.
            body_end = resolved[idx + 1][2] - 1
        else:
            body_end = len(lines) - 1

        body_lines = lines[body_start : body_end + 1] if body_end >= body_start else []
        body_text = "\n".join(body_lines).strip()
        entries.append(_build_entry(title, anchor.date_start, anchor.date_end, body_text))

    return entries


def extract_skills_section(block: SectionBlock) -> list[dict]:
    # SKILLS section only, for now -- extract_entries()/_build_entry() below
    # (EXPERIENCE/PROJECTS bullets) deliberately keeps calling extract_skills()
    # alone, unmerged with SkillNER, until the merge is verified against real
    # fixture data. Narrower scope now, cheap to widen later.
    return extract_skills_with_skillner(block.text)


def extract_certifications_section(block: SectionBlock) -> list[str]:
    return extract_certifications(block.text)


def extract_entries(block: SectionBlock) -> list[dict]:
    return _segment_entries(block.text)

from dataclasses import dataclass, field

from app.services.section_detector import SectionBlock
from app.services.section_extractor import (
    extract_certifications_section,
    extract_education_section,
    extract_entries,
    extract_skills_section,
)


@dataclass
class SkillMatch:
    skill: str
    tier: int
    method: str
    score: float
    in_vocabulary: bool | None = None  # only present on alias-tier matches


@dataclass
class ExperienceEntry:  # shared shape for EXPERIENCE and PROJECTS entries
    title: str | None
    date_start: str | None
    date_end: str | None
    raw_text: str
    skills: list[SkillMatch]


# Deliberately narrower than an initial "institution/degree/date_start/
# date_end/raw_text" shape would suggest -- real-fixture testing (Step 3)
# showed the date-anchor segmentation (extract_education_section(), reusing
# _segment_entries()) gets entry count and date boundaries right on every
# fixture tested, but the title-resolution heuristic it borrows from
# EXPERIENCE/PROJECTS (only ever checks the anchor's own line or one line
# back) produces a WRONG value -- not a missing one -- on roughly half of
# them: a GPA fragment or the institution name instead of the degree name,
# depending on line ordering. Same principle as rejecting en_cv_info_extr
# for this section (see NOTES.md, Step 3): a wrong, confident field is worse
# than a missing one. raw_text still contains the degree name -- it's just
# not claimed as a cleanly machine-parsed field. See NOTES.md for the
# specific fixtures and a documented (not yet pursued) future improvement.
@dataclass
class EducationEntry:
    date_start: str | None
    date_end: str | None
    raw_text: str


@dataclass
class ParsedResumeProfile:
    skills: list[SkillMatch] = field(default_factory=list)
    experience: list[ExperienceEntry] = field(default_factory=list)
    projects: list[ExperienceEntry] = field(default_factory=list)
    education: list[EducationEntry] = field(default_factory=list)  # date-anchor segmented, see EducationEntry
    certifications: list[str] = field(default_factory=list)  # en_cv_info_extr NER, see certification_extractor.py
    education_raw: str = ""
    certifications_raw: str = ""
    unclassified_raw: str = ""


def _to_skill_match(raw: dict) -> SkillMatch:
    return SkillMatch(
        skill=raw["skill"],
        tier=raw["tier"],
        method=raw["method"],
        score=raw["score"],
        in_vocabulary=raw.get("in_vocabulary"),
    )


def _to_experience_entry(raw: dict) -> ExperienceEntry:
    return ExperienceEntry(
        title=raw["title"],
        date_start=raw["date_start"],
        date_end=raw["date_end"],
        raw_text=raw["raw_text"],
        skills=[_to_skill_match(s) for s in raw["skills"]],
    )


def _to_education_entry(raw: dict) -> EducationEntry:
    # _build_entry()'s raw["raw_text"] is body-only -- the resolved title
    # line's own text (whatever the title-resolution heuristic actually
    # grabbed: a degree name, a GPA fragment, an institution name -- see
    # EducationEntry's comment) lives separately in raw["title"] and would
    # otherwise be dropped entirely. EducationEntry doesn't claim a clean
    # "degree" field, but it does promise raw_text keeps everything, so the
    # title line is folded back in here rather than discarded. raw["skills"]
    # is dropped outright -- skill extraction was never meaningful for
    # education body text.
    combined_raw_text = f"{raw['title']}\n{raw['raw_text']}".strip() if raw["title"] else raw["raw_text"]
    return EducationEntry(
        date_start=raw["date_start"],
        date_end=raw["date_end"],
        raw_text=combined_raw_text,
    )


def build_resume_profile(blocks: list[SectionBlock]) -> ParsedResumeProfile:
    skills: list[SkillMatch] = []
    experience: list[ExperienceEntry] = []
    projects: list[ExperienceEntry] = []
    education: list[EducationEntry] = []
    certifications: list[str] = []
    education_parts: list[str] = []
    certifications_parts: list[str] = []
    unclassified_parts: list[str] = []

    for block in blocks:
        if block.label == "SKILLS":
            skills.extend(_to_skill_match(s) for s in extract_skills_section(block))
        elif block.label == "EXPERIENCE":
            experience.extend(_to_experience_entry(e) for e in extract_entries(block))
        elif block.label == "PROJECTS":
            projects.extend(_to_experience_entry(e) for e in extract_entries(block))
        elif block.label == "UNCLASSIFIED":
            unclassified_parts.append(block.text)
        elif block.label == "EDUCATION":
            # Raw text kept for debugging/fallback, same as CERTIFICATIONS --
            # and like CERTIFICATIONS, this section also gets real structured
            # extraction now (date-anchor segmentation, deliberately narrow
            # shape -- see EducationEntry's own comment for why).
            education_parts.append(block.text)
            education.extend(_to_education_entry(e) for e in extract_education_section(block))
        elif block.label == "CERTIFICATIONS":
            # Raw text kept for debugging/fallback, same as EDUCATION -- but
            # unlike EDUCATION, this section also gets real structured
            # extraction now (en_cv_info_extr NER, see
            # certification_extractor.py).
            certifications_parts.append(block.text)
            certifications.extend(extract_certifications_section(block))

    return ParsedResumeProfile(
        skills=skills,
        experience=experience,
        projects=projects,
        education=education,
        certifications=certifications,
        education_raw="\n\n".join(education_parts),
        certifications_raw="\n\n".join(certifications_parts),
        unclassified_raw="\n\n".join(unclassified_parts),
    )

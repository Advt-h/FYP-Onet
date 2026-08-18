from dataclasses import dataclass, field

from app.services.section_detector import SectionBlock
from app.services.section_extractor import (
    extract_certifications_section,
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


# Provisional shape -- EDUCATION extraction doesn't exist yet (deferred, out
# of scope for the Step 2 certification-extraction pass), so nothing
# currently constructs this. Fields are a placeholder guess and may change
# once that extraction is built. (CERTIFICATIONS now has real extraction --
# see certifications: list[str] below and certification_extractor.py.)
@dataclass
class EducationEntry:
    institution: str | None
    degree: str | None
    date_start: str | None
    date_end: str | None
    raw_text: str


@dataclass
class ParsedResumeProfile:
    skills: list[SkillMatch] = field(default_factory=list)
    experience: list[ExperienceEntry] = field(default_factory=list)
    projects: list[ExperienceEntry] = field(default_factory=list)
    education: list[EducationEntry] = field(default_factory=list)  # NOT YET BUILT -- always empty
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


def build_resume_profile(blocks: list[SectionBlock]) -> ParsedResumeProfile:
    skills: list[SkillMatch] = []
    experience: list[ExperienceEntry] = []
    projects: list[ExperienceEntry] = []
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
            # Known gap, not a silent drop: no structured EducationEntry
            # extraction exists yet (deferred in Stage 2 scoping), so the raw
            # text is carried through as education_raw instead. Not folded
            # into unclassified_raw either, since that would mislabel
            # genuinely-classified content as unclassified.
            education_parts.append(block.text)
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
        education=[],
        certifications=certifications,
        education_raw="\n\n".join(education_parts),
        certifications_raw="\n\n".join(certifications_parts),
        unclassified_raw="\n\n".join(unclassified_parts),
    )

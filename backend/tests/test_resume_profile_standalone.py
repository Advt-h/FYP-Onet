import glob
import os

from app.services.resume_profile import ExperienceEntry, ParsedResumeProfile, build_resume_profile
from app.services.section_detector import detect_sections

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "resumes")


def print_entry(i: int, entry: ExperienceEntry) -> None:
    print(f"    entry {i}: title={entry.title!r}, dates={entry.date_start!r} -> {entry.date_end!r}, "
          f"{len(entry.skills)} skill(s): {[s.skill for s in entry.skills]}")


def print_raw_preview(label: str, text: str) -> None:
    preview = text[:200].replace("\n", " | ")
    ellipsis = "..." if len(text) > 200 else ""
    print(f"  {label} ({len(text)} chars): {preview}{ellipsis}")


def print_profile(profile: ParsedResumeProfile) -> None:
    print(f"\n  skills: {len(profile.skills)} -> {[s.skill for s in profile.skills]}")

    print(f"\n  experience: {len(profile.experience)} entr{'y' if len(profile.experience) == 1 else 'ies'}")
    for i, entry in enumerate(profile.experience):
        print_entry(i, entry)

    print(f"\n  projects: {len(profile.projects)} entr{'y' if len(profile.projects) == 1 else 'ies'}")
    for i, entry in enumerate(profile.projects):
        print_entry(i, entry)

    print(f"\n  education: {len(profile.education)} -> "
          f"{[(e.date_start, e.date_end) for e in profile.education]}")
    print(f"  certifications: {len(profile.certifications)} -> {[c for c in profile.certifications]}")

    print()
    print_raw_preview("education_raw", profile.education_raw)
    print_raw_preview("certifications_raw", profile.certifications_raw)
    print_raw_preview("unclassified_raw", profile.unclassified_raw)


def main() -> None:
    pdf_paths = sorted(glob.glob(os.path.join(FIXTURES_DIR, "*.pdf")))

    if not pdf_paths:
        print(f"No sample resumes found in: {FIXTURES_DIR}")
        print(
            "Add 3-5 sample resume PDFs there and re-run:\n"
            "    python -m tests.test_resume_profile_standalone\n"
            "(run from the backend/ directory)"
        )
        return

    print(f"Found {len(pdf_paths)} sample resume(s) in {FIXTURES_DIR}")

    for path in pdf_paths:
        print("\n" + "=" * 70)
        print(f"FILE: {os.path.basename(path)}")
        print("=" * 70)

        with open(path, "rb") as f:
            pdf_content = f.read()

        blocks = detect_sections(pdf_content)
        profile = build_resume_profile(blocks)
        print_profile(profile)


if __name__ == "__main__":
    main()

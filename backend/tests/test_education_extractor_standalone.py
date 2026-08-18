import glob
import os

from app.services.resume_profile import build_resume_profile
from app.services.section_detector import SectionBlock, detect_sections
from app.services.section_extractor import extract_education_section

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "resumes")

# SYNTHETIC sanity checks only, not a substitute for real-fixture validation.
# Unlike certification_extractor.py (an ML model), extract_education_section()
# is deterministic date-anchor segmentation (same _segment_entries() machinery
# as EXPERIENCE/PROJECTS) -- these tests catch behavior CHANGES to that
# machinery, and document its real, known limitations, not "is the model
# good" the way the certification/SkillNER tests do.
#
# Each entry: (case_name, note, input_text, expected_entries)
# expected_entries is the ACTUAL observed output of extract_education_section()
# (confirmed empirically), as a list of (title, date_start, date_end, raw_text)
# tuples -- the section-level function's own shape, before resume_profile.py's
# _to_education_entry() further drops title/skills and folds title into
# raw_text (that conversion is exercised by run_fixture_pass() below instead).
SYNTHETIC_CASES = [
    (
        "clean single entry, range dates",
        "Best case: degree+institution on one line, a clean date range on the next.",
        "B.S. in Computer Science, State University\n2018 - 2022",
        [("B.S. in Computer Science, State University", "2018", "2022", "")],
    ),
    (
        "near-miss: bare years inside prose sentences",
        "Known limitation, not a hallucinated credential: a bare year mentioned "
        "inline inside an ordinary sentence (not a real date-range entry) still "
        "creates a new entry boundary, since _SINGLE_YEAR matches anywhere on a "
        "line, not just whole-line year mentions. The course/bootcamp text is "
        "still preserved (in its own title/raw_text, not lost) -- it's just "
        "misleadingly presented as its own mis-shaped 'entry' rather than folded "
        "into the real degree entry above it. See NOTES.md, Step 3.",
        "B.S. in Computer Science, State University\n2018 - 2022\n"
        "Completed an online SQL certification course in 2021\n"
        "Attended a coding bootcamp information session in 2020",
        [
            ("B.S. in Computer Science, State University", "2018", "2022", ""),
            ("Completed an online SQL certification course in", None, "2021", ""),
            ("Attended a coding bootcamp information session in", None, "2020", ""),
        ],
    ),
    (
        "bare single years, three-line convention (degree / institution / GPA+year)",
        "Known limitation: entry count and end-years come out right, but the "
        "title-resolution heuristic grabs a GPA fragment instead of the degree "
        "name, since the real title sits two lines back from the date anchor. "
        "See NOTES.md, Step 3 -- this is the finding that shaped EducationEntry's "
        "deliberately narrow {date_start, date_end, raw_text} shape (it folds "
        "this 'title', wrong as it is, back into raw_text rather than dropping it).",
        "Bachelor of Engineering - Computer Science Engineering\n"
        "CMR Institute of Technology, Bengaluru\n"
        "8.67, 2027 (Pursuing)",
        [("8.67,", None, "2027", "")],
    ),
]


def run_synthetic_smoke_test() -> None:
    print("=" * 70)
    print("SYNTHETIC SMOKE TESTS (not real-resume data -- see module docstring)")
    print("=" * 70)

    for name, note, text, expected in SYNTHETIC_CASES:
        print(f"\n--- {name} ---\n({note})")
        print(f"Input text:\n{text}\n")

        block = SectionBlock(
            label="EDUCATION",
            header_text=None,
            matched_alias=None,
            match_score=None,
            text=text,
            start_line_index=0,
            end_line_index=text.count("\n"),
        )
        raw_entries = extract_education_section(block)
        result = [(e["title"], e["date_start"], e["date_end"], e["raw_text"]) for e in raw_entries]

        print(f"Extracted {len(result)} entrie(s):")
        for r in result:
            print(f"  {r}")

        if result == expected:
            print("  -> matches expected (known-good) output exactly")
        else:
            print(f"  -> CHANGED from expected: expected={expected} got={result}")
    print()


def print_education_comparison(raw_text: str, entries: list) -> None:
    preview = raw_text[:300].replace("\n", " | ")
    ellipsis = "..." if len(raw_text) > 300 else ""
    print(f"  education_raw ({len(raw_text)} chars): {preview}{ellipsis}")
    print(f"  extracted entries ({len(entries)}):")
    for e in entries:
        print(f"    dates={e.date_start!r}->{e.date_end!r} raw_text={e.raw_text!r}")


def run_fixture_pass() -> None:
    pdf_paths = sorted(glob.glob(os.path.join(FIXTURES_DIR, "*.pdf")))

    if not pdf_paths:
        print(f"No sample resumes found in: {FIXTURES_DIR}")
        return

    print(f"Found {len(pdf_paths)} sample resume(s) in {FIXTURES_DIR}\n")

    # Reusing the existing 4 fixtures -- unlike certifications, these already
    # have real, structurally varied EDUCATION content (multi-entry, GPA
    # lines, coursework lists, both range- and single-year-dated entries), so
    # no dedicated new fixture was needed for this first real-fixture pass.
    for path in pdf_paths:
        print("=" * 70)
        print(f"FILE: {os.path.basename(path)}")
        print("=" * 70)

        with open(path, "rb") as f:
            pdf_content = f.read()

        blocks = detect_sections(pdf_content)
        profile = build_resume_profile(blocks)
        print_education_comparison(profile.education_raw, profile.education)
        print()


def main() -> None:
    run_synthetic_smoke_test()
    run_fixture_pass()


if __name__ == "__main__":
    main()

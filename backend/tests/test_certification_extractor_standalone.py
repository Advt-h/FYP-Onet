import glob
import os

from app.services.certification_extractor import extract_certifications
from app.services.resume_profile import build_resume_profile
from app.services.section_detector import detect_sections

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "resumes")

# SYNTHETIC sanity checks only, not a substitute for real-fixture validation.
# The model's own eval puts its CERTIFICATION label specifically at
# P=0.556/R=0.50/F1=0.526 (see certification_extractor.py docstring), well
# below its ~82 headline average across all entity types -- do not treat a
# clean pass here as evidence the model is trustworthy on real resumes.
#
# Each entry: (case_name, note, input_text, expected_certifications)
# expected_certifications is the ACTUAL observed extract_certifications() output
# for that exact input (confirmed empirically) -- these tests catch behavior
# CHANGES (e.g. after a model/dependency update), they do not claim the model's
# own behavior is correct. Known quirks are called out per case.
SYNTHETIC_CASES = [
    (
        "model-card example",
        "en_cv_info_extr's own HF model-card sample text.",
        "Certifications\nCertified Data Scientist (CDS)\nMachine Learning Specialist Certification",
        ["Certified Data Scientist (CDS)", "Machine Learning Specialist Certification"],
    ),
    (
        "single-line comma-separated list",
        "Known quirk: misses the AWS entry entirely (false negative), and "
        "truncates 'PMP)' to 'PMP' (drops the closing paren) -- both confirmed.",
        "CERTIFICATIONS\nAWS Certified Solutions Architect - Associate, Project "
        "Management Professional (PMP), Google Data Analytics Professional Certificate",
        ["Project Management Professional (PMP", "Google Data Analytics Professional Certificate"],
    ),
    (
        "multi-line block with issuer/date inline",
        "Known quirk: swallows the whole comma-separated line (name + issuer + "
        "year) as one certification string instead of isolating just the name. "
        "Misses the AWS entry again, consistent with the case above.",
        "CERTIFICATIONS\nAWS Certified Solutions Architect - Associate, Amazon Web "
        "Services, 2023\nCertified ScrumMaster (CSM), Scrum Alliance, 2022\nGoogle "
        "Data Analytics Professional Certificate, Coursera, 2021",
        ["Certified ScrumMaster (CSM), Scrum Alliance, 2022",
         "Google Data Analytics Professional Certificate, Coursera, 2021"],
    ),
    (
        "near-miss text -- no real certifications",
        "Course completion, conference attendance, and membership -- none are "
        "certifications. Confirmed: zero hallucinated matches.",
        "CERTIFICATIONS\nCompleted \"Introduction to Machine Learning\" course on "
        "Coursera\nAttended AWS re:Invent 2023 conference\nMember, IEEE Student Chapter",
        [],
    ),
]


def run_synthetic_smoke_test() -> None:
    print("=" * 70)
    print("SYNTHETIC SMOKE TESTS (not real-resume data -- see module docstring)")
    print("=" * 70)

    for name, note, text, expected in SYNTHETIC_CASES:
        print(f"\n--- {name} ---\n({note})")
        print(f"Input text:\n{text}\n")

        result = extract_certifications(text)
        print(f"Extracted {len(result)} certification(s): {result}")

        if {c.lower() for c in result} == {c.lower() for c in expected}:
            print("  -> matches expected (known-good) output exactly")
        else:
            print(f"  -> CHANGED from expected: expected={expected} got={result}")
    print()


def print_certifications_comparison(raw_text: str, certifications: list[str]) -> None:
    preview = raw_text[:300].replace("\n", " | ")
    ellipsis = "..." if len(raw_text) > 300 else ""
    print(f"  certifications_raw ({len(raw_text)} chars): {preview}{ellipsis}")
    print(f"  extracted certifications ({len(certifications)}): {certifications}")


def run_fixture_pass() -> None:
    pdf_paths = sorted(glob.glob(os.path.join(FIXTURES_DIR, "*.pdf")))

    if not pdf_paths:
        print(f"No sample resumes found in: {FIXTURES_DIR}")
        print(
            "Add sample resume PDFs there (ideally at least one with a real "
            "CERTIFICATIONS section) and re-run:\n"
            "    python -m tests.test_certification_extractor_standalone\n"
            "(run from the backend/ directory)"
        )
        return

    print(f"Found {len(pdf_paths)} sample resume(s) in {FIXTURES_DIR}\n")

    any_real_certifications = False
    for path in pdf_paths:
        print("=" * 70)
        print(f"FILE: {os.path.basename(path)}")
        print("=" * 70)

        with open(path, "rb") as f:
            pdf_content = f.read()

        blocks = detect_sections(pdf_content)
        profile = build_resume_profile(blocks)
        print_certifications_comparison(profile.certifications_raw, profile.certifications)
        if profile.certifications_raw.strip():
            any_real_certifications = True
        print()

    if not any_real_certifications:
        print(
            "NOTE: none of the fixtures above had a CERTIFICATIONS section "
            "(certifications_raw was empty for all of them) -- this run has "
            "not actually validated extraction against real data. Add a "
            "fixture resume with a real certifications section to close "
            "that gap."
        )


def main() -> None:
    run_synthetic_smoke_test()
    run_fixture_pass()


if __name__ == "__main__":
    main()

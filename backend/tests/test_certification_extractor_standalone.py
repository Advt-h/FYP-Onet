import glob
import os

from app.services.certification_extractor import extract_certifications
from app.services.resume_profile import build_resume_profile
from app.services.section_detector import detect_sections

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "resumes")

# From en_cv_info_extr's own HF model card ("widget" sample text) -- a
# SYNTHETIC sanity check only, not a substitute for real-fixture validation.
# The model's own eval puts its CERTIFICATION label specifically at
# P=0.556/R=0.50/F1=0.526 (see certification_extractor.py docstring), well
# below its ~82 headline average across all entity types -- do not treat a
# clean pass here as evidence the model is trustworthy on real resumes.
SYNTHETIC_CERTIFICATIONS_TEXT = """Certifications
Certified Data Scientist (CDS)
Machine Learning Specialist Certification"""


def run_synthetic_smoke_test() -> None:
    print("=" * 70)
    print("SYNTHETIC SMOKE TEST (not real-resume data -- see module docstring)")
    print("=" * 70)
    print(f"Input text:\n{SYNTHETIC_CERTIFICATIONS_TEXT}\n")

    result = extract_certifications(SYNTHETIC_CERTIFICATIONS_TEXT)
    print(f"Extracted {len(result)} certification(s): {result}")

    expected = {
        "certified data scientist (cds)",
        "machine learning specialist certification",
    }
    got = {c.lower() for c in result}
    if got == expected:
        print("  -> matches expected output exactly")
    else:
        print(f"  -> DOES NOT match expected output. expected={sorted(expected)} got={sorted(got)}")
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

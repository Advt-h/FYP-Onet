import glob
import os

from app.services.section_detector import detect_sections
from app.services.skill_extractor import extract_skills, extract_skills_with_skillner
from app.services.skillner_matcher import extract_skillner_skills

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "resumes")

# SkillNER's own documented example sentence (README / skill_extractor_class.py
# docstring) -- a SYNTHETIC sanity check only, not a substitute for
# real-fixture validation. Already confirmed working end-to-end against
# en_core_web_sm during investigation: full_matches=['web development'],
# ngram_scored=['python' (fullUni), 'manage projects' (lowSurf, score=2 --
# the reason scores get clamped before scaling), 'english', 'french'].
SYNTHETIC_TEXT = (
    "You are a Python developer with a solid experience in web development "
    "and can manage projects. You quickly adapt to new environments and "
    "speak fluently English and French"
)


def run_synthetic_smoke_test() -> None:
    print("=" * 70)
    print("SYNTHETIC SMOKE TEST (not real-resume data -- see module docstring)")
    print("=" * 70)
    print(f"Input text:\n{SYNTHETIC_TEXT}\n")

    raw = extract_skillner_skills(SYNTHETIC_TEXT)
    print(f"extract_skillner_skills() -- {len(raw)} match(es):")
    for match in sorted(raw, key=lambda m: m["skill"]):
        print(f"  {match}")

    expected_skills = {"web development", "python (programming language)", "project management"}
    got_skills = {m["skill"] for m in raw}
    if expected_skills <= got_skills:
        print("  -> found the expected hard-skill matches")
    else:
        print(f"  -> MISSING expected skills: {expected_skills - got_skills}")

    if all(m["tier"] == 4 and m["method"] == "skillner" for m in raw):
        print("  -> all matches tagged tier=4, method='skillner'")
    else:
        print("  -> UNEXPECTED tier/method on one or more matches")

    if all(0 <= m["score"] <= 100 for m in raw):
        print("  -> all scores within the clamped 0-100 range")
    else:
        print(f"  -> SCORE OUT OF RANGE: {[m for m in raw if not (0 <= m['score'] <= 100)]}")

    certification_leaks = [m for m in raw if "certif" in m["skill"]]
    print(f"  -> certification-shaped names in output (should be none): {certification_leaks}")
    print()

    print("Merge check: extract_skills_with_skillner() vs. extract_skills() alone")
    alias_only = extract_skills(SYNTHETIC_TEXT)
    merged = extract_skills_with_skillner(SYNTHETIC_TEXT)
    alias_only_names = {m["skill"] for m in alias_only}
    merged_names = {m["skill"] for m in merged}
    added_by_skillner = merged_names - alias_only_names
    print(f"  extract_skills() alone: {len(alias_only)} match(es) -> {sorted(alias_only_names)}")
    print(f"  extract_skills_with_skillner(): {len(merged)} match(es) -> {sorted(merged_names)}")
    print(f"  names SkillNER contributed on top of ALIAS_MAP: {sorted(added_by_skillner)}")
    overridden = [m for m in merged if m["skill"] in alias_only_names and m["method"] == "skillner"]
    if overridden:
        print(f"  -> BUG: SkillNER overrode an ALIAS_MAP match: {overridden}")
    else:
        print("  -> confirmed: no ALIAS_MAP match was overridden by a SkillNER one")
    print()


def print_skills_comparison(section_label: str, alias_only: list[dict], merged: list[dict]) -> None:
    alias_names = sorted({m["skill"] for m in alias_only})
    merged_names = sorted({m["skill"] for m in merged})
    skillner_only = sorted(set(merged_names) - set(alias_names))
    print(f"  {section_label}:")
    print(f"    extract_skills() alone ({len(alias_names)}): {alias_names}")
    print(f"    + SkillNER contributed ({len(skillner_only)}): {skillner_only}")


def run_fixture_pass() -> None:
    pdf_paths = sorted(glob.glob(os.path.join(FIXTURES_DIR, "*.pdf")))

    if not pdf_paths:
        print(f"No sample resumes found in: {FIXTURES_DIR}")
        print(
            "Add sample resume PDFs there and re-run:\n"
            "    python -m tests.test_skillner_matcher_standalone\n"
            "(run from the backend/ directory)"
        )
        return

    print(f"Found {len(pdf_paths)} sample resume(s) in {FIXTURES_DIR}\n")

    for path in pdf_paths:
        print("=" * 70)
        print(f"FILE: {os.path.basename(path)}")
        print("=" * 70)

        with open(path, "rb") as f:
            pdf_content = f.read()

        blocks = detect_sections(pdf_content)
        skills_blocks = [b for b in blocks if b.label == "SKILLS"]
        if not skills_blocks:
            print("  (no SKILLS section detected in this fixture)\n")
            continue

        for block in skills_blocks:
            alias_only = extract_skills(block.text)
            merged = extract_skills_with_skillner(block.text)
            print_skills_comparison("SKILLS section", alias_only, merged)
        print()


def main() -> None:
    run_synthetic_smoke_test()
    run_fixture_pass()


if __name__ == "__main__":
    main()

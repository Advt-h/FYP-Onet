import glob
import os

from app.services.section_detector import SectionBlock, detect_sections
from app.services.section_extractor import extract_entries, extract_skills_section

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "resumes")


def print_skills(skills: list[dict]) -> None:
    if not skills:
        print("    (none found)  <-- FLAG: no skills detected")
        return
    names = ", ".join(sorted(s["skill"] for s in skills))
    print(f"    {len(skills)} skill(s): {names}")


def print_entry(i: int, entry: dict) -> None:
    flags = []
    if not entry["skills"]:
        flags.append("no skills found")
    if entry["title"] is None:
        flags.append("no title detected")
    if entry["date_start"] is None:
        flags.append("undated")
    flag_str = f"  <-- FLAG: {', '.join(flags)}" if flags else ""

    print(f"  entry {i}: title={entry['title']!r}{flag_str}")
    print(f"    dates: {entry['date_start']!r} -> {entry['date_end']!r}")
    print_skills(entry["skills"])
    preview = entry["raw_text"][:150].replace("\n", " | ")
    ellipsis = "..." if len(entry["raw_text"]) > 150 else ""
    print(f"    body preview: {preview}{ellipsis}")


def process_block(block: SectionBlock) -> None:
    print(f"\n[{block.label}] lines {block.start_line_index}-{block.end_line_index} "
          f"(header: {block.header_text!r})")

    if block.label == "SKILLS":
        skills = extract_skills_section(block)
        print_skills(skills)
        return

    if block.label in ("EXPERIENCE", "PROJECTS"):
        entries = extract_entries(block)
        print(f"  {len(entries)} entr{'y' if len(entries) == 1 else 'ies'} detected")
        for i, entry in enumerate(entries):
            print_entry(i, entry)
        return

    print("  (not SKILLS/EXPERIENCE/PROJECTS -- skipped, Stage 2 doesn't handle this label yet)")


def main() -> None:
    pdf_paths = sorted(glob.glob(os.path.join(FIXTURES_DIR, "*.pdf")))

    if not pdf_paths:
        print(f"No sample resumes found in: {FIXTURES_DIR}")
        print(
            "Add 3-5 sample resume PDFs there and re-run:\n"
            "    python -m tests.test_section_extractor_standalone\n"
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
        relevant_blocks = [b for b in blocks if b.label in ("SKILLS", "EXPERIENCE", "PROJECTS")]

        if not relevant_blocks:
            print("  No SKILLS/EXPERIENCE/PROJECTS sections detected by section_detector.py")
            continue

        for block in relevant_blocks:
            process_block(block)


if __name__ == "__main__":
    main()

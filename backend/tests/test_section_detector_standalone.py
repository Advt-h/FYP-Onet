import glob
import os

from app.services.section_detector import (
    UNCLASSIFIED,
    HeaderCandidate,
    SectionBlock,
    detect_header_candidates,
    detect_sections,
)

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "resumes")


def print_block(block: SectionBlock) -> None:
    if block.header_text is None:
        header_info = "(preamble - no header line, text before first detected header)"
    else:
        header_info = (
            f"(header line: {block.header_text!r}, "
            f"matched_alias={block.matched_alias!r}, score={block.match_score})"
        )

    print(f"\n[{block.label}] lines {block.start_line_index}-{block.end_line_index} {header_info}")
    preview = block.text[:300].replace("\n", " | ")
    ellipsis = "..." if len(block.text) > 300 else ""
    print(f"    {preview}{ellipsis}")


def print_candidates(candidates: list[HeaderCandidate]) -> None:
    print("\n  --- header candidates (all, incl. non-boundary) ---")
    for c in candidates:
        if c.is_boundary:
            decision = "BOUNDARY"
        elif c.canonical is None:
            decision = "folded (unmatched)"
        elif not c.in_eligible_tier:
            decision = "folded (lower tier)"
        else:
            decision = "folded (override)"
        print(
            f"    line {c.line_index:<4} tier={c.tier_rank} "
            f"eligible_tier={c.in_eligible_tier!s:<5} bold={c.is_bold!s:<5} "
            f"size={c.font_size:<6.2f} -> {decision:<22} "
            f"canonical={c.canonical} alias={c.matched_alias!r} score={c.match_score} "
            f"text={c.text[:50]!r}"
        )


def main() -> None:
    pdf_paths = sorted(glob.glob(os.path.join(FIXTURES_DIR, "*.pdf")))

    if not pdf_paths:
        print(f"No sample resumes found in: {FIXTURES_DIR}")
        print(
            "Add 3-5 sample resume PDFs there (any filenames, e.g. resume_1.pdf, "
            "resume_2.pdf, ...) and re-run this script:\n"
            f"    python tests/test_section_detector_standalone.py\n"
            "(run from the backend/ directory, same as the other *_standalone.py tests)"
        )
        return

    print(f"Found {len(pdf_paths)} sample resume(s) in {FIXTURES_DIR}\n")

    unclassified_ratios = []

    for path in pdf_paths:
        print("=" * 70)
        print(f"FILE: {os.path.basename(path)}")
        print("=" * 70)

        with open(path, "rb") as f:
            pdf_content = f.read()

        blocks = detect_sections(pdf_content)
        candidates = detect_header_candidates(pdf_content)

        for block in blocks:
            print_block(block)

        print_candidates(candidates)

        total_chars = sum(len(b.text) for b in blocks)
        unclassified_chars = sum(len(b.text) for b in blocks if b.label == UNCLASSIFIED)
        ratio = unclassified_chars / total_chars if total_chars else 0.0
        unclassified_ratios.append((os.path.basename(path), ratio))

        detected_labels = sorted({b.label for b in blocks})
        print(f"\n  Detected labels: {detected_labels}")
        print(f"  UNCLASSIFIED share of text: {ratio:.1%}")
        print()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, ratio in unclassified_ratios:
        flag = "  <-- check this one" if ratio > 0.5 else ""
        print(f"  {name:<30} UNCLASSIFIED share={ratio:.1%}{flag}")


if __name__ == "__main__":
    main()

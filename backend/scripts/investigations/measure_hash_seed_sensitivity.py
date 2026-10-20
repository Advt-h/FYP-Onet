"""Measure how much skill extraction depends on PYTHONHASHSEED.

main.py refuses to start unless PYTHONHASHSEED=0, because SkillNER's output was
once seen to change between processes. Before removing that requirement we need
to know *what* varies, and in *which layer*:

    alias_tiers   extract_skills()          ALIAS_MAP / exact / fuzzy (tiers 0-3)
    skillner      extract_skillner_skills() SkillNER (tier 4)
    merged        extract_skills_with_skillner()  what the pipeline actually uses

For each layer and each text this runs the extractor in a fresh process under
several fixed hash seeds and classifies the result:

    identical   same entries, same order, every seed          -> nothing to fix
    order-only  same entries, different order                 -> a sort fixes it
    content     different skills (or tiers/scores) per seed   -> needs a real
                                                                 deterministic tie-break

Fixed seeds rather than "random" so a run can be repeated and compared.

    cd backend
    python scripts\\investigations\\measure_hash_seed_sensitivity.py

Optional:
    --pdf-dir DIR     also run every *.pdf in DIR (your real resumes)
    --txt-dir DIR     also run every *.txt in DIR
    --save FILE       write the seed-0 results to FILE (do this BEFORE a fix)
    --diff FILE       compare seed-0 results to a saved file (do this AFTER a fix)
                      to see how many skills changed against the old behaviour

Exit code is 1 if anything is not fully identical, so after the fix this doubles
as the check that it worked. It does not need PYTHONHASHSEED set; it sets it
itself, per child process.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
LAYERS = ("alias_tiers", "skillner", "merged")
CHILD_TIMEOUT_SECONDS = 900

# Synthetic but shaped like resume text. The typos exercise the fuzzy tier; the
# Visual Studio line is the case NOTES.md recorded as flipping between runs.
BUILTIN_TEXTS = {
    "skills_section": (
        "SKILLS\n"
        "Languages: Python, Java, JavaScript, TypeScript, C++, SQL\n"
        "Frameworks: Django, FastAPI, Flask, React, Node.js, Spring Boot\n"
        "Tools: Git, Docker, Kubernetes, Jenkins, Microsoft Visual Studio, VS Code, Postman\n"
        "Cloud: AWS, GCP, Azure\n"
        "ML: TensorFlow, PyTorch, scikit-learn, pandas, NumPy, OpenCV\n"
    ),
    "visual_studio_case": (
        "Developed internal tooling using Microsoft Visual Studio and Visual Studio Code. "
        "Built extensions with the Visual Studio extensibility API and deployed through "
        "Visual Studio Online pipelines."
    ),
    "typos_for_fuzzy_tier": (
        "Worked with pyhton, kubenetes, tensorflw and postgress databases. "
        "Familiar with dockr containers, javascrpt and typescrip."
    ),
    "ai_ml_resume": (
        "Machine learning engineer with experience in deep learning, natural language "
        "processing, computer vision and reinforcement learning. Built RAG pipelines with "
        "vector databases, fine-tuned transformers, and deployed models with MLOps tooling "
        "such as MLflow and Kubeflow. Strong statistics and data analysis background."
    ),
    "general_business": (
        "Project manager with strong communication, stakeholder management, risk assessment "
        "and budgeting skills. Experience with Agile, Scrum, Jira, Confluence, Microsoft "
        "Excel, PowerPoint, and customer relationship management software."
    ),
    "web_fullstack": (
        "Full stack developer: HTML5, CSS3, REST API design, GraphQL, MongoDB, PostgreSQL, "
        "Redis, Elasticsearch, Apache Kafka, CI/CD with GitHub Actions, unit testing with "
        "Jest and PyTest, Linux administration and shell scripting."
    ),
}


# ---------------------------------------------------------------------------
# Child: run the extractors once, print one RESULT line
# ---------------------------------------------------------------------------


def run_child(corpus_path: str) -> None:
    # Imported here, not at module level: the parent must not pay for (or be
    # affected by) loading spaCy and the vocabularies.
    from app.services.skill_extractor import extract_skills, extract_skills_with_skillner
    from app.services.skillner_matcher import extract_skillner_skills

    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    out = {layer: {} for layer in LAYERS}
    for text_id, text in corpus.items():
        out["alias_tiers"][text_id] = extract_skills(text)
        out["skillner"][text_id] = extract_skillner_skills(text)
        out["merged"][text_id] = extract_skills_with_skillner(text)

    # A marker, because spaCy and friends may print their own noise to stdout.
    print("RESULT:" + json.dumps(out))


# ---------------------------------------------------------------------------
# Classification (pure functions, no I/O)
# ---------------------------------------------------------------------------


def _entry_key(entry: dict) -> str:
    return json.dumps(entry, sort_keys=True)


def classify(runs: dict[int, list[dict]]) -> str:
    """runs: {seed: entries in the order the extractor returned them}."""
    ordered = {tuple(_entry_key(e) for e in entries) for entries in runs.values()}
    if len(ordered) == 1:
        return "identical"
    as_sets = {frozenset(_entry_key(e) for e in entries) for entries in runs.values()}
    if len(as_sets) == 1:
        return "order-only"
    return "content"


def flaky_skills(runs: dict[int, list[dict]]) -> dict[str, int]:
    """Skill name -> number of seeds it appeared in, for names not in every seed."""
    seen: dict[str, int] = {}
    for entries in runs.values():
        for name in {e["skill"] for e in entries}:
            seen[name] = seen.get(name, 0) + 1
    return {name: n for name, n in seen.items() if n != len(runs)}


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------


def load_corpus(pdf_dir: str | None, txt_dir: str | None) -> dict[str, str]:
    corpus = dict(BUILTIN_TEXTS)

    if txt_dir:
        for path in sorted(Path(txt_dir).glob("*.txt")):
            corpus[f"txt:{path.name}"] = path.read_text(encoding="utf-8", errors="replace")

    if pdf_dir:
        from app.services.resume_parser import extract_text_from_pdf

        for path in sorted(Path(pdf_dir).glob("*.pdf")):
            try:
                corpus[f"pdf:{path.name}"] = extract_text_from_pdf(path.read_bytes())
            except Exception as error:  # a bad PDF shouldn't sink the measurement
                print(f"  skipped {path.name}: {error}")

    return corpus


def run_under_seed(seed: int, corpus_path: str) -> dict:
    env = {**os.environ, "PYTHONHASHSEED": str(seed)}
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--child", corpus_path],
        cwd=BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=CHILD_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        raise SystemExit(f"seed {seed}: child failed\n{completed.stderr[-2000:]}")

    for line in reversed(completed.stdout.splitlines()):
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:"):])
    raise SystemExit(f"seed {seed}: child produced no RESULT line\n{completed.stdout[-1000:]}")


def diff_against_saved(current: dict, saved_path: str) -> None:
    saved = json.loads(Path(saved_path).read_text(encoding="utf-8"))
    print(f"\nseed-0 results vs {saved_path}")
    any_change = False
    for layer in LAYERS:
        for text_id, entries in current[layer].items():
            before = {e["skill"] for e in saved.get(layer, {}).get(text_id, [])}
            after = {e["skill"] for e in entries}
            if before == after:
                continue
            any_change = True
            print(f"  [{layer}] {text_id}")
            for name in sorted(before - after):
                print(f"      - {name}")
            for name in sorted(after - before):
                print(f"      + {name}")
    if not any_change:
        print("  no skill-name differences")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--child", metavar="CORPUS_JSON", help=argparse.SUPPRESS)
    parser.add_argument("--pdf-dir")
    parser.add_argument("--txt-dir")
    parser.add_argument("--save", metavar="FILE")
    parser.add_argument("--diff", metavar="FILE")
    args = parser.parse_args()

    if args.child:
        run_child(args.child)
        return 0

    corpus = load_corpus(args.pdf_dir, args.txt_dir)
    print(f"{len(corpus)} texts x {len(SEEDS)} hash seeds {SEEDS}, one fresh process per seed")

    with tempfile.TemporaryDirectory() as scratch:
        corpus_path = str(Path(scratch) / "corpus.json")
        Path(corpus_path).write_text(json.dumps(corpus), encoding="utf-8")

        results: dict[int, dict] = {}
        for seed in SEEDS:
            print(f"  running seed {seed} ...", flush=True)
            results[seed] = run_under_seed(seed, corpus_path)

    worst = {layer: {"identical": 0, "order-only": 0, "content": 0} for layer in LAYERS}
    details: list[str] = []

    for layer in LAYERS:
        for text_id in corpus:
            runs = {seed: results[seed][layer][text_id] for seed in SEEDS}
            verdict = classify(runs)
            worst[layer][verdict] += 1
            if verdict == "content":
                flaky = flaky_skills(runs)
                shown = ", ".join(f"{name} ({n}/{len(SEEDS)})" for name, n in sorted(flaky.items())[:8])
                more = f" +{len(flaky) - 8} more" if len(flaky) > 8 else ""
                details.append(f"  [{layer}] {text_id}: {shown}{more}")
            elif verdict == "order-only":
                details.append(f"  [{layer}] {text_id}: same skills, different order")

    print("\nper layer (texts):")
    print(f"  {'layer':<14}{'identical':>10}{'order-only':>12}{'content':>9}")
    for layer in LAYERS:
        c = worst[layer]
        print(f"  {layer:<14}{c['identical']:>10}{c['order-only']:>12}{c['content']:>9}")

    if details:
        print("\nwhat varied:")
        print("\n".join(details))

    if args.save:
        Path(args.save).write_text(json.dumps(results[0]), encoding="utf-8")
        print(f"\nsaved seed-0 results to {args.save}")
    if args.diff:
        diff_against_saved(results[0], args.diff)

    unstable = any(worst[layer]["order-only"] or worst[layer]["content"] for layer in LAYERS)
    print("\nVERDICT:", "NOT stable across hash seeds" if unstable else "stable: identical under every seed")
    return 1 if unstable else 0


if __name__ == "__main__":
    sys.exit(main())

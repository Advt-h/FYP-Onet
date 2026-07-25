import csv
import re
from functools import lru_cache
from pathlib import Path


SKILLS_FILE = Path(__file__).resolve().parents[2] / "data" / "processed" / "roles_skills.csv"


@lru_cache
def load_skills() -> tuple[str, ...]:
    skills = set()

    with SKILLS_FILE.open("r", encoding="utf-8-sig", errors="replace", newline="") as file:
        sample = file.read(2048)
        file.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
        reader = csv.DictReader(file, dialect=dialect)

        for row in reader:
            skills_text = row.get("Skills", "")
            for skill in skills_text.split(","):
                cleaned_skill = skill.strip()
                if cleaned_skill:
                    skills.add(cleaned_skill)

    return tuple(sorted(skills, key=str.lower))


def extract_skills(text: str) -> list[str]:
    normalized_text = text.lower()
    matched_skills = []

    for skill in load_skills():
        pattern = rf"(?<!\w){re.escape(skill.lower())}(?!\w)"
        if re.search(pattern, normalized_text):
            matched_skills.append(skill)

    return matched_skills

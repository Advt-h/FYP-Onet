from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "processed" / "roles_skills_clean.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "roles_skills_train.csv"

CATEGORY_RULES = [
    (
        "Backend Developer",
        ["backend", "django", "flask", "fastapi", "api developer", "python developer"],
    ),
    (
        "Frontend Developer",
        ["frontend", "react", "angular", "vue", "javascript"],
    ),
    (
        "Full Stack Developer",
        ["full stack", "fullstack", "mern", "mean"],
    ),
    (
        "Data Analyst",
        ["data analyst", "tableau", "power bi", "reporting analyst"],
    ),
    (
        "Data Scientist",
        ["data scientist", "statistical modeling"],
    ),
    (
        "ML Engineer",
        ["machine learning", "ml engineer", "ai engineer", "deep learning"],
    ),
    (
        "DevOps Engineer",
        ["devops", "ci/cd", "docker", "kubernetes", "sre"],
    ),
    (
        "Cloud Engineer",
        ["cloud", "aws", "azure", "gcp"],
    ),
    (
        "Cybersecurity Analyst",
        ["security", "cybersecurity", "penetration", "soc"],
    ),
    (
        "Database Administrator",
        ["database administrator", "dba", "sql administrator"],
    ),
]

DEFAULT_CATEGORY = "Software Engineer"


def categorize_role(role: object) -> str:
    role_text = str(role).lower()

    for category, keywords in CATEGORY_RULES:
        if any(keyword in role_text for keyword in keywords):
            return category

    return DEFAULT_CATEGORY


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    if "role" not in df.columns:
        raise ValueError("Input dataset must contain a 'role' column")

    df["role_category"] = df["role"].apply(categorize_role)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Rows processed: {len(df)}")
    print(f"Role categories created: {df['role_category'].nunique()}")


if __name__ == "__main__":
    main()

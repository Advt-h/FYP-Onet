from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "processed" / "roles_skills.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "roles_skills_clean.csv"

ROLE_COLUMN = "Job Title"
DESCRIPTION_COLUMN = "Job Description"
CERTIFICATIONS_COLUMN = "Certifications"


def clean_skill_value(value: object) -> list[str]:
    if pd.isna(value):
        return []

    text = str(value).strip()
    if not text:
        return []

    normalized = text.replace(";", ",").replace("|", ",").replace("\n", ",")
    return [item.strip().lower() for item in normalized.split(",") if item.strip()]


def combine_skills(row: pd.Series, skill_columns: list[str]) -> str:
    skills = []
    seen = set()

    for column in skill_columns:
        for skill in clean_skill_value(row[column]):
            if skill not in seen:
                seen.add(skill)
                skills.append(skill)

    return " ".join(skills)


def main() -> None:
    df = pd.read_csv(
        INPUT_PATH,
        sep=None,
        engine="python",
        encoding="utf-8-sig",
        encoding_errors="replace",
    )

    required_columns = {ROLE_COLUMN, DESCRIPTION_COLUMN, CERTIFICATIONS_COLUMN}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    skill_columns = [
        column
        for column in df.columns
        if column not in required_columns and not column.startswith("Unnamed:")
    ]
    if not skill_columns:
        raise ValueError("No skill columns found to combine")

    cleaned_df = pd.DataFrame(
        {
            "role": df[ROLE_COLUMN].fillna("").astype(str).str.strip(),
            "description": df[DESCRIPTION_COLUMN].fillna("").astype(str).str.strip(),
            "skills": df.apply(lambda row: combine_skills(row, skill_columns), axis=1),
            "certifications": df[CERTIFICATIONS_COLUMN].fillna("").astype(str).str.strip(),
        }
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Cleaned dataset saved successfully: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

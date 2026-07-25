from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "data" / "processed" / "roles_skills_train.csv"
MODEL_DIR = BASE_DIR / "data" / "artifacts" / "models"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
MODEL_PATH = MODEL_DIR / "role_model.pkl"


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(
        DATASET_PATH,
        encoding="utf-8-sig",
        encoding_errors="replace",
    ).fillna("")

    required_columns = {"description", "skills", "certifications", "role_category"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    return df


def train_model() -> tuple[TfidfVectorizer, LogisticRegression, float, str]:
    df = load_dataset()

    features = (
        df["description"].astype(str).str.strip()
        + " "
        + df["skills"].astype(str).str.strip()
        + " "
        + df["certifications"].astype(str).str.strip()
    )
    labels = df["role_category"].astype(str).str.strip()

    print(f"Number of samples: {len(df)}")
    print(f"Number of classes: {labels.nunique()}")
    print("Class distribution:")
    print(labels.value_counts().to_string())

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels if labels.value_counts().min() > 1 else None,
    )

    vectorizer = TfidfVectorizer()
    x_train_vectors = vectorizer.fit_transform(x_train)
    x_test_vectors = vectorizer.transform(x_test)

    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(x_train_vectors, y_train)

    predictions = model.predict(x_test_vectors)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(model, MODEL_PATH)

    return vectorizer, model, accuracy, report


if __name__ == "__main__":
    _, _, accuracy, report = train_model()
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(report)
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")
    print(f"Model saved to: {MODEL_PATH}")

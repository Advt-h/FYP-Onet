from sqlalchemy import inspect, text

from app.db.database import Base, engine
from app.models import models


def create_tables():
    Base.metadata.create_all(bind=engine)
    add_missing_columns()


def add_missing_columns():
    inspector = inspect(engine)
    table_names = inspector.get_table_names()

    if "recommendation_history" in table_names:
        columns = {
            column["name"]
            for column in inspector.get_columns("recommendation_history")
        }
        if "recommended_certifications" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE recommendation_history ADD COLUMN recommended_certifications JSON")
                )

    if "user_metadata" in table_names:
        columns = {
            column["name"]
            for column in inspector.get_columns("user_metadata")
        }
        if "extractor_version" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE user_metadata ADD COLUMN extractor_version INTEGER")
                )
        if "extracted_certifications" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE user_metadata ADD COLUMN extracted_certifications JSON")
                )
        if "extracted_education" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE user_metadata ADD COLUMN extracted_education JSON")
                )
        if "github_username" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE user_metadata ADD COLUMN github_username VARCHAR")
                )
        if "extracted_github_skills" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE user_metadata ADD COLUMN extracted_github_skills JSON")
                )
        if "github_data_fetched_at" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE user_metadata ADD COLUMN github_data_fetched_at DATETIME")
                )

    # user_profiles wasn't previously covered here (no prior column additions
    # needed it) -- github_username is the first, so this block is new.
    if "user_profiles" in table_names:
        columns = {
            column["name"]
            for column in inspector.get_columns("user_profiles")
        }
        if "github_username" not in columns:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE user_profiles ADD COLUMN github_username VARCHAR")
                )


if __name__ == "__main__":
    create_tables()
    print("Database tables created successfully.")

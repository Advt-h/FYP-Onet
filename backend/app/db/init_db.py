from sqlalchemy import inspect, text

from app.db.database import Base, engine
from app.models import models


def create_tables():
    Base.metadata.create_all(bind=engine)
    add_missing_columns()


def add_missing_columns():
    inspector = inspect(engine)
    if "recommendation_history" not in inspector.get_table_names():
        return

    columns = {
        column["name"]
        for column in inspector.get_columns("recommendation_history")
    }
    if "recommended_certifications" in columns:
        return

    with engine.begin() as connection:
        connection.execute(
            text("ALTER TABLE recommendation_history ADD COLUMN recommended_certifications JSON")
        )


if __name__ == "__main__":
    create_tables()
    print("Database tables created successfully.")

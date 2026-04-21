"""
src/ingest.py

Responsibility: load the raw CSV into SQLite, nothing else.
This script is run once (or re-run to refresh the database).
All downstream code reads from the DB — never from the CSV directly.
"""

import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os
import sys

# Load environment variables from .env file
load_dotenv()


def get_engine():
    """
    Create and return a SQLAlchemy engine connected to our SQLite database.

    SQLAlchemy is an abstraction layer over raw SQLite. It lets us swap
    databases later (e.g. PostgreSQL) without changing any query code.
    """
    db_path = os.getenv("DB_PATH", "db/sales.db")
    engine = create_engine(f"sqlite:///{db_path}")
    return engine


def load_csv(filepath: str) -> pd.DataFrame:
    """
    Read the raw CSV and return a cleaned DataFrame.

    We do minimal cleaning here — just enough to get data into the DB
    in a consistent format. Deep cleaning happens in features.py.
    """
    print(f"[ingest] Reading CSV from {filepath}...")

    df = pd.read_csv(filepath, encoding="latin-1")

    print(f"[ingest] Raw shape: {df.shape}")
    print(f"[ingest] Columns: {list(df.columns)}")

    # Normalise column names: lowercase, replace spaces with underscores
    # This makes SQL queries cleaner — no quoting needed for column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
        .str.replace("/", "_")
    )

    print(f"[ingest] Normalised columns: {list(df.columns)}")

    # Parse date columns — tells pandas these are dates, not strings
    # errors="coerce" turns unparseable dates into NaT instead of crashing
    for col in ["order_date", "ship_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


def ingest(csv_path: str) -> None:
    """
    Full ingestion pipeline: read CSV → push to SQLite table called 'orders'.

    if_exists="replace" drops and recreates the table on each run.
    This makes the script idempotent — safe to re-run without duplicating data.
    index=False means we don't write the pandas row index as a DB column.
    """
    df = load_csv(csv_path)
    engine = get_engine()

    print("[ingest] Writing to SQLite...")

    df.to_sql(
        name="orders",
        con=engine,
        if_exists="replace",
        index=False,
    )

    # Verify the write by reading back the row count
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM orders"))
        count = result.scalar()

    print(f"[ingest] Done. {count} rows written to 'orders' table.")
    print(f"[ingest] Database at: {os.getenv('DB_PATH', 'db/sales.db')}")


if __name__ == "__main__":
    # When run directly: python -m src.ingest
    # We default to the standard path, or accept a custom path as argument
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/superstore.csv"
    ingest(csv_path)
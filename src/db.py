"""
Centralised data access layer. All SQL queries live here.
The app imports functions from this module — never writes SQL directly.
"""

import pandas as pd
import sqlite3
import os
from dotenv import load_dotenv

load_dotenv()


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection using the configured DB path."""
    db_path = os.getenv("DB_PATH", "db/sales.db")
    return sqlite3.connect(db_path)


def get_date_range() -> tuple:
    """Return the min and max order dates available in the database."""
    conn = get_connection()
    df = pd.read_sql("SELECT MIN(order_date) as min_d, MAX(order_date) as max_d FROM orders", conn)
    conn.close()
    return pd.to_datetime(df["min_d"][0]), pd.to_datetime(df["max_d"][0])


def get_categories() -> list:
    """Return sorted list of distinct product categories."""
    conn = get_connection()
    df = pd.read_sql("SELECT DISTINCT category FROM orders ORDER BY category", conn)
    conn.close()
    return df["category"].tolist()


def get_regions() -> list:
    """Return sorted list of distinct regions."""
    conn = get_connection()
    df = pd.read_sql("SELECT DISTINCT region FROM orders ORDER BY region", conn)
    conn.close()
    return df["region"].tolist()


def get_filtered_orders(start_date: str, end_date: str, regions: list, categories: list) -> pd.DataFrame:
    """
    Return order-level rows matching the user's dashboard filters.

    Parameterised query prevents SQL injection — placeholders are
    bound by sqlite3, never interpolated directly into the string.
    """
    placeholders_r = ",".join("?" * len(regions))
    placeholders_c = ",".join("?" * len(categories))

    query = f"""
        SELECT order_date, category, region, sales, profit, quantity
        FROM orders
        WHERE order_date BETWEEN ? AND ?
          AND region   IN ({placeholders_r})
          AND category IN ({placeholders_c})
    """

    params = [start_date, end_date] + regions + categories

    conn = get_connection()
    df = pd.read_sql(query, conn, params=params)
    conn.close()

    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


def get_monthly_revenue_for_forecast(category: str, region: str) -> pd.DataFrame:
    """
    Return full monthly revenue history for a specific category/region.
    Used to construct the lag and rolling features for the forecast.
    """
    query = """
        SELECT
            strftime('%Y-%m-01', order_date) as month,
            SUM(sales) as revenue
        FROM orders
        WHERE category = ? AND region = ?
        GROUP BY month
        ORDER BY month
    """

    conn = get_connection()
    df = pd.read_sql(query, conn, params=[category, region])
    conn.close()

    df["month"] = pd.to_datetime(df["month"])
    return df
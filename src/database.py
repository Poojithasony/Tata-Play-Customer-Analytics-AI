import sqlite3
import pandas as pd
from pathlib import Path

# Database location
DB_PATH = Path("data/tataplay.db")

# Cleaned dataset paths
DATA_DIR = Path("data/clean")

# Load cleaned datasets
subscribers = pd.read_csv(DATA_DIR / "subscribers_clean.csv")
recharges = pd.read_csv(DATA_DIR / "recharges_clean.csv")
plans = pd.read_csv(DATA_DIR / "plans.csv")

# Create SQLite database and tables
with sqlite3.connect(DB_PATH) as connection:

    subscribers.to_sql(
        "subscribers",
        connection,
        if_exists="replace",
        index=False
    )

    recharges.to_sql(
        "recharges",
        connection,
        if_exists="replace",
        index=False
    )

    plans.to_sql(
        "plans",
        connection,
        if_exists="replace",
        index=False
    )

    # Verify tables
    cursor = connection.cursor()
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )

    tables = cursor.fetchall()

    print("DATABASE CREATED SUCCESSFULLY")
    print("\nTables:")

    for table in tables:
        print("-", table[0])

    # Verify row counts
    for table_name in ["subscribers", "recharges", "plans"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
        count = cursor.fetchone()[0]
        print(f"{table_name}: {count} rows")

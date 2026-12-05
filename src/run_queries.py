
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/tataplay.db")
SQL_PATH = Path("sql/queries.sql")

connection = sqlite3.connect(DB_PATH)

# Read all four queries
sql_text = SQL_PATH.read_text(encoding="utf-8")
queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

# Execute and display each query
for number, query in enumerate(queries, start=1):
    print(f"\n{'=' * 50}")
    print(f"QUERY {number}")
    print(f"{'=' * 50}")

    result = pd.read_sql_query(query, connection)
    print(result.head(10).to_string(index=False))
    print("\nRows returned:", len(result))

connection.close()

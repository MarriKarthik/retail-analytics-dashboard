"""Basic checks. Run with:  pytest -q"""
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

DB = Path(__file__).parent / "data" / "retail.db"
QUERIES = Path(__file__).parent / "sql" / "queries.sql"


@pytest.fixture(scope="module", autouse=True)
def _db():
    if not DB.exists():
        import generate_data
        generate_data.main()


def test_tables_not_empty():
    with sqlite3.connect(DB) as con:
        for t in ["customers", "products", "orders", "order_items"]:
            assert con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] > 0


def test_no_orphan_order_items():
    with sqlite3.connect(DB) as con:
        n = con.execute("""SELECT COUNT(*) FROM order_items oi
                           LEFT JOIN orders o ON o.order_id = oi.order_id
                           WHERE o.order_id IS NULL""").fetchone()[0]
    assert n == 0


def test_all_saved_queries_run():
    import re
    parts = re.split(r"^-- name:\s*(.+)$", QUERIES.read_text(), flags=re.MULTILINE)
    with sqlite3.connect(DB) as con:
        for i in range(1, len(parts), 2):
            df = pd.read_sql_query(parts[i + 1].strip(), con)
            assert len(df) > 0, parts[i]

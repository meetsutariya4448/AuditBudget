"""DuckDB relational contract: register tables and run the numbered SQL checks."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .utils import SQL_DIR


def connect(tables: dict[str, pd.DataFrame | Path]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, obj in tables.items():
        if isinstance(obj, Path):
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{obj.as_posix()}')")
        else:
            con.register(name, obj)
    return con


def run_sql(con: duckdb.DuckDBPyConnection, filename: str) -> pd.DataFrame:
    sql = (SQL_DIR / filename).read_text()
    return con.execute(sql).df()

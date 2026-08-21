"""Read-only SQL queries over an uploaded pandas dataset."""

from __future__ import annotations

from dataclasses import dataclass
import re
import sqlite3
from typing import Any

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)


TABLE_NAME = "uploaded_data"
DENIED_AUTHORIZER_CODES = {
    getattr(sqlite3, name)
    for name in [
        "SQLITE_INSERT",
        "SQLITE_UPDATE",
        "SQLITE_DELETE",
        "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TABLE",
        "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_CREATE_TRIGGER",
        "SQLITE_CREATE_VIEW",
        "SQLITE_DROP_INDEX",
        "SQLITE_DROP_TABLE",
        "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TRIGGER",
        "SQLITE_DROP_VIEW",
        "SQLITE_ALTER_TABLE",
        "SQLITE_ATTACH",
        "SQLITE_DETACH",
        "SQLITE_REINDEX",
        "SQLITE_ANALYZE",
        "SQLITE_TRANSACTION",
        "SQLITE_SAVEPOINT",
    ]
    if hasattr(sqlite3, name)
}


@dataclass
class SQLQueryResult:
    data: pd.DataFrame
    truncated: bool
    row_limit: int
    query: str


def quote_identifier(identifier: str) -> str:
    """Quote a SQLite identifier, including names containing spaces."""

    return '"' + str(identifier).replace('"', '""') + '"'


def _sqlite_type(series: pd.Series) -> str:
    if is_bool_dtype(series) or is_integer_dtype(series):
        return "INTEGER"
    if is_float_dtype(series) or is_numeric_dtype(series):
        return "REAL"
    if is_datetime64_any_dtype(series):
        return "DATETIME"
    return "TEXT"


def build_sql_schema(data: pd.DataFrame) -> pd.DataFrame:
    """Return a compact schema table for the SQL editor."""

    rows: list[dict[str, Any]] = []
    for column in data.columns:
        values = data[column].dropna()
        example = "" if values.empty else str(values.iloc[0])[:80]
        rows.append(
            {
                "column": str(column),
                "sql_reference": quote_identifier(str(column)),
                "sql_type": _sqlite_type(data[column]),
                "pandas_type": str(data[column].dtype),
                "example": example,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["column", "sql_reference", "sql_type", "pandas_type", "example"],
    )


def _validate_read_query(query: str) -> str:
    statement = query.strip()
    while statement.endswith(";"):
        statement = statement[:-1].rstrip()
    if not statement:
        raise ValueError("Enter a SQL query.")

    without_comments = re.sub(r"/\*.*?\*/", " ", statement, flags=re.DOTALL)
    without_comments = re.sub(r"--[^\n]*", " ", without_comments).strip()
    if not re.match(r"^(SELECT|WITH)\b", without_comments, flags=re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are allowed.")
    if ";" in statement:
        raise ValueError("Run one SQL statement at a time.")
    return statement


def _read_only_authorizer(
    action_code: int,
    arg1: str | None,
    arg2: str | None,
    _database: str | None,
    _trigger: str | None,
) -> int:
    function_code = getattr(sqlite3, "SQLITE_FUNCTION", -1)
    function_name = str(arg2 or arg1 or "").lower()
    if action_code == function_code and function_name in {
        "load_extension",
        "readfile",
        "writefile",
    }:
        return sqlite3.SQLITE_DENY
    return (
        sqlite3.SQLITE_DENY
        if action_code in DENIED_AUTHORIZER_CODES
        else sqlite3.SQLITE_OK
    )


def execute_readonly_query(
    data: pd.DataFrame,
    query: str,
    row_limit: int = 10_000,
) -> SQLQueryResult:
    """Load the DataFrame into in-memory SQLite and execute a safe query."""

    if not 1 <= row_limit <= 100_000:
        raise ValueError("row_limit must be between 1 and 100,000.")
    statement = _validate_read_query(query)

    connection = sqlite3.connect(":memory:")
    try:
        data.to_sql(TABLE_NAME, connection, index=False, if_exists="replace")
        connection.set_authorizer(_read_only_authorizer)
        progress_calls = [0]

        def query_budget() -> int:
            progress_calls[0] += 1
            return 1 if progress_calls[0] > 10_000 else 0

        connection.set_progress_handler(query_budget, 1_000)
        limited_query = (
            f"SELECT * FROM ({statement}) AS query_result "
            f"LIMIT {int(row_limit) + 1}"
        )
        result = pd.read_sql_query(limited_query, connection)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        raise ValueError(f"SQL error: {exc}") from exc
    finally:
        connection.close()

    truncated = len(result) > row_limit
    if truncated:
        result = result.head(row_limit)
    return SQLQueryResult(
        data=result,
        truncated=truncated,
        row_limit=row_limit,
        query=statement,
    )

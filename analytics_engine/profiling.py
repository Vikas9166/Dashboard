"""Dataset profiling and data-quality scoring."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)


ID_HINTS = {
    "id",
    "code",
    "number",
    "no",
    "sku",
    "invoice",
    "order",
    "phone",
    "mobile",
    "pincode",
    "zipcode",
}
DATE_HINTS = {"date", "time", "month", "year", "day", "created", "updated"}
CATEGORY_HINTS = {
    "category",
    "status",
    "type",
    "group",
    "region",
    "city",
    "state",
    "department",
    "customer",
    "product",
    "employee",
    "supplier",
}
PROFILE_COLUMNS = [
    "column",
    "dtype",
    "role",
    "non_null",
    "null_count",
    "missing_pct",
    "unique_count",
    "unique_pct",
    "example_values",
    "min",
    "max",
    "mean",
    "median",
    "std",
]
MEASURE_HINTS = {
    "amount",
    "revenue",
    "sales",
    "profit",
    "margin",
    "cost",
    "price",
    "rate",
    "quantity",
    "qty",
    "value",
    "duration",
    "days",
    "hours",
    "score",
    "balance",
    "stock",
}


def _tokens(column: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(column).lower()))


def _safe_example(series: pd.Series) -> str:
    values = series.dropna().astype(str).head(3).tolist()
    return ", ".join(value[:50] for value in values)


def _infer_role(series: pd.Series, row_count: int) -> str:
    tokens = _tokens(series.name)
    non_null = int(series.notna().sum())
    unique_count = int(series.nunique(dropna=True))
    unique_ratio = unique_count / max(non_null, 1)

    if is_datetime64_any_dtype(series):
        return "datetime"
    if is_bool_dtype(series):
        return "dimension"
    if tokens & ID_HINTS and unique_ratio >= 0.5:
        return "identifier"
    if is_numeric_dtype(series):
        if tokens & MEASURE_HINTS:
            return "measure"
        low_cardinality_limit = max(10, int(math.sqrt(max(row_count, 1))))
        if (tokens & CATEGORY_HINTS) or unique_count <= low_cardinality_limit:
            return "dimension"
        return "measure"
    if unique_ratio >= 0.98 and non_null >= 10:
        return "identifier"
    if tokens & DATE_HINTS:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            return "datetime"
    if (tokens & CATEGORY_HINTS) or unique_count <= max(30, int(math.sqrt(max(row_count, 1)) * 2)):
        return "dimension"
    return "text"


def _numeric_stats(series: pd.Series) -> dict[str, Any]:
    if not is_numeric_dtype(series) or is_bool_dtype(series):
        return {"min": None, "max": None, "mean": None, "median": None, "std": None}
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {"min": None, "max": None, "mean": None, "median": None, "std": None}
    return {
        "min": float(clean.min()),
        "max": float(clean.max()),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std(ddof=0)),
    }


def build_profile(data: pd.DataFrame) -> pd.DataFrame:
    """Return a column-by-column data dictionary and quality profile."""

    rows: list[dict[str, Any]] = []
    row_count = len(data)
    for column in data.columns:
        series = data[column]
        non_null = int(series.notna().sum())
        null_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        stats = _numeric_stats(series)
        rows.append(
            {
                "column": str(column),
                "dtype": str(series.dtype),
                "role": _infer_role(series, row_count),
                "non_null": non_null,
                "null_count": null_count,
                "missing_pct": round((null_count / max(row_count, 1)) * 100, 2),
                "unique_count": unique_count,
                "unique_pct": round((unique_count / max(non_null, 1)) * 100, 2),
                "example_values": _safe_example(series),
                **stats,
            }
        )
    return pd.DataFrame(rows, columns=PROFILE_COLUMNS)


def _outlier_fraction(data: pd.DataFrame) -> float:
    flags = 0
    values = 0
    for column in data.select_dtypes(include=np.number).columns:
        series = pd.to_numeric(data[column], errors="coerce").dropna()
        if len(series) < 5 or series.nunique() < 5:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr <= 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flags += int(((series < lower) | (series > upper)).sum())
        values += int(series.notna().sum())
    return flags / max(values, 1)


def calculate_quality_score(data: pd.DataFrame) -> dict[str, Any]:
    """Calculate an explainable 0-100 data-quality score.

    Weights: completeness 50%, uniqueness 25%, outlier consistency 15%,
    and header hygiene 10%.
    """

    row_count, column_count = data.shape
    cell_count = max(row_count * column_count, 1)
    missing_cells = int(data.isna().sum().sum()) if column_count else 0
    duplicate_rows = int(data.duplicated().sum()) if row_count else 0
    completeness = 1 - (missing_cells / cell_count)
    uniqueness = 1 - (duplicate_rows / max(row_count, 1))
    consistency = 1 - min(_outlier_fraction(data), 1.0)

    bad_headers = 0
    for column in data.columns:
        label = str(column)
        if label != label.strip() or not label or label.lower().startswith("unnamed"):
            bad_headers += 1
    header_hygiene = 1 - (bad_headers / max(column_count, 1))

    score = round(
        100
        * (
            0.50 * completeness
            + 0.25 * uniqueness
            + 0.15 * consistency
            + 0.10 * header_hygiene
        ),
        1,
    )
    return {
        "score": score,
        "grade": "Excellent" if score >= 90 else "Good" if score >= 75 else "Needs attention" if score >= 60 else "Poor",
        "rows": row_count,
        "columns": column_count,
        "missing_cells": missing_cells,
        "missing_pct": round((missing_cells / cell_count) * 100, 2),
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round((duplicate_rows / max(row_count, 1)) * 100, 2),
        "outlier_value_pct": round((1 - consistency) * 100, 2),
        "components": {
            "completeness": round(completeness * 100, 1),
            "uniqueness": round(uniqueness * 100, 1),
            "consistency": round(consistency * 100, 1),
            "header_hygiene": round(header_hygiene * 100, 1),
        },
    }

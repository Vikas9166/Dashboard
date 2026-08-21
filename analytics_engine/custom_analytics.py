"""User-directed KPI parsing and grouped aggregation."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any, Iterable

import pandas as pd


AGGREGATIONS = {
    "Sum": "sum",
    "Average": "mean",
    "Count": "count",
    "Median": "median",
    "Minimum": "min",
    "Maximum": "max",
}


def _normalize(value: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(value).lower())).strip()


def _best_column_match(text: str, candidates: Iterable[str]) -> str | None:
    target = _normalize(text)
    if not target:
        return None

    best_column: str | None = None
    best_score = 0.0
    for column in candidates:
        candidate = _normalize(column)
        if not candidate:
            continue
        if target == candidate:
            score = 1.0
        elif re.search(rf"\b{re.escape(candidate)}\b", target):
            score = 0.95 + min(len(candidate) / max(len(target), 1), 0.04)
        elif target in candidate:
            score = 0.80
        else:
            target_tokens = set(target.split())
            candidate_tokens = set(candidate.split())
            token_score = len(target_tokens & candidate_tokens) / max(len(candidate_tokens), 1)
            sequence_score = SequenceMatcher(None, target, candidate).ratio()
            score = max(token_score * 0.85, sequence_score * 0.70)
        if score > best_score:
            best_column, best_score = str(column), score
    return best_column if best_score >= 0.48 else None


def parse_kpi_request(
    request: str,
    columns: Iterable[str],
    numeric_columns: Iterable[str],
) -> dict[str, str | None]:
    """Detect group and numeric value columns from a short user request.

    Supported natural forms include ``DPD wise Amount``, ``Amount by DPD``,
    and requests that simply mention two known column names.
    """

    all_columns = [str(column) for column in columns]
    numeric = [str(column) for column in numeric_columns]
    text = _normalize(request)
    if not text:
        return {"group_column": None, "value_column": None, "pattern": None}

    for divider, order in ((" wise ", "group_first"), (" by ", "value_first"), (" across ", "value_first")):
        if divider in f" {text} ":
            left, right = text.split(divider.strip(), maxsplit=1)
            if order == "group_first":
                group = _best_column_match(left, all_columns)
                value = _best_column_match(right, numeric)
            else:
                value = _best_column_match(left, numeric)
                group = _best_column_match(right, all_columns)
            if group or value:
                return {
                    "group_column": group,
                    "value_column": value,
                    "pattern": divider.strip(),
                }

    mentioned = [
        column
        for column in sorted(all_columns, key=lambda item: len(_normalize(item)), reverse=True)
        if re.search(rf"\b{re.escape(_normalize(column))}\b", text)
    ]
    mentioned_numeric = [column for column in mentioned if column in numeric]
    value = mentioned_numeric[-1] if mentioned_numeric else _best_column_match(text, numeric)
    group = next((column for column in mentioned if column != value), None)
    return {"group_column": group, "value_column": value, "pattern": "mentioned fields"}


def build_custom_kpi(
    data: pd.DataFrame,
    group_column: str,
    value_column: str | None,
    aggregation: str = "Sum",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate a user-selected KPI and return chart data plus a summary."""

    if group_column not in data.columns:
        raise ValueError(f"Group column '{group_column}' was not found in the prepared data.")
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"Unsupported aggregation '{aggregation}'.")
    if value_column is not None and value_column not in data.columns:
        raise ValueError(f"Value column '{value_column}' was not found in the prepared data.")

    group_values = data[group_column]
    if value_column is None:
        grouped = data.groupby(group_values, dropna=False).size().rename("KPI Value").reset_index()
        overall_value: float | int = int(len(data))
        value_label = "Record Count"
        effective_aggregation = "Count"
    else:
        values = pd.to_numeric(data[value_column], errors="coerce")
        if not values.notna().any():
            raise ValueError(f"'{value_column}' does not contain usable numeric values.")
        working = pd.DataFrame({group_column: group_values, "KPI Value": values})
        grouped_object = working.groupby(group_column, dropna=False)["KPI Value"]
        function = AGGREGATIONS[aggregation]
        grouped = grouped_object.agg(function).reset_index()
        valid = values.dropna()
        if function == "sum":
            overall_value = float(valid.sum())
        elif function == "mean":
            overall_value = float(valid.mean())
        elif function == "count":
            overall_value = int(valid.count())
        elif function == "median":
            overall_value = float(valid.median())
        elif function == "min":
            overall_value = float(valid.min())
        else:
            overall_value = float(valid.max())
        value_label = value_column
        effective_aggregation = aggregation

    grouped["Display Group"] = grouped[group_column].map(
        lambda value: "Unknown" if pd.isna(value) else str(value)
    )
    numeric_values = pd.to_numeric(grouped["KPI Value"], errors="coerce")
    valid_group_values = numeric_values.dropna()
    if valid_group_values.empty:
        top_group, top_value = None, None
    else:
        top_index = valid_group_values.idxmax()
        top_group = grouped.loc[top_index, "Display Group"]
        top_value = float(numeric_values.loc[top_index])

    summary = {
        "group_column": group_column,
        "value_column": value_label,
        "aggregation": effective_aggregation,
        "overall_value": overall_value,
        "group_count": int(grouped[group_column].nunique(dropna=False)),
        "top_group": top_group,
        "top_value": top_value,
        "source_rows": int(len(data)),
    }
    return grouped, summary

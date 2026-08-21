"""Generate explainable chart recommendations without a plotting dependency."""

from __future__ import annotations

from typing import Any

import pandas as pd


def role_columns(profile: pd.DataFrame) -> dict[str, list[str]]:
    roles = {role: [] for role in ["measure", "dimension", "datetime", "identifier", "text"]}
    if profile.empty:
        return roles
    for role, group in profile.groupby("role", sort=False):
        roles.setdefault(str(role), [])
        roles[str(role)] = group["column"].astype(str).tolist()
    return roles


def recommend_charts(
    data: pd.DataFrame,
    profile: pd.DataFrame,
    primary_metric: str | None = None,
    date_column: str | None = None,
    category_column: str | None = None,
    max_charts: int = 6,
) -> list[dict[str, Any]]:
    """Return chart instructions that the UI can render with any library."""

    roles = role_columns(profile)
    measures = [column for column in roles.get("measure", []) if column in data]
    dimensions = [column for column in roles.get("dimension", []) if column in data]
    dates = [column for column in roles.get("datetime", []) if column in data]
    metric = primary_metric if primary_metric in data else (measures[0] if measures else None)
    date = date_column if date_column in data else (dates[0] if dates else None)
    category = (
        category_column
        if category_column in data
        else (dimensions[0] if dimensions else None)
    )

    specs: list[dict[str, Any]] = []
    if date and metric:
        specs.append(
            {
                "type": "line",
                "title": f"{metric} trend over time",
                "x": date,
                "y": metric,
                "aggregation": "sum",
                "reason": "A date and numeric measure were detected, so a time trend is decision-useful.",
            }
        )
    if category and metric:
        specs.append(
            {
                "type": "bar",
                "title": f"{metric} by {category}",
                "x": category,
                "y": metric,
                "aggregation": "sum",
                "limit": 15,
                "reason": "Compares the primary measure across the most important categories.",
            }
        )
    if category:
        specs.append(
            {
                "type": "count_bar",
                "title": f"Record count by {category}",
                "x": category,
                "y": None,
                "aggregation": "count",
                "limit": 15,
                "reason": "Shows workload or transaction concentration by category.",
            }
        )
    if metric:
        specs.append(
            {
                "type": "histogram",
                "title": f"Distribution of {metric}",
                "x": metric,
                "y": None,
                "aggregation": None,
                "reason": "Reveals the normal range, skew, and extreme values of the primary measure.",
            }
        )
    if category and metric and data[category].nunique(dropna=True) <= 20:
        specs.append(
            {
                "type": "box",
                "title": f"{metric} spread by {category}",
                "x": category,
                "y": metric,
                "aggregation": None,
                "limit": 12,
                "reason": "Compares typical values and outliers between categories.",
            }
        )

    secondary = next((column for column in measures if column != metric), None)
    if metric and secondary:
        specs.append(
            {
                "type": "scatter",
                "title": f"Relationship: {metric} vs {secondary}",
                "x": metric,
                "y": secondary,
                "color": category,
                "aggregation": None,
                "reason": "Tests whether two numeric measures move together.",
            }
        )
    if len(measures) >= 2:
        specs.append(
            {
                "type": "correlation",
                "title": "Measure correlation matrix",
                "columns": measures[:10],
                "aggregation": None,
                "reason": "Highlights measures that may share a common driver.",
            }
        )
    return specs[:max_charts]

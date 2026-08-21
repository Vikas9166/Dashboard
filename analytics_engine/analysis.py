"""Deterministic KPI, insight, and action-matrix generation."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from .chart_specs import recommend_charts, role_columns
from .models import AnalysisResult, CleaningResult
from .profiling import build_profile


INSIGHT_COLUMNS = ["area", "title", "finding", "evidence", "business_implication", "severity"]
ACTION_COLUMNS = [
    "priority",
    "area",
    "issue_or_opportunity",
    "evidence",
    "business_impact",
    "recommended_action",
    "suggested_owner",
    "timeline",
    "success_measure",
]
PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
METRIC_PREFERENCE = [
    "revenue",
    "sales",
    "amount",
    "profit",
    "quantity",
    "qty",
    "cost",
    "value",
    "duration",
]
POSITIVE_METRIC_HINTS = {
    "sales",
    "revenue",
    "amount",
    "quantity",
    "qty",
    "cost",
    "price",
    "value",
}


def _tokens(label: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(label).lower()))


def _preferred(columns: list[str], words: list[str]) -> str | None:
    for word in words:
        for column in columns:
            if word in _tokens(column):
                return column
    return columns[0] if columns else None


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "N/A"
    number = float(value)
    absolute = abs(number)
    if absolute >= 1_000_000_000:
        return f"{number / 1_000_000_000:.{digits}f}B"
    if absolute >= 1_000_000:
        return f"{number / 1_000_000:.{digits}f}M"
    if absolute >= 1_000:
        return f"{number / 1_000:.{digits}f}K"
    return f"{number:,.{digits}f}"


def _add_insight(
    rows: list[dict[str, Any]],
    area: str,
    title: str,
    finding: str,
    evidence: str,
    implication: str,
    severity: str,
) -> None:
    rows.append(
        {
            "area": area,
            "title": title,
            "finding": finding,
            "evidence": evidence,
            "business_implication": implication,
            "severity": severity,
        }
    )


def _add_action(
    rows: list[dict[str, Any]],
    priority: str,
    area: str,
    issue: str,
    evidence: str,
    impact: str,
    action: str,
    owner: str,
    timeline: str,
    success_measure: str,
) -> None:
    rows.append(
        {
            "priority": priority,
            "area": area,
            "issue_or_opportunity": issue,
            "evidence": evidence,
            "business_impact": impact,
            "recommended_action": action,
            "suggested_owner": owner,
            "timeline": timeline,
            "success_measure": success_measure,
        }
    )


def _trend_summary(data: pd.DataFrame, date: str, metric: str) -> dict[str, Any] | None:
    frame = data[[date, metric]].dropna().copy()
    if len(frame) < 3:
        return None
    frame[date] = pd.to_datetime(frame[date], errors="coerce")
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.dropna().sort_values(date)
    if len(frame) < 3 or frame[date].nunique() < 2:
        return None

    span_days = max((frame[date].max() - frame[date].min()).days, 1)
    frequency = "YS" if span_days > 1095 else "MS" if span_days > 120 else "W" if span_days > 35 else "D"
    periods = (
        frame.set_index(date)[metric]
        .resample(frequency)
        .sum(min_count=1)
        .dropna()
    )
    if len(periods) < 2:
        return None
    first, last = float(periods.iloc[0]), float(periods.iloc[-1])
    change_pct = None if first == 0 else ((last - first) / abs(first)) * 100
    x = np.arange(len(periods), dtype=float)
    slope = float(np.polyfit(x, periods.to_numpy(dtype=float), 1)[0]) if len(periods) >= 2 else 0.0
    return {
        "first": first,
        "last": last,
        "change_pct": change_pct,
        "slope": slope,
        "periods": len(periods),
        "frequency": frequency,
        "start": periods.index[0],
        "end": periods.index[-1],
    }


def _build_kpis(
    data: pd.DataFrame,
    cleaning: CleaningResult,
    metric: str | None,
    category: str | None,
    date: str | None,
) -> list[dict[str, Any]]:
    kpis: list[dict[str, Any]] = [
        {"label": "Prepared records", "value": f"{len(data):,}", "raw_value": len(data), "help": "Rows available after preparation"},
        {"label": "Data quality", "value": f"{cleaning.quality_after['score']:.1f}/100", "raw_value": cleaning.quality_after["score"], "help": cleaning.quality_after["grade"]},
    ]
    if metric and metric in data:
        values = pd.to_numeric(data[metric], errors="coerce").dropna()
        if not values.empty:
            kpis.extend(
                [
                    {"label": f"Total {metric}", "value": _fmt(values.sum()), "raw_value": float(values.sum()), "help": "Sum across prepared records"},
                    {"label": f"Average {metric}", "value": _fmt(values.mean()), "raw_value": float(values.mean()), "help": "Arithmetic mean"},
                ]
            )
    if category and category in data:
        kpis.append(
            {
                "label": f"Unique {category}",
                "value": f"{data[category].nunique(dropna=True):,}",
                "raw_value": int(data[category].nunique(dropna=True)),
                "help": "Distinct categories",
            }
        )
    if date and date in data:
        valid_dates = pd.to_datetime(data[date], errors="coerce").dropna()
        if not valid_dates.empty:
            kpis.append(
                {
                    "label": "Latest data date",
                    "value": valid_dates.max().strftime("%d %b %Y"),
                    "raw_value": valid_dates.max().isoformat(),
                    "help": "Most recent record in the dataset",
                }
            )
    return kpis[:6]


def build_analysis(
    cleaning: CleaningResult,
    profile: pd.DataFrame | None = None,
    primary_metric: str | None = None,
    date_column: str | None = None,
    category_column: str | None = None,
) -> AnalysisResult:
    """Generate KPIs, insights, recommended charts, and an action matrix."""

    data = cleaning.data
    profile = build_profile(data) if profile is None else profile
    roles = role_columns(profile)
    measures = [column for column in roles.get("measure", []) if column in data]
    dimensions = [column for column in roles.get("dimension", []) if column in data]
    dates = [column for column in roles.get("datetime", []) if column in data]

    metric = (
        primary_metric
        if primary_metric in data and pd.api.types.is_numeric_dtype(data[primary_metric])
        else _preferred(measures, METRIC_PREFERENCE)
    )
    date = date_column if date_column in data else (dates[0] if dates else None)
    category = category_column if category_column in data else (dimensions[0] if dimensions else None)

    insights: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    before, after = cleaning.quality_before, cleaning.quality_after
    delta = after["score"] - before["score"]
    _add_insight(
        insights,
        "Data quality",
        "Preparation quality result",
        f"The prepared dataset scores {after['score']:.1f}/100 ({after['grade']}).",
        f"Quality moved from {before['score']:.1f} to {after['score']:.1f} ({delta:+.1f} points).",
        "Higher-quality input reduces KPI errors and makes operational decisions more dependable.",
        "High" if after["score"] < 60 else "Medium" if after["score"] < 75 else "Low",
    )

    if before["missing_pct"] >= 2:
        priority = "High" if before["missing_pct"] >= 15 else "Medium"
        _add_action(
            actions,
            priority,
            "Data quality",
            "Missing values entered the dataset",
            f"{before['missing_cells']:,} cells ({before['missing_pct']:.1f}%) were missing before treatment.",
            "Imputation can preserve analysis continuity but may hide upstream capture problems.",
            "Make mandatory fields explicit at the source, add validation rules, and review the cleaning log by column.",
            "Data Owner / Process Owner",
            "Within 2 weeks",
            "Raw missing-cell rate below 2%",
        )
    if before["duplicate_rows"]:
        priority = "High" if before["duplicate_pct"] >= 5 else "Medium"
        _add_action(
            actions,
            priority,
            "Data quality",
            "Duplicate transactions or records",
            f"{before['duplicate_rows']:,} exact duplicates ({before['duplicate_pct']:.1f}% of rows) were detected.",
            "Duplicates inflate totals and can cause incorrect workload, revenue, inventory, or cost KPIs.",
            "Create a unique business key, block duplicate submissions, and audit the data import process.",
            "System Administrator",
            "Within 1 week",
            "Duplicate rate below 0.5%",
        )

    if not cleaning.outlier_summary.empty:
        total_outliers = int(cleaning.outlier_summary["outlier_count"].sum())
        top = cleaning.outlier_summary.sort_values("outlier_count", ascending=False).iloc[0]
        _add_insight(
            insights,
            "Data quality",
            "Potential extreme values found",
            f"{total_outliers:,} possible outlier values were detected across numeric fields.",
            f"The largest flag count is in {top['column']} ({int(top['outlier_count']):,} values; {top['outlier_pct']:.1f}%).",
            "Extreme values may be valid exceptions or entry errors; both need separate handling.",
            "Medium",
        )
        _add_action(
            actions,
            "Medium",
            "Data quality",
            "Outliers require business validation",
            f"{total_outliers:,} values fall outside IQR limits; current treatment is '{top['treatment']}'.",
            "Unvalidated extremes can distort averages, forecasts, and resource plans.",
            "Review flagged source records with domain owners; correct errors and document valid exceptions.",
            "Business Analyst + Process Owner",
            "Within 1 week",
            "100% of high-value outliers classified as valid or corrected",
        )

    if metric:
        values = pd.to_numeric(data[metric], errors="coerce").dropna()
        if not values.empty:
            total, mean, median = float(values.sum()), float(values.mean()), float(values.median())
            _add_insight(
                insights,
                "Performance",
                f"Primary measure: {metric}",
                f"Total {_fmt(total)} with an average of {_fmt(mean)} per record.",
                f"Median {_fmt(median)} across {len(values):,} valid observations.",
                "The median-versus-average gap helps identify whether a small number of large records drives performance.",
                "Low",
            )

            cv = None if abs(mean) < 1e-12 else abs(float(values.std(ddof=0)) / mean)
            if cv is not None and cv >= 0.75 and len(values) >= 5:
                _add_insight(
                    insights,
                    "Performance",
                    f"High variability in {metric}",
                    f"{metric} varies substantially between records.",
                    f"Coefficient of variation is {cv:.2f}; standard deviation is {_fmt(values.std(ddof=0))}.",
                    "Plans based only on the average may understate peaks and operational risk.",
                    "High" if cv >= 1.5 else "Medium",
                )
                _add_action(
                    actions,
                    "High" if cv >= 1.5 else "Medium",
                    "Planning",
                    f"High variability in {metric}",
                    f"Coefficient of variation: {cv:.2f}.",
                    "Capacity, cash flow, or inventory plans may be unstable.",
                    f"Segment {metric} by {category or 'business category'}, use percentile-based planning, and set exception thresholds.",
                    "Planning / Operations Team",
                    "Next planning cycle",
                    "Forecast error and exception frequency reduced",
                )

            skew = float(values.skew()) if len(values) >= 3 else 0.0
            if math.isfinite(skew) and abs(skew) >= 1.5:
                direction = "right" if skew > 0 else "left"
                _add_insight(
                    insights,
                    "Performance",
                    f"{metric} is strongly {direction}-skewed",
                    "A small portion of records differs materially from the typical value.",
                    f"Skewness is {skew:.2f}; average {_fmt(mean)} versus median {_fmt(median)}.",
                    "Use median and percentiles alongside the average when setting targets.",
                    "Medium",
                )

            if _tokens(metric) & POSITIVE_METRIC_HINTS:
                negatives = int((values < 0).sum())
                if negatives:
                    _add_action(
                        actions,
                        "High" if negatives / len(values) >= 0.05 else "Medium",
                        "Control",
                        f"Negative values in {metric}",
                        f"{negatives:,} records ({negatives / len(values):.1%}) contain negative values.",
                        "These may be returns/credits or entry errors and can materially change totals.",
                        "Classify each negative as an approved adjustment or error and add reason-code validation.",
                        "Finance / Data Owner",
                        "Within 3 business days",
                        "Every negative record has a valid reason code",
                    )

    trend = _trend_summary(data, date, metric) if date and metric else None
    if trend and trend["change_pct"] is not None:
        change = float(trend["change_pct"])
        direction = "increased" if change >= 0 else "decreased"
        severity = "High" if change <= -15 else "Medium" if abs(change) >= 5 else "Low"
        _add_insight(
            insights,
            "Trend",
            f"{metric} {direction} over the observed period",
            f"Periodic {metric} {direction} by {abs(change):.1f}% from first to latest period.",
            f"First {_fmt(trend['first'])}; latest {_fmt(trend['last'])}; {trend['periods']} comparable periods.",
            "A sustained decline needs root-cause review; sustained growth needs capacity and cash-flow readiness.",
            severity,
        )
        if change <= -10:
            _add_action(
                actions,
                "High" if change <= -20 else "Medium",
                "Performance",
                f"Declining {metric} trend",
                f"First-to-latest period change is {change:.1f}%.",
                "If the decline continues, targets and resource utilization may be missed.",
                f"Break the decline down by {category or 'available categories'}, identify the top three drivers, and assign recovery actions.",
                "Department Head",
                "Review within 5 business days",
                f"{metric} trend stabilizes or returns to target",
            )
        elif change >= 20:
            _add_action(
                actions,
                "Medium",
                "Growth readiness",
                f"Rapid growth in {metric}",
                f"First-to-latest period change is +{change:.1f}%.",
                "Growth can create capacity, inventory, quality, or cash-flow constraints.",
                "Validate capacity, working capital, and service levels against the latest run rate.",
                "Operations + Finance",
                "Before next planning cycle",
                "Capacity and working capital cover forecast demand",
            )

    if category:
        category_series = data[category].fillna("Unknown").astype(str)
        if metric:
            grouped = (
                pd.DataFrame({category: category_series, metric: pd.to_numeric(data[metric], errors="coerce")})
                .dropna(subset=[metric])
                .groupby(category, dropna=False)[metric]
                .sum()
                .sort_values(ascending=False)
            )
            denominator = float(grouped.sum()) if not grouped.empty else 0.0
            if not grouped.empty and denominator > 0:
                top_name, top_value = str(grouped.index[0]), float(grouped.iloc[0])
                share = top_value / denominator * 100
                _add_insight(
                    insights,
                    "Concentration",
                    f"Top {category}: {top_name}",
                    f"{top_name} contributes {share:.1f}% of total {metric}.",
                    f"Contribution {_fmt(top_value)} out of {_fmt(denominator)}.",
                    "High concentration may represent a strong segment or a dependency risk.",
                    "High" if share >= 60 else "Medium" if share >= 40 else "Low",
                )
                if share >= 50:
                    _add_action(
                        actions,
                        "High" if share >= 70 else "Medium",
                        "Concentration risk",
                        f"Dependence on {top_name}",
                        f"One {category} contributes {share:.1f}% of {metric}.",
                        "A disruption in the leading segment could materially affect overall results.",
                        "Create a retention plan for the leader and a diversification plan for the next three categories.",
                        "Business Owner",
                        "Within 30 days",
                        f"Top {category} share moves below an approved threshold",
                    )
        else:
            counts = category_series.value_counts()
            if not counts.empty:
                share = counts.iloc[0] / max(len(category_series), 1) * 100
                _add_insight(
                    insights,
                    "Concentration",
                    f"Most common {category}: {counts.index[0]}",
                    f"{counts.index[0]} represents {share:.1f}% of records.",
                    f"{int(counts.iloc[0]):,} of {len(category_series):,} prepared records.",
                    "Record concentration can identify the main workload or data-collection bias.",
                    "Medium" if share >= 50 else "Low",
                )

    if len(measures) >= 2:
        numeric = data[measures[:15]].apply(pd.to_numeric, errors="coerce")
        correlations = numeric.corr()
        pairs: list[tuple[float, str, str]] = []
        for i, left in enumerate(correlations.columns):
            for right in correlations.columns[i + 1 :]:
                value = correlations.loc[left, right]
                if pd.notna(value):
                    pairs.append((abs(float(value)), left, right))
        if pairs:
            strength, left, right = max(pairs)
            signed = float(correlations.loc[left, right])
            if strength >= 0.75:
                _add_insight(
                    insights,
                    "Drivers",
                    f"Strong relationship between {left} and {right}",
                    f"The two measures move {'together' if signed > 0 else 'in opposite directions'}.",
                    f"Pearson correlation is {signed:.2f} across available paired values.",
                    "This is a prioritization clue, not proof that one measure causes the other.",
                    "Medium",
                )

    if not metric:
        _add_action(
            actions,
            "High",
            "Analytics readiness",
            "No continuous numeric KPI field detected",
            "The tool could not identify a measure suitable for totals, averages, or trends.",
            "Automated performance analysis is limited to counts and categories.",
            "Add or map a numeric business outcome such as amount, quantity, duration, cost, or score.",
            "Data Owner",
            "Before publishing the dashboard",
            "At least one verified numeric measure is available",
        )
    if not date:
        _add_action(
            actions,
            "Low",
            "Analytics readiness",
            "No date field detected",
            "Time-based trend analysis could not be generated.",
            "The dashboard cannot distinguish improvement, decline, or seasonality over time.",
            "Add a transaction/event date or map the correct date column.",
            "Data Owner",
            "Next data refresh",
            "A valid date is present for at least 95% of records",
        )

    if not actions:
        _add_action(
            actions,
            "Low",
            "Governance",
            "Maintain current data quality",
            f"Prepared data quality is {after['score']:.1f}/100 and no material rule-based alerts were triggered.",
            "Quality can degrade as source systems and processes change.",
            "Schedule a recurring data-quality review and keep KPI definitions approved by business owners.",
            "Data Owner",
            "Monthly",
            "Quality score remains at or above current level",
        )

    insight_frame = pd.DataFrame(insights, columns=INSIGHT_COLUMNS)
    if not insight_frame.empty:
        insight_frame["_order"] = insight_frame["severity"].map(PRIORITY_ORDER).fillna(9)
        insight_frame = insight_frame.sort_values(["_order", "area"]).drop(columns="_order").reset_index(drop=True)

    action_frame = pd.DataFrame(actions, columns=ACTION_COLUMNS)
    action_frame["_order"] = action_frame["priority"].map(PRIORITY_ORDER).fillna(9)
    action_frame = action_frame.sort_values(["_order", "area"]).drop(columns="_order").reset_index(drop=True)

    charts = recommend_charts(
        data,
        profile,
        primary_metric=metric,
        date_column=date,
        category_column=category,
    )
    selected = {"primary_metric": metric, "date_column": date, "category_column": category}
    return AnalysisResult(
        kpis=_build_kpis(data, cleaning, metric, category, date),
        insights=insight_frame,
        actions=action_frame,
        chart_specs=charts,
        roles=roles,
        selected=selected,
    )

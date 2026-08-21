"""Explainable data-cleaning pipeline."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

from .models import CleaningConfig, CleaningResult
from .profiling import DATE_HINTS, ID_HINTS, calculate_quality_score


LOG_COLUMNS = ["step", "column", "action", "affected_rows", "details"]
OUTLIER_COLUMNS = [
    "column",
    "outlier_count",
    "outlier_pct",
    "lower_bound",
    "upper_bound",
    "treatment",
]


def _column_tokens(column: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(column).lower()))


def _append_log(
    entries: list[dict[str, Any]],
    step: str,
    column: str,
    action: str,
    affected_rows: int,
    details: str,
) -> None:
    entries.append(
        {
            "step": step,
            "column": column,
            "action": action,
            "affected_rows": int(affected_rows),
            "details": details,
        }
    )


def _clean_column_names(columns: pd.Index) -> tuple[list[str], list[tuple[str, str]]]:
    names: list[str] = []
    changes: list[tuple[str, str]] = []
    used: dict[str, int] = {}
    for position, original in enumerate(columns, start=1):
        source = str(original)
        cleaned = re.sub(r"\s+", " ", source.replace("\n", " ")).strip()
        if not cleaned or cleaned.lower().startswith("unnamed"):
            cleaned = f"Column {position}"
        base = cleaned
        used[base] = used.get(base, 0) + 1
        if used[base] > 1:
            cleaned = f"{base} ({used[base]})"
        names.append(cleaned)
        if cleaned != source:
            changes.append((source, cleaned))
    return names, changes


def _standardize_missing(
    data: pd.DataFrame, config: CleaningConfig, entries: list[dict[str, Any]]
) -> pd.DataFrame:
    tokens = {token.strip().lower() for token in config.missing_tokens}
    for column in data.select_dtypes(include=["object", "string"]).columns:
        series = data[column]
        before_missing = int(series.isna().sum())

        def normalize(value: Any) -> Any:
            if pd.isna(value):
                return pd.NA
            if isinstance(value, str):
                stripped = value.strip()
                if stripped.lower() in tokens:
                    return pd.NA
                return stripped if config.trim_text else value
            return value

        normalized = series.map(normalize)
        new_missing = int(normalized.isna().sum()) - before_missing
        trimmed = 0
        if config.trim_text:
            comparable = series.notna() & normalized.notna()
            trimmed = int(
                (
                    series.loc[comparable].astype(str)
                    != normalized.loc[comparable].astype(str)
                ).sum()
            )
        data[column] = normalized
        if trimmed:
            _append_log(
                entries,
                "Standardize",
                str(column),
                "Trimmed leading/trailing whitespace",
                trimmed,
                "Text values were trimmed; internal spacing was preserved.",
            )
        if new_missing:
            _append_log(
                entries,
                "Standardize",
                str(column),
                "Converted blank tokens to missing values",
                new_missing,
                "Configured blank markers were converted to true null values.",
            )
    return data


def _parse_number(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()").replace(",", "")
    text = re.sub(r"[₹$€£%]", "", text).strip()
    number = float(text)
    return -number if negative else number


def _infer_object_types(
    data: pd.DataFrame, entries: list[dict[str, Any]]
) -> pd.DataFrame:
    for column in list(data.select_dtypes(include=["object", "string"]).columns):
        series = data[column]
        non_null = series.dropna()
        if non_null.empty:
            continue
        tokens = _column_tokens(column)
        lowered = non_null.astype(str).str.strip().str.lower()

        boolean_map = {
            "yes": True,
            "y": True,
            "true": True,
            "1": True,
            "no": False,
            "n": False,
            "false": False,
            "0": False,
        }
        if lowered.isin(boolean_map).all() and lowered.nunique() <= 2:
            data[column] = series.map(
                lambda value: pd.NA
                if pd.isna(value)
                else boolean_map[str(value).strip().lower()]
            ).astype("boolean")
            _append_log(
                entries,
                "Type inference",
                str(column),
                "Converted to boolean",
                int(non_null.size),
                "Detected consistent Yes/No or True/False values.",
            )
            continue

        if tokens & DATE_HINTS:
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            success = float(parsed.notna().sum() / max(series.notna().sum(), 1))
            if success >= 0.8:
                data[column] = parsed
                _append_log(
                    entries,
                    "Type inference",
                    str(column),
                    "Converted to date/time",
                    int(parsed.notna().sum()),
                    f"{success:.0%} of non-blank values parsed successfully.",
                )
                continue

        if not (tokens & ID_HINTS):
            parsed_number = series.map(
                lambda value: np.nan if pd.isna(value) else _safe_parse_number(value)
            )
            success = float(parsed_number.notna().sum() / max(series.notna().sum(), 1))
            if success >= 0.9:
                data[column] = pd.to_numeric(parsed_number, errors="coerce")
                _append_log(
                    entries,
                    "Type inference",
                    str(column),
                    "Converted to numeric",
                    int(parsed_number.notna().sum()),
                    f"{success:.0%} of non-blank values parsed successfully.",
                )
    return data


def _safe_parse_number(value: Any) -> float:
    try:
        return _parse_number(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan


def _fill_missing(
    data: pd.DataFrame, config: CleaningConfig, entries: list[dict[str, Any]]
) -> pd.DataFrame:
    for column in data.columns:
        series = data[column]
        missing = int(series.isna().sum())
        if not missing:
            continue

        fill_value: Any = None
        method = ""
        if is_datetime64_any_dtype(series):
            if config.datetime_missing == "keep":
                continue
            if config.datetime_missing == "forward_fill":
                before = int(series.isna().sum())
                data[column] = series.ffill().bfill()
                filled = before - int(data[column].isna().sum())
                method = "forward/back fill"
                if filled:
                    _append_log(
                        entries,
                        "Missing values",
                        str(column),
                        "Filled missing date/time values",
                        filled,
                        "Used nearest observed values (forward fill, then back fill).",
                    )
                continue
            valid = series.dropna().sort_values()
            if not valid.empty:
                fill_value = valid.iloc[len(valid) // 2]
                method = "median date"
        elif is_numeric_dtype(series) and not is_bool_dtype(series):
            if config.numeric_missing == "keep":
                continue
            valid = pd.to_numeric(series, errors="coerce").dropna()
            if valid.empty:
                continue
            if config.numeric_missing == "median":
                fill_value, method = valid.median(), "median"
            elif config.numeric_missing == "mean":
                fill_value, method = valid.mean(), "mean"
            elif config.numeric_missing == "zero":
                fill_value, method = 0, "zero"
        else:
            if config.categorical_missing == "keep":
                continue
            if config.categorical_missing == "unknown":
                fill_value, method = "Unknown", "Unknown label"
            else:
                modes = series.mode(dropna=True)
                fill_value = modes.iloc[0] if not modes.empty else "Unknown"
                method = "mode" if not modes.empty else "Unknown label"

        if fill_value is not None:
            if is_bool_dtype(series):
                data[column] = series.fillna(bool(fill_value)).astype("boolean")
            else:
                data[column] = series.fillna(fill_value)
            _append_log(
                entries,
                "Missing values",
                str(column),
                "Filled missing values",
                missing,
                f"Imputation method: {method}.",
            )
    return data


def _handle_outliers(
    data: pd.DataFrame, config: CleaningConfig, entries: list[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, Any]] = []
    for column in data.select_dtypes(include=np.number).columns:
        series = pd.to_numeric(data[column], errors="coerce")
        valid = series.dropna()
        if len(valid) < 5 or valid.nunique() < 5:
            continue
        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr <= 0:
            continue
        lower = float(q1 - config.iqr_multiplier * iqr)
        upper = float(q3 + config.iqr_multiplier * iqr)
        mask = series.lt(lower) | series.gt(upper)
        count = int(mask.sum())
        if not count:
            continue
        treatment = config.outlier_treatment
        summaries.append(
            {
                "column": str(column),
                "outlier_count": count,
                "outlier_pct": round(count / max(len(valid), 1) * 100, 2),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "treatment": treatment,
            }
        )
        if treatment == "cap":
            data[column] = series.clip(lower=lower, upper=upper)
            _append_log(
                entries,
                "Outliers",
                str(column),
                "Capped outlier values",
                count,
                f"Winsorized to IQR bounds [{lower:.4g}, {upper:.4g}].",
            )
        elif treatment == "flag":
            _append_log(
                entries,
                "Outliers",
                str(column),
                "Flagged potential outliers",
                count,
                f"Values outside IQR bounds [{lower:.4g}, {upper:.4g}] were retained.",
            )
    return data, pd.DataFrame(summaries, columns=OUTLIER_COLUMNS)


def clean_dataset(
    source: pd.DataFrame, config: CleaningConfig | None = None
) -> CleaningResult:
    """Run the complete preparation pipeline and return its audit trail."""

    config = config or CleaningConfig()
    if not isinstance(source, pd.DataFrame):
        raise TypeError("source must be a pandas DataFrame")

    data = source.copy(deep=True)
    original_shape = data.shape
    entries: list[dict[str, Any]] = []

    names, name_changes = _clean_column_names(data.columns)
    data.columns = names
    for old, new in name_changes:
        _append_log(
            entries,
            "Structure",
            new,
            "Cleaned column name",
            1,
            f"Renamed '{old}' to '{new}'.",
        )

    data = _standardize_missing(data, config, entries)
    quality_before = calculate_quality_score(data)

    if config.drop_empty_rows:
        empty_rows = int(data.isna().all(axis=1).sum())
        if empty_rows:
            data = data.dropna(how="all")
            _append_log(
                entries,
                "Structure",
                "All columns",
                "Removed fully empty rows",
                empty_rows,
                "Rows with no observed values were removed.",
            )

    if config.drop_empty_columns:
        empty_columns = [str(column) for column in data.columns[data.isna().all()]]
        if empty_columns:
            data = data.drop(columns=empty_columns)
            _append_log(
                entries,
                "Structure",
                ", ".join(empty_columns),
                "Removed fully empty columns",
                len(empty_columns),
                "Columns with no observed values were removed.",
            )

    if config.remove_duplicates:
        duplicates = int(data.duplicated().sum())
        if duplicates:
            data = data.drop_duplicates()
            _append_log(
                entries,
                "Duplicates",
                "All columns",
                "Removed exact duplicate rows",
                duplicates,
                "Only rows matching on every column were removed.",
            )

    if config.infer_types:
        data = _infer_object_types(data, entries)
    data = _fill_missing(data, config, entries)
    data, outlier_summary = _handle_outliers(data, config, entries)
    data = data.reset_index(drop=True)

    quality_after = calculate_quality_score(data)
    log = pd.DataFrame(entries, columns=LOG_COLUMNS)
    return CleaningResult(
        data=data,
        log=log,
        outlier_summary=outlier_summary,
        quality_before=quality_before,
        quality_after=quality_after,
        original_shape=original_shape,
    )

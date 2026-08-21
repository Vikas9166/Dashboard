"""Shared dataclasses used by the analytics engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class CleaningConfig:
    """Configuration for safe and reproducible data preparation."""

    drop_empty_rows: bool = True
    drop_empty_columns: bool = True
    remove_duplicates: bool = True
    trim_text: bool = True
    infer_types: bool = True
    numeric_missing: str = "median"  # median | mean | zero | keep
    categorical_missing: str = "mode"  # mode | unknown | keep
    datetime_missing: str = "forward_fill"  # forward_fill | median | keep
    outlier_treatment: str = "flag"  # flag | cap | keep
    iqr_multiplier: float = 1.5
    missing_tokens: tuple[str, ...] = (
        "",
        "na",
        "n/a",
        "null",
        "none",
        "not available",
    )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CleaningResult:
    """Output of the cleaning pipeline."""

    data: pd.DataFrame
    log: pd.DataFrame
    outlier_summary: pd.DataFrame
    quality_before: dict[str, Any]
    quality_after: dict[str, Any]
    original_shape: tuple[int, int]


@dataclass
class AnalysisResult:
    """Output of deterministic self-analysis."""

    kpis: list[dict[str, Any]] = field(default_factory=list)
    insights: pd.DataFrame = field(default_factory=pd.DataFrame)
    actions: pd.DataFrame = field(default_factory=pd.DataFrame)
    chart_specs: list[dict[str, Any]] = field(default_factory=list)
    roles: dict[str, list[str]] = field(default_factory=dict)
    selected: dict[str, str | None] = field(default_factory=dict)

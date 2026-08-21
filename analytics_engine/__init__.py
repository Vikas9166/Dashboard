"""Core services for the Auto Analytics MVP."""

from .analysis import build_analysis
from .cleaning import clean_dataset
from .custom_analytics import build_custom_kpi, parse_kpi_request
from .ingestion import get_excel_sheet_names, read_tabular
from .models import AnalysisResult, CleaningConfig, CleaningResult
from .profiling import build_profile, calculate_quality_score
from .sql_query import build_sql_schema, execute_readonly_query

__all__ = [
    "AnalysisResult",
    "CleaningConfig",
    "CleaningResult",
    "build_analysis",
    "build_custom_kpi",
    "build_profile",
    "build_sql_schema",
    "calculate_quality_score",
    "clean_dataset",
    "get_excel_sheet_names",
    "execute_readonly_query",
    "parse_kpi_request",
    "read_tabular",
]

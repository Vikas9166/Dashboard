"""Export the prepared dataset and analysis as Excel or HTML."""

from __future__ import annotations

from html import escape
from io import BytesIO
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .models import AnalysisResult, CleaningResult


BRAND_DARK = "17324D"
BRAND_BLUE = "0E7490"
HEADER_FILL = PatternFill("solid", fgColor=BRAND_DARK)
HEADER_FONT = Font(color="FFFFFF", bold=True)


def _quality_frame(cleaning: CleaningResult) -> pd.DataFrame:
    before, after = cleaning.quality_before, cleaning.quality_after
    return pd.DataFrame(
        [
            {"metric": "Quality score", "before": before["score"], "after": after["score"]},
            {"metric": "Grade", "before": before["grade"], "after": after["grade"]},
            {"metric": "Rows", "before": before["rows"], "after": after["rows"]},
            {"metric": "Columns", "before": before["columns"], "after": after["columns"]},
            {"metric": "Missing cells", "before": before["missing_cells"], "after": after["missing_cells"]},
            {"metric": "Missing %", "before": before["missing_pct"], "after": after["missing_pct"]},
            {"metric": "Duplicate rows", "before": before["duplicate_rows"], "after": after["duplicate_rows"]},
            {"metric": "Potential outlier value %", "before": before["outlier_value_pct"], "after": after["outlier_value_pct"]},
        ]
    )


def _kpi_frame(analysis: AnalysisResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "kpi": item.get("label"),
                "display_value": item.get("value"),
                "raw_value": item.get("raw_value"),
                "definition": item.get("help"),
            }
            for item in analysis.kpis
        ]
    )


def _chart_frame(analysis: AnalysisResult) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for spec in analysis.chart_specs:
        records.append(
            {
                "chart_type": spec.get("type"),
                "title": spec.get("title"),
                "x_axis": spec.get("x"),
                "y_axis": spec.get("y"),
                "aggregation": spec.get("aggregation"),
                "reason": spec.get("reason"),
            }
        )
    return pd.DataFrame(records)


def _style_workbook(writer: pd.ExcelWriter) -> None:
    workbook = writer.book
    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for cell in worksheet[1]:
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        worksheet.row_dimensions[1].height = 30
        for column_index, cells in enumerate(worksheet.columns, start=1):
            values = [str(cell.value or "") for cell in list(cells)[:200]]
            width = min(max(max((len(value) for value in values), default=8) + 2, 10), 55)
            worksheet.column_dimensions[get_column_letter(column_index)].width = width
            for cell in list(worksheet.iter_cols(min_col=column_index, max_col=column_index))[0][1:]:
                cell.alignment = Alignment(vertical="top", wrap_text=True)


def create_excel_report(
    cleaning: CleaningResult,
    profile: pd.DataFrame,
    analysis: AnalysisResult,
) -> bytes:
    """Build a multi-sheet management report in memory."""

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        _kpi_frame(analysis).to_excel(writer, sheet_name="KPI Summary", index=False)
        _quality_frame(cleaning).to_excel(writer, sheet_name="Data Quality", index=False)
        analysis.insights.to_excel(writer, sheet_name="Insights", index=False)
        analysis.actions.to_excel(writer, sheet_name="Action Matrix", index=False)
        _chart_frame(analysis).to_excel(writer, sheet_name="Chart Recommendations", index=False)
        profile.to_excel(writer, sheet_name="Data Dictionary", index=False)
        cleaning.log.to_excel(writer, sheet_name="Cleaning Log", index=False)
        cleaning.outlier_summary.to_excel(writer, sheet_name="Outlier Review", index=False)
        cleaning.data.to_excel(writer, sheet_name="Prepared Data", index=False)
        _style_workbook(writer)
    return output.getvalue()


def _table_html(frame: pd.DataFrame, empty_message: str) -> str:
    if frame.empty:
        return f'<p class="muted">{escape(empty_message)}</p>'
    return frame.to_html(index=False, border=0, classes="data-table", escape=True)


def create_html_report(
    source_name: str,
    cleaning: CleaningResult,
    profile: pd.DataFrame,
    analysis: AnalysisResult,
) -> bytes:
    """Build a portable, self-contained management summary."""

    kpi_cards = "".join(
        f"<article class='kpi'><span>{escape(str(item['label']))}</span>"
        f"<strong>{escape(str(item['value']))}</strong>"
        f"<small>{escape(str(item.get('help', '')))}</small></article>"
        for item in analysis.kpis
    )
    selected = analysis.selected
    mapping = pd.DataFrame(
        [
            {"business_role": "Primary metric", "selected_column": selected.get("primary_metric") or "Not detected"},
            {"business_role": "Date", "selected_column": selected.get("date_column") or "Not detected"},
            {"business_role": "Category", "selected_column": selected.get("category_column") or "Not detected"},
        ]
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Auto Analytics Report - {escape(source_name)}</title>
<style>
  :root {{ --ink:#17324d; --accent:#0e7490; --soft:#ecfeff; --line:#dbe4ea; --muted:#526575; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:14px/1.5 Inter,Segoe UI,Arial,sans-serif; color:#18232d; background:#f5f8fa; }}
  main {{ max-width:1200px; margin:0 auto; padding:32px 24px 64px; }}
  header {{ background:linear-gradient(135deg,var(--ink),#22577a); color:white; padding:28px; border-radius:16px; }}
  h1 {{ margin:0 0 4px; font-size:30px; }} h2 {{ color:var(--ink); margin:36px 0 12px; }}
  .subtitle,.muted {{ color:var(--muted); }} header .subtitle {{ color:#d7eff5; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-top:18px; }}
  .kpi {{ background:white; border:1px solid var(--line); border-radius:12px; padding:16px; display:flex; flex-direction:column; gap:4px; }}
  .kpi span {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .kpi strong {{ color:var(--ink); font-size:24px; }} .kpi small {{ color:var(--muted); }}
  .panel {{ background:white; border:1px solid var(--line); border-radius:12px; padding:18px; overflow:auto; }}
  .data-table {{ border-collapse:collapse; width:100%; font-size:13px; }}
  .data-table th {{ background:var(--ink); color:white; text-align:left; padding:10px; position:sticky; top:0; }}
  .data-table td {{ border-bottom:1px solid var(--line); padding:10px; vertical-align:top; }}
  .data-table tr:nth-child(even) {{ background:#f8fbfc; }}
  footer {{ margin-top:36px; color:var(--muted); font-size:12px; }}
</style>
</head>
<body><main>
<header><h1>Auto Analytics Management Report</h1><p class="subtitle">Source: {escape(source_name)} · Explainable automated analysis</p></header>
<section class="grid">{kpi_cards}</section>
<h2>Business field mapping</h2><div class="panel">{_table_html(mapping, 'No field mapping available.')}</div>
<h2>Data quality</h2><div class="panel">{_table_html(_quality_frame(cleaning), 'No quality metrics available.')}</div>
<h2>Executive insights</h2><div class="panel">{_table_html(analysis.insights, 'No insights were generated.')}</div>
<h2>Solution and action matrix</h2><div class="panel">{_table_html(analysis.actions, 'No actions were generated.')}</div>
<h2>Recommended dashboard charts</h2><div class="panel">{_table_html(_chart_frame(analysis), 'No charts were recommended.')}</div>
<h2>Data dictionary</h2><div class="panel">{_table_html(profile, 'No profile is available.')}</div>
<h2>Cleaning audit trail</h2><div class="panel">{_table_html(cleaning.log, 'No transformations were required.')}</div>
<footer>Generated by Auto Analytics MVP. Automated findings should be validated by the relevant process owner before business action.</footer>
</main></body></html>"""
    return document.encode("utf-8")

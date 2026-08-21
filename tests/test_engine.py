from __future__ import annotations

import unittest
from io import BytesIO

import pandas as pd

from analytics_engine.analysis import build_analysis
from analytics_engine.cleaning import clean_dataset
from analytics_engine.custom_analytics import build_custom_kpi, parse_kpi_request
from analytics_engine.ingestion import read_tabular
from analytics_engine.models import CleaningConfig
from analytics_engine.profiling import build_profile
from analytics_engine.reporting import create_excel_report, create_html_report
from analytics_engine.sql_query import build_sql_schema, execute_readonly_query


class AnalyticsEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = pd.DataFrame(
            {
                " Order Date ": [
                    "2026-01-01",
                    "2026-02-01",
                    "2026-03-01",
                    "2026-04-01",
                    "2026-05-01",
                    "2026-06-01",
                    "2026-07-01",
                    "2026-07-01",
                ],
                "Region": [" North ", "North", "South", "South", "West", "West", None, None],
                "Amount": ["1,000", "1,200", "1,400", "1,600", "1,800", "2,000", "50,000", "50,000"],
                "Quantity": [10, 11, 12, None, 14, 15, 16, 16],
            }
        )

    def test_cleaning_is_audited_and_improves_quality(self) -> None:
        result = clean_dataset(self.raw, CleaningConfig(outlier_treatment="flag"))
        self.assertEqual(result.data.columns[0], "Order Date")
        self.assertEqual(len(result.data), 7)
        self.assertEqual(int(result.data.isna().sum().sum()), 0)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result.data["Order Date"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(result.data["Amount"]))
        self.assertGreaterEqual(result.quality_after["score"], result.quality_before["score"])
        self.assertIn("Removed exact duplicate rows", set(result.log["action"]))
        self.assertFalse(result.outlier_summary.empty)

    def test_analysis_generates_kpis_charts_and_actions(self) -> None:
        result = clean_dataset(self.raw)
        profile = build_profile(result.data)
        analysis = build_analysis(
            result,
            profile,
            primary_metric="Amount",
            date_column="Order Date",
            category_column="Region",
        )
        self.assertEqual(analysis.selected["primary_metric"], "Amount")
        self.assertTrue(any(item["label"] == "Total Amount" for item in analysis.kpis))
        self.assertTrue(any(spec["type"] == "line" for spec in analysis.chart_specs))
        self.assertFalse(analysis.insights.empty)
        self.assertFalse(analysis.actions.empty)

    def test_exports_are_portable(self) -> None:
        result = clean_dataset(self.raw)
        profile = build_profile(result.data)
        analysis = build_analysis(result, profile, primary_metric="Amount")
        excel = create_excel_report(result, profile, analysis)
        html = create_html_report("unit-test.csv", result, profile, analysis)
        self.assertTrue(excel.startswith(b"PK"))
        self.assertIn(b"Auto Analytics Management Report", html)
        workbook = pd.ExcelFile(BytesIO(excel))
        self.assertIn("Action Matrix", workbook.sheet_names)
        self.assertIn("Prepared Data", workbook.sheet_names)

    def test_csv_ingestion(self) -> None:
        content = b"date,amount\n2026-01-01,10\n2026-01-02,20\n"
        frame = read_tabular("example.csv", content)
        self.assertEqual(frame.shape, (2, 2))
        with self.assertRaises(ValueError):
            read_tabular("example.json", content)

    def test_custom_request_detects_dpd_and_amount(self) -> None:
        mapping = parse_kpi_request(
            "DPD wise Amount",
            columns=["Invoice", "DPD", "Customer", "Amount"],
            numeric_columns=["DPD", "Amount"],
        )
        self.assertEqual(mapping["group_column"], "DPD")
        self.assertEqual(mapping["value_column"], "Amount")

    def test_custom_kpi_groups_and_sums_values(self) -> None:
        frame = pd.DataFrame(
            {
                "DPD": [0, 0, 15, 15, 30],
                "Amount": [100, 200, 50, 75, 25],
            }
        )
        grouped, summary = build_custom_kpi(frame, "DPD", "Amount", "Sum")
        values = dict(zip(grouped["DPD"], grouped["KPI Value"]))
        self.assertEqual(values[0], 300)
        self.assertEqual(values[15], 125)
        self.assertEqual(summary["overall_value"], 450)
        self.assertEqual(summary["top_group"], "0")

    def test_sql_query_creates_grouped_result_table(self) -> None:
        frame = pd.DataFrame(
            {
                "DPD": [0, 0, 30, 30, 60],
                "Invoice Amount": [100, 200, 50, 75, 25],
            }
        )
        result = execute_readonly_query(
            frame,
            '''
            SELECT "DPD", SUM("Invoice Amount") AS "Total Amount"
            FROM uploaded_data
            GROUP BY "DPD"
            ORDER BY "DPD"
            ''',
        )
        self.assertEqual(result.data["Total Amount"].tolist(), [300, 125, 25])
        self.assertFalse(result.truncated)
        schema = build_sql_schema(frame)
        invoice_row = schema.loc[schema["column"].eq("Invoice Amount")].iloc[0]
        self.assertEqual(invoice_row["sql_reference"], '"Invoice Amount"')

    def test_sql_query_is_read_only(self) -> None:
        frame = pd.DataFrame({"Amount": [10, 20]})
        with self.assertRaisesRegex(ValueError, "Only read-only"):
            execute_readonly_query(frame, "DELETE FROM uploaded_data")
        with self.assertRaisesRegex(ValueError, "one SQL statement"):
            execute_readonly_query(
                frame,
                "SELECT * FROM uploaded_data; DROP TABLE uploaded_data",
            )

    def test_sql_query_enforces_result_limit(self) -> None:
        frame = pd.DataFrame({"Amount": range(20)})
        result = execute_readonly_query(
            frame,
            "SELECT * FROM uploaded_data ORDER BY Amount",
            row_limit=5,
        )
        self.assertEqual(len(result.data), 5)
        self.assertTrue(result.truncated)


if __name__ == "__main__":
    unittest.main()

"""Streamlit entry point for the Auto Analytics workspace."""

from __future__ import annotations

from html import escape
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics_engine.cleaning import clean_dataset
from analytics_engine.custom_analytics import build_custom_kpi, parse_kpi_request
from analytics_engine.ingestion import get_excel_sheet_names, read_tabular
from analytics_engine.models import CleaningConfig
from analytics_engine.sql_query import TABLE_NAME, build_sql_schema, execute_readonly_query


APP_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = APP_DIR / "sample_data" / "sales_sample.csv"
DPD_SAMPLE_PATH = APP_DIR / "sample_data" / "dpd_amount_sample.csv"
CHART_TYPES = ["Bar chart", "Line chart", "Pie chart", "Area chart", "Scatter chart"]
AGGREGATIONS = ["Sum", "Average", "Count", "Median", "Minimum", "Maximum"]

st.set_page_config(
    page_title="Auto Analytics Workspace",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --brand:#17324d; --accent:#0e7490; --line:#dbe4ea; }
        .block-container { padding-top:1.4rem; padding-bottom:3rem; max-width:1500px; }
        [data-testid="stSidebar"] { background:#f7fafc; border-right:1px solid var(--line); }
        .hero { background:linear-gradient(135deg,#17324d,#22577a); color:white;
                padding:1.35rem 1.5rem; border-radius:16px; margin-bottom:1rem; }
        .hero h1 { margin:0; font-size:2rem; }
        .hero p { margin:.35rem 0 0; color:#d8eef4; }
        .process { display:grid; grid-template-columns:repeat(4,minmax(120px,1fr));
                   gap:.6rem; margin:1rem 0; }
        .process div { background:white; border:1px solid var(--line); border-radius:10px;
                       padding:.8rem; }
        .process b { color:var(--accent); display:block; margin-bottom:.2rem; }
        div[data-testid="stMetric"] { background:white; border:1px solid var(--line);
                                      border-radius:12px; padding:12px; }
        div[data-testid="stVerticalBlockBorderWrapper"] { background:white; }
        @media (max-width:900px) { .process { grid-template-columns:1fr 1fr; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_data(file_name: str, content: bytes, sheet: str | int = 0) -> pd.DataFrame:
    return read_tabular(file_name, content, sheet_name=sheet)


def _dataset_identifier(content: bytes, sheet: str | int) -> str:
    digest = hashlib.sha256()
    digest.update(content)
    digest.update(str(sheet).encode("utf-8"))
    return digest.hexdigest()[:20]


def _format_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    number = float(value)
    if abs(number) >= 1_000_000_000:
        return f"{number / 1_000_000_000:.2f}B"
    if abs(number) >= 1_000_000:
        return f"{number / 1_000_000:.2f}M"
    if abs(number) >= 1_000:
        return f"{number / 1_000:.2f}K"
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.2f}"


def _build_custom_figure(
    source: pd.DataFrame,
    grouped: pd.DataFrame,
    summary: dict[str, Any],
    chart_type: str,
    title: str,
) -> go.Figure:
    group_column = str(summary["group_column"])
    value_label = str(summary["value_column"])
    aggregation = str(summary["aggregation"])
    frame = grouped.copy()

    original_group = source[group_column]
    if pd.api.types.is_datetime64_any_dtype(original_group):
        frame["_sort"] = pd.to_datetime(frame[group_column], errors="coerce")
        frame = frame.sort_values("_sort")
    elif pd.api.types.is_numeric_dtype(original_group):
        frame["_sort"] = pd.to_numeric(frame[group_column], errors="coerce")
        frame = frame.sort_values("_sort")
    else:
        frame = frame.sort_values("KPI Value", ascending=False)

    if chart_type == "Pie chart":
        if (pd.to_numeric(frame["KPI Value"], errors="coerce") < 0).any():
            raise ValueError(
                "Pie charts cannot represent negative KPI values. Select Bar or Line chart."
            )
        ranked = frame.sort_values("KPI Value", ascending=False)
        if len(ranked) > 15:
            top = ranked.head(15).copy()
            other_value = float(
                pd.to_numeric(ranked.iloc[15:]["KPI Value"], errors="coerce").sum()
            )
            other = pd.DataFrame(
                [{group_column: "Other", "Display Group": "Other", "KPI Value": other_value}]
            )
            ranked = pd.concat([top, other], ignore_index=True)
        figure = px.pie(
            ranked,
            names="Display Group",
            values="KPI Value",
            title=title,
            hole=0.35,
        )
    else:
        if not (
            pd.api.types.is_numeric_dtype(original_group)
            or pd.api.types.is_datetime64_any_dtype(original_group)
        ):
            frame = frame.head(30)
        else:
            frame = frame.head(100)

        if chart_type == "Bar chart":
            figure = px.bar(
                frame,
                x="Display Group",
                y="KPI Value",
                title=title,
                text_auto=".3s",
            )
        elif chart_type == "Line chart":
            figure = px.line(
                frame,
                x="Display Group",
                y="KPI Value",
                title=title,
                markers=True,
            )
        elif chart_type == "Area chart":
            figure = px.area(
                frame,
                x="Display Group",
                y="KPI Value",
                title=title,
                markers=True,
            )
        elif chart_type == "Scatter chart":
            figure = px.scatter(
                frame,
                x="Display Group",
                y="KPI Value",
                title=title,
            )
            figure.update_traces(marker={"size": 11, "opacity": 0.75})
        else:
            raise ValueError(f"Unsupported chart type: {chart_type}")

    figure.update_layout(
        template="plotly_white",
        title_font_color="#17324d",
        xaxis_title=group_column,
        yaxis_title=f"{aggregation} of {value_label}",
        margin=dict(l=25, r=20, t=65, b=25),
        height=475,
        colorway=["#0e7490", "#38bdf8", "#f59e0b", "#8b5cf6", "#10b981"],
    )
    return figure


def _widget_identifier(configuration: dict[str, Any]) -> str:
    identity_fields = {
        key: configuration.get(key)
        for key in [
            "dataset_id",
            "title",
            "group_column",
            "value_column",
            "aggregation",
            "chart_type",
        ]
    }
    content = json.dumps(identity_fields, sort_keys=True).encode("utf-8")
    return hashlib.sha1(content).hexdigest()[:16]


def _save_dashboard_widget(configuration: dict[str, Any]) -> bool:
    widgets = list(st.session_state.get("dashboard_widgets", []))
    widget_id = _widget_identifier(configuration)
    configuration = {**configuration, "widget_id": widget_id}
    for index, existing in enumerate(widgets):
        if existing.get("widget_id") == widget_id:
            widgets[index] = configuration
            st.session_state["dashboard_widgets"] = widgets
            return False
    widgets.append(configuration)
    st.session_state["dashboard_widgets"] = widgets
    return True


def _current_widgets(dataset_id: str) -> list[dict[str, Any]]:
    return [
        widget
        for widget in st.session_state.get("dashboard_widgets", [])
        if widget.get("dataset_id") == dataset_id
    ]


def _remove_widget(widget_id: str) -> None:
    st.session_state["dashboard_widgets"] = [
        widget
        for widget in st.session_state.get("dashboard_widgets", [])
        if widget.get("widget_id") != widget_id
    ]


def _default_sql_query(data: pd.DataFrame) -> str:
    if "DPD" in data.columns and "Amount" in data.columns:
        return (
            'SELECT "DPD", SUM("Amount") AS "Total Amount"\n'
            f"FROM {TABLE_NAME}\n"
            'GROUP BY "DPD"\n'
            'ORDER BY "DPD"'
        )
    return f"SELECT *\nFROM {TABLE_NAME}\nLIMIT 100"


def _landing() -> None:
    st.markdown(
        """<div class="hero"><h1>Auto Analytics Workspace</h1>
        <p>Prepare uploaded data, build custom KPIs, save dashboard views, and query the data with SQL.</p></div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """<div class="process">
        <div><b>1 · Upload</b>CSV or Excel business data</div>
        <div><b>2 · Prepare</b>Treat blanks, duplicates, types, and outliers</div>
        <div><b>3 · Build</b>Create KPIs and select chart types</div>
        <div><b>4 · Assemble</b>Save charts to a dashboard or query with SQL</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.info("Upload a file in the sidebar or enable a sample dataset.")
    download_columns = st.columns(2)
    if SAMPLE_PATH.exists():
        download_columns[0].download_button(
            "Download sales sample",
            SAMPLE_PATH.read_bytes(),
            file_name=SAMPLE_PATH.name,
            mime="text/csv",
            use_container_width=True,
        )
    if DPD_SAMPLE_PATH.exists():
        download_columns[1].download_button(
            "Download DPD/Amount sample",
            DPD_SAMPLE_PATH.read_bytes(),
            file_name=DPD_SAMPLE_PATH.name,
            mime="text/csv",
            use_container_width=True,
        )


_inject_styles()

with st.sidebar:
    st.header("Data source")
    uploaded = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "txt", "xlsx", "xls"],
    )
    use_sample = st.checkbox(
        "Use a sample dataset",
        value=False,
        disabled=uploaded is not None,
    )
    sample_choice = "Sales sample"
    if use_sample:
        sample_choice = st.selectbox(
            "Sample dataset",
            ["Sales sample", "DPD/Amount sample"],
        )

if uploaded is None and not use_sample:
    _landing()
    st.stop()

try:
    if uploaded is not None:
        source_name = uploaded.name
        payload = uploaded.getvalue()
    elif sample_choice == "DPD/Amount sample":
        source_name = DPD_SAMPLE_PATH.name
        payload = DPD_SAMPLE_PATH.read_bytes()
    else:
        source_name = SAMPLE_PATH.name
        payload = SAMPLE_PATH.read_bytes()

    selected_sheet: str | int = 0
    if Path(source_name).suffix.lower() in {".xlsx", ".xls"}:
        sheet_names = get_excel_sheet_names(source_name, payload)
        with st.sidebar:
            selected_sheet = st.selectbox("Excel sheet", sheet_names)
    raw_data = _load_data(source_name, payload, selected_sheet)
    dataset_id = _dataset_identifier(payload, selected_sheet)
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

with st.sidebar:
    st.divider()
    st.header("Preparation rules")
    remove_duplicates = st.checkbox("Remove exact duplicates", value=True)
    infer_types = st.checkbox("Detect numbers and dates", value=True)
    numeric_label = st.selectbox(
        "Blank numeric values",
        ["Median", "Mean", "Zero", "Keep blank"],
    )
    category_label = st.selectbox(
        "Blank category/text values",
        ["Most common", "Unknown label", "Keep blank"],
    )
    date_label = st.selectbox(
        "Blank date values",
        ["Nearest observed date", "Median date", "Keep blank"],
    )
    outlier_label = st.selectbox(
        "Potential outliers",
        ["Flag only (recommended)", "Cap at IQR limits", "Keep without flagging"],
        help="Flagging preserves source values. Capping changes extreme numeric values.",
    )

numeric_map = {"Median": "median", "Mean": "mean", "Zero": "zero", "Keep blank": "keep"}
category_map = {
    "Most common": "mode",
    "Unknown label": "unknown",
    "Keep blank": "keep",
}
date_map = {
    "Nearest observed date": "forward_fill",
    "Median date": "median",
    "Keep blank": "keep",
}
outlier_map = {
    "Flag only (recommended)": "flag",
    "Cap at IQR limits": "cap",
    "Keep without flagging": "keep",
}
config = CleaningConfig(
    remove_duplicates=remove_duplicates,
    infer_types=infer_types,
    numeric_missing=numeric_map[numeric_label],
    categorical_missing=category_map[category_label],
    datetime_missing=date_map[date_label],
    outlier_treatment=outlier_map[outlier_label],
)
preparation_id = hashlib.sha1(
    (dataset_id + json.dumps(config.as_dict(), sort_keys=True)).encode("utf-8")
).hexdigest()[:20]

with st.spinner("Preparing the dataset..."):
    cleaning = clean_dataset(raw_data, config)
    prepared = cleaning.data
    if prepared.shape[0] == 0 or prepared.shape[1] == 0:
        st.error("No usable records remain after applying the preparation rules.")
        st.stop()

numeric_columns = [str(column) for column in prepared.select_dtypes(include="number").columns]

st.markdown(
    f"""<div class="hero"><h1>Auto Analytics Workspace</h1>
    <p>{escape(source_name)} · {len(raw_data):,} source rows → {len(prepared):,} prepared rows · Data quality {cleaning.quality_after['score']:.1f}/100</p></div>""",
    unsafe_allow_html=True,
)

preparation_tab, custom_tab, template_tab, query_tab = st.tabs(
    ["Data Preparation", "Custom KPI Builder", "Dashboard Template", "SQL Query"]
)

with preparation_tab:
    st.subheader("Data preparation result")
    before_col, after_col, change_col, records_col = st.columns(4)
    before_col.metric(
        "Quality before",
        f"{cleaning.quality_before['score']:.1f}/100",
        cleaning.quality_before["grade"],
    )
    after_col.metric(
        "Quality after",
        f"{cleaning.quality_after['score']:.1f}/100",
        cleaning.quality_after["grade"],
    )
    change_col.metric(
        "Quality change",
        f"{cleaning.quality_after['score'] - cleaning.quality_before['score']:+.1f}",
    )
    records_col.metric("Prepared records", f"{len(prepared):,}")

    component_columns = st.columns(4)
    for container, (name, value) in zip(
        component_columns,
        cleaning.quality_after["components"].items(),
    ):
        container.metric(name.replace("_", " ").title(), f"{value:.1f}%")
        container.progress(int(max(0, min(100, value))))

    st.subheader("Cleaning audit trail")
    if cleaning.log.empty:
        st.success("No cleaning changes were required under the selected rules.")
    else:
        st.dataframe(cleaning.log, use_container_width=True, hide_index=True)
    if not cleaning.outlier_summary.empty:
        with st.expander("Potential outliers for review"):
            st.dataframe(
                cleaning.outlier_summary,
                use_container_width=True,
                hide_index=True,
            )
    with st.expander("Preview prepared data"):
        st.dataframe(prepared.head(200), use_container_width=True, hide_index=True)

with custom_tab:
    st.subheader("Custom KPI and chart generator")
    st.caption(
        "Enter a request such as **DPD wise Amount**. The generated KPI and chart "
        "will be saved automatically in Dashboard Template."
    )
    with st.form(f"custom_kpi_form_{dataset_id}"):
        request_text = st.text_input(
            "KPI / chart request",
            placeholder="Example: DPD wise Amount",
            help="Use 'Group wise Value' or 'Value by Group' with actual column names.",
            max_chars=120,
        )
        field_col, value_col = st.columns(2)
        with field_col:
            group_override = st.selectbox(
                "Group By field",
                ["Auto from request"] + [str(column) for column in prepared.columns],
            )
        with value_col:
            value_override = st.selectbox(
                "KPI Value field",
                ["Auto from request", "Record count"] + numeric_columns,
            )
        calculation_col, chart_col = st.columns(2)
        with calculation_col:
            selected_aggregation = st.selectbox("Calculation", AGGREGATIONS)
        with chart_col:
            selected_chart_type = st.selectbox("Chart type", CHART_TYPES)
        submitted = st.form_submit_button(
            "Generate and save to Dashboard",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        st.session_state.pop("custom_kpi_configuration", None)
        detected = parse_kpi_request(request_text, prepared.columns, numeric_columns)
        resolved_group = (
            detected["group_column"]
            if group_override == "Auto from request"
            else group_override
        )
        if value_override == "Record count":
            resolved_value = None
        elif value_override == "Auto from request":
            resolved_value = detected["value_column"]
        else:
            resolved_value = value_override

        errors: list[str] = []
        if not resolved_group:
            errors.append("Group By field was not detected. Select it manually.")
        if value_override == "Auto from request" and not resolved_value:
            errors.append("KPI Value field was not detected. Select it manually.")

        if errors:
            for message in errors:
                st.error(message)
        else:
            title = request_text.strip() or (
                f"{resolved_group} wise {resolved_value or 'Record Count'}"
            )
            configuration = {
                "dataset_id": dataset_id,
                "source_name": source_name,
                "title": title,
                "request": request_text.strip(),
                "group_column": resolved_group,
                "value_column": resolved_value,
                "aggregation": selected_aggregation,
                "chart_type": selected_chart_type,
            }
            added = _save_dashboard_widget(configuration)
            configuration["widget_id"] = _widget_identifier(configuration)
            st.session_state["custom_kpi_configuration"] = configuration
            if added:
                st.success("KPI and chart generated and saved to Dashboard Template.")
            else:
                st.info("The existing matching dashboard widget was updated.")

    custom_configuration = st.session_state.get("custom_kpi_configuration")
    if custom_configuration and custom_configuration.get("dataset_id") == dataset_id:
        try:
            grouped_kpi, summary = build_custom_kpi(
                prepared,
                group_column=custom_configuration["group_column"],
                value_column=custom_configuration["value_column"],
                aggregation=custom_configuration["aggregation"],
            )
            metric_columns = st.columns(4)
            metric_columns[0].metric(
                f"Overall {summary['aggregation']}",
                _format_value(summary["overall_value"]),
            )
            metric_columns[1].metric("Groups", f"{summary['group_count']:,}")
            metric_columns[2].metric("Top group", summary["top_group"] or "N/A")
            metric_columns[3].metric(
                "Top group value",
                _format_value(summary["top_value"]),
            )
            preview_figure = _build_custom_figure(
                prepared,
                grouped_kpi,
                summary,
                custom_configuration["chart_type"],
                custom_configuration["title"],
            )
            st.plotly_chart(
                preview_figure,
                use_container_width=True,
                config={"displaylogo": False},
                key=f"custom_preview_{custom_configuration['widget_id']}",
            )
            with st.expander("View grouped KPI data"):
                visible_data = grouped_kpi[[summary["group_column"], "KPI Value"]]
                st.dataframe(visible_data, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download KPI data",
                    visible_data.to_csv(index=False).encode("utf-8-sig"),
                    file_name="custom_kpi_data.csv",
                    mime="text/csv",
                    key=f"download_custom_{custom_configuration['widget_id']}",
                )
        except Exception as exc:
            st.error(f"Could not generate the custom KPI: {exc}")

with template_tab:
    st.subheader("Dashboard Template")
    import_message_key = f"template_import_message_{dataset_id}"
    if st.session_state.get(import_message_key):
        st.success(st.session_state.pop(import_message_key))
    st.caption(
        "Every KPI generated in Custom KPI Builder is added here. The layout is rebuilt "
        "from the current prepared dataset whenever settings change."
    )
    dashboard_name = st.text_input(
        "Dashboard name",
        value="Management Dashboard",
        key=f"dashboard_name_{dataset_id}",
        max_chars=80,
    )
    widgets = _current_widgets(dataset_id)

    if not widgets:
        st.info("No widgets saved yet. Generate a KPI in Custom KPI Builder first.")
    else:
        top_columns = st.columns(3)
        top_columns[0].metric("Saved widgets", len(widgets))
        top_columns[1].metric("Dashboard records", f"{len(prepared):,}")
        top_columns[2].metric(
            "Data quality",
            f"{cleaning.quality_after['score']:.1f}/100",
        )

        for start in range(0, len(widgets), 2):
            dashboard_columns = st.columns(2)
            for container, widget in zip(dashboard_columns, widgets[start : start + 2]):
                with container:
                    with st.container(border=True):
                        header_col, remove_col = st.columns([5, 1])
                        header_col.markdown(f"### {widget['title']}")
                        if remove_col.button(
                            "Remove",
                            key=f"remove_{widget['widget_id']}",
                            help="Remove this widget from the dashboard template.",
                        ):
                            _remove_widget(widget["widget_id"])
                            st.rerun()
                        try:
                            grouped_widget, widget_summary = build_custom_kpi(
                                prepared,
                                group_column=widget["group_column"],
                                value_column=widget["value_column"],
                                aggregation=widget["aggregation"],
                            )
                            card_metrics = st.columns(3)
                            card_metrics[0].metric(
                                f"Overall {widget_summary['aggregation']}",
                                _format_value(widget_summary["overall_value"]),
                            )
                            card_metrics[1].metric(
                                "Groups",
                                f"{widget_summary['group_count']:,}",
                            )
                            card_metrics[2].metric(
                                "Top value",
                                _format_value(widget_summary["top_value"]),
                            )
                            dashboard_figure = _build_custom_figure(
                                prepared,
                                grouped_widget,
                                widget_summary,
                                widget["chart_type"],
                                widget["title"],
                            )
                            st.plotly_chart(
                                dashboard_figure,
                                use_container_width=True,
                                config={"displaylogo": False},
                                key=f"dashboard_chart_{widget['widget_id']}",
                            )
                        except Exception as exc:
                            st.error(f"Widget could not be rendered: {exc}")

        template_document = {
            "version": 1,
            "dashboard_name": dashboard_name,
            "source_name": source_name,
            "widgets": widgets,
        }
        st.download_button(
            "Download dashboard template",
            json.dumps(template_document, indent=2).encode("utf-8"),
            file_name="dashboard_template.json",
            mime="application/json",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Import a dashboard template")
    imported_template = st.file_uploader(
        "Upload dashboard template JSON",
        type=["json"],
        key=f"template_upload_{dataset_id}",
    )
    if st.button(
        "Import template widgets",
        disabled=imported_template is None,
        key=f"import_template_{dataset_id}",
    ):
        try:
            template_bytes = imported_template.getvalue()
            if len(template_bytes) > 1_000_000:
                raise ValueError("Dashboard template must be smaller than 1 MB.")
            template_data = json.loads(template_bytes.decode("utf-8"))
            imported_widgets = template_data.get("widgets", [])
            if not isinstance(imported_widgets, list):
                raise ValueError("Template widgets must be a list.")
            if len(imported_widgets) > 100:
                raise ValueError("A template can contain at most 100 widgets.")
            imported_count = 0
            for imported in imported_widgets:
                group_column = imported.get("group_column")
                value_column = imported.get("value_column")
                if group_column not in prepared.columns:
                    continue
                if value_column is not None and value_column not in prepared.columns:
                    continue
                if imported.get("aggregation") not in AGGREGATIONS:
                    continue
                if imported.get("chart_type") not in CHART_TYPES:
                    continue
                clean_widget = {
                    "dataset_id": dataset_id,
                    "source_name": source_name,
                    "title": str(imported.get("title") or "Imported KPI"),
                    "request": str(imported.get("request") or ""),
                    "group_column": group_column,
                    "value_column": value_column,
                    "aggregation": imported["aggregation"],
                    "chart_type": imported["chart_type"],
                }
                if _save_dashboard_widget(clean_widget):
                    imported_count += 1
            st.session_state[import_message_key] = (
                f"Imported {imported_count} new dashboard widget(s)."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Could not import template: {exc}")

with query_tab:
    st.subheader("SQL Query")
    st.caption(
        f"The prepared upload is available as **{TABLE_NAME}**. Only read-only "
        "SELECT and WITH queries are allowed. Each result can be saved as a named table."
    )
    with st.expander("View SQL column schema", expanded=True):
        st.dataframe(
            build_sql_schema(prepared),
            use_container_width=True,
            hide_index=True,
        )

    with st.form(f"sql_query_form_{preparation_id}"):
        sql_text = st.text_area(
            "SQL query",
            value=_default_sql_query(prepared),
            height=180,
            key=f"sql_text_{preparation_id}",
            max_chars=20_000,
        )
        query_name_col, limit_col = st.columns(2)
        with query_name_col:
            result_table_name = st.text_input(
                "Result table name",
                value="query_result",
                key=f"query_name_{preparation_id}",
                max_chars=60,
            )
        with limit_col:
            row_limit = st.selectbox(
                "Maximum result rows",
                [100, 500, 1_000, 5_000, 10_000],
                index=2,
                key=f"query_limit_{preparation_id}",
            )
        run_query = st.form_submit_button(
            "Run query and save result table",
            type="primary",
            use_container_width=True,
        )

    if run_query:
        clean_table_name = result_table_name.strip()[:60]
        if not clean_table_name:
            st.error("Enter a result table name.")
        else:
            try:
                query_result = execute_readonly_query(
                    prepared,
                    sql_text,
                    row_limit=int(row_limit),
                )
                all_query_tables = dict(st.session_state.get("query_result_tables", {}))
                dataset_tables = dict(all_query_tables.get(preparation_id, {}))
                if (
                    clean_table_name not in dataset_tables
                    and len(dataset_tables) >= 10
                ):
                    dataset_tables.pop(next(iter(dataset_tables)))
                dataset_tables[clean_table_name] = {
                    "data": query_result.data,
                    "query": query_result.query,
                    "truncated": query_result.truncated,
                    "row_limit": query_result.row_limit,
                }
                all_query_tables[preparation_id] = dataset_tables
                st.session_state["query_result_tables"] = all_query_tables
                st.success(f"Result saved as table '{clean_table_name}'.")
            except Exception as exc:
                st.error(str(exc))

    saved_tables = st.session_state.get("query_result_tables", {}).get(
        preparation_id,
        {},
    )
    if saved_tables:
        st.subheader("Saved query result tables")
        selected_result_name = st.selectbox(
            "Result table",
            list(saved_tables.keys()),
            key=f"query_table_selector_{preparation_id}",
        )
        selected_result = saved_tables[selected_result_name]
        result_data = selected_result["data"]
        result_metrics = st.columns(3)
        result_metrics[0].metric("Rows", f"{len(result_data):,}")
        result_metrics[1].metric("Columns", f"{len(result_data.columns):,}")
        result_metrics[2].metric(
            "Limited",
            "Yes" if selected_result["truncated"] else "No",
        )
        if selected_result["truncated"]:
            st.warning(
                f"The result exceeded {selected_result['row_limit']:,} rows and was limited."
            )
        st.dataframe(result_data, use_container_width=True, hide_index=True)
        download_col, delete_col = st.columns([3, 1])
        download_col.download_button(
            "Download result CSV",
            result_data.to_csv(index=False).encode("utf-8-sig"),
            file_name=(
                re.sub(r"[^A-Za-z0-9_.-]+", "_", selected_result_name).strip("._")
                or "query_result"
            )
            + ".csv",
            mime="text/csv",
            use_container_width=True,
            key=f"download_query_{preparation_id}_{selected_result_name}",
        )
        if delete_col.button(
            "Delete result table",
            key=f"delete_query_{preparation_id}_{selected_result_name}",
            use_container_width=True,
        ):
            all_query_tables = dict(st.session_state.get("query_result_tables", {}))
            dataset_tables = dict(all_query_tables.get(preparation_id, {}))
            dataset_tables.pop(selected_result_name, None)
            all_query_tables[preparation_id] = dataset_tables
            st.session_state["query_result_tables"] = all_query_tables
            st.rerun()
    else:
        st.info("Run a SQL query to create the first result table.")

# Auto Analytics Workspace — Python MVP link to open this app click or copy paste in browser--> https://business-analytics-tool.streamlit.app/

Auto Analytics is a local-first Streamlit application for uploaded CSV and Excel data. The interface now focuses on four practical areas:

1. **Data Preparation** — blank treatment, duplicate removal, type detection, outlier review, quality score, and cleaning audit.
2. **Custom KPI Builder** — user-directed KPI calculations and chart selection.
3. **Dashboard Template** — saved KPI cards and charts in a two-column dashboard view.
4. **SQL Query** — safe, read-only SQLite queries over the prepared upload, with named result tables.

No external AI API or database server is required.

## Quick start on Windows PowerShell

Open PowerShell inside the extracted `auto_analytics` folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

This method does not require virtual-environment activation and avoids PowerShell execution-policy errors.

Alternatively, double-click `run_app.bat`. The application normally opens at `http://localhost:8501`.

## Quick start on Linux, macOS, or WSL

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Or run `./run_app.sh`.

## Workflow

```mermaid
flowchart LR
    A[CSV or Excel] --> B[Data preparation]
    B --> C[Custom KPI builder]
    C --> D[Dashboard template]
    B --> E[SQL query result tables]
```

## Data Preparation

The sidebar controls the preparation rules:

- remove exact duplicate records;
- infer numeric, date, and boolean data types;
- treat numeric blanks with median, mean, zero, or keep blank;
- treat text/category blanks with the mode, `Unknown`, or keep blank;
- fill missing dates or keep them blank; and
- flag, cap, or retain potential IQR outliers.

The Data Preparation tab displays before/after quality scores, quality components, the cleaning audit trail, outlier details, and a prepared-data preview.

## Custom KPI Builder

Enter a request using actual column names, for example:

```text
DPD wise Amount
```

Then select:

- Group By field: `Auto from request`
- KPI Value field: `Auto from request`
- Calculation: `Sum`
- Chart type: `Bar chart`

Click **Generate and save to Dashboard**. The tool detects `DPD` and `Amount`, calculates the KPI, generates the chart, and saves the configuration into Dashboard Template.

Supported calculations: Sum, Average, Count, Median, Minimum, and Maximum.

Supported chart types: Bar, Line, Pie, Area, and Scatter.

The included `sample_data/dpd_amount_sample.csv` file tests this exact example.

## Dashboard Template

Each generated KPI/chart becomes a dashboard widget. The Dashboard Template tab provides:

- a customizable dashboard name;
- overall KPI, group count, and top-value cards;
- a responsive two-column chart layout;
- individual widget removal;
- dashboard template download as JSON; and
- dashboard template import for reuse with another dataset containing compatible columns.

Widgets are kept in the current Streamlit session. Download the JSON template when you need to preserve or transfer the design.

## SQL Query

The prepared dataset is loaded into an in-memory SQLite table named:

```sql
uploaded_data
```

Example query:

```sql
SELECT
    "DPD",
    SUM("Amount") AS "Total Amount"
FROM uploaded_data
GROUP BY "DPD"
ORDER BY "DPD"
```

Column names containing spaces must be enclosed in double quotation marks, such as `"Outstanding Amount"`.

The SQL tab provides:

- an exact column/schema reference;
- `SELECT` and `WITH` query support;
- named query-result tables stored in the current session;
- configurable result limits up to 10,000 rows;
- CSV download; and
- deletion of saved result tables.

Data-changing commands such as `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, and `CREATE` are blocked. The uploaded dataset remains unchanged.

## Project structure

```text
auto_analytics/
├── app.py
├── analytics_engine/
│   ├── cleaning.py          # preparation pipeline and audit trail
│   ├── custom_analytics.py  # request parsing and grouped KPI calculations
│   ├── ingestion.py         # CSV/Excel readers
│   ├── models.py            # configuration/result dataclasses
│   ├── profiling.py         # quality scoring support
│   └── sql_query.py         # read-only SQLite query engine
├── sample_data/
│   ├── sales_sample.csv
│   └── dpd_amount_sample.csv
├── tests/
│   └── test_engine.py
├── .streamlit/config.toml
├── requirements.txt
├── run_app.bat
└── run_app.sh
```

Legacy analysis/reporting modules remain in the engine for compatibility but are no longer exposed as application tabs.

## Run automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Operating controls

- Keep outlier treatment on **Flag only** until a business owner approves capping.
- Review the cleaning log before publishing KPI results.
- Download the dashboard-template JSON before restarting the application.
- SQL queries are intentionally read-only.
- Do not expose confidential datasets through a public deployment without authentication.

## Data-size note

The current MVP works with datasets that fit in application memory. For large datasets or multi-user production use, move preparation and SQL execution to PostgreSQL, DuckDB, or another managed query layer.

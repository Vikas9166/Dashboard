"""Safe tabular file ingestion."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".txt", ".xlsx", ".xls"}


def _as_bytes(payload: bytes | bytearray | BinaryIO) -> bytes:
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if hasattr(payload, "getvalue"):
        return bytes(payload.getvalue())
    return payload.read()


def get_excel_sheet_names(file_name: str, payload: bytes | BinaryIO) -> list[str]:
    """Return workbook sheet names without writing the upload to disk."""

    extension = Path(file_name).suffix.lower()
    if extension not in {".xlsx", ".xls"}:
        return []
    workbook = pd.ExcelFile(BytesIO(_as_bytes(payload)))
    return list(workbook.sheet_names)


def read_tabular(
    file_name: str,
    payload: bytes | bytearray | BinaryIO,
    sheet_name: str | int = 0,
) -> pd.DataFrame:
    """Read a CSV, text, or Excel upload into a DataFrame."""

    extension = Path(file_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{extension or 'unknown'}'. "
            "Upload CSV, TXT, XLSX, or XLS."
        )

    content = _as_bytes(payload)
    if not content:
        raise ValueError("The uploaded file is empty.")

    if extension in {".xlsx", ".xls"}:
        data = pd.read_excel(BytesIO(content), sheet_name=sheet_name)
    else:
        try:
            data = pd.read_csv(BytesIO(content), sep=None, engine="python")
        except UnicodeDecodeError:
            data = pd.read_csv(
                BytesIO(content), sep=None, engine="python", encoding="latin-1"
            )

    if not isinstance(data, pd.DataFrame):
        raise ValueError("The selected sheet could not be read as a table.")
    if data.empty and len(data.columns) == 0:
        raise ValueError("No tabular data was found in the selected file or sheet.")
    return data

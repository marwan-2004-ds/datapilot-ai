"""Read tabular files without making the user think about encodings or separators."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

SUPPORTED = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet")
# cp1256 covers Arabic exports from Excel on Windows.
ENCODINGS = ("utf-8-sig", "cp1256", "latin-1")


def _decode(raw: bytes) -> str:
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the file with any supported encoding.")


def _read_delimited(raw: bytes) -> pd.DataFrame:
    text = _decode(raw)
    try:
        separator = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|").delimiter
    except csv.Error:
        separator = ","
    return pd.read_csv(io.StringIO(text), sep=separator)


def load_data(source, name: str | None = None) -> pd.DataFrame:
    """Load a path, bytes or file-like object into a DataFrame."""
    if isinstance(source, (str, Path)):
        name = name or str(source)
        raw = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw = source
    else:
        name = name or getattr(source, "name", None)
        raw = source.read()

    suffix = Path(name or "data.csv").suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{suffix}'. Use one of: {', '.join(SUPPORTED)}")

    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(raw))
    elif suffix == ".json":
        df = pd.read_json(io.BytesIO(raw))
    elif suffix == ".parquet":
        df = pd.read_parquet(io.BytesIO(raw))
    else:
        df = _read_delimited(raw)

    if df.empty or df.shape[1] == 0:
        raise ValueError("The file has no data rows.")
    df.columns = [str(c) for c in df.columns]
    return df

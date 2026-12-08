"""Column type detection and data-quality scoring."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

NUMERIC, CATEGORICAL, DATETIME, BOOLEAN, TEXT, ID, CONSTANT = (
    "numeric", "categorical", "datetime", "boolean", "text", "id", "constant",
)

_CURRENCY = re.compile(r"[,$€£%\s]|EGP|SAR|AED", re.IGNORECASE)
_DATE_HINT = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
_ID_NAME = re.compile(r"(^|_|\s)(id|uuid|code|key)($|_|\s)|Id$|ID$")
_BOOL_WORDS = {"yes", "no", "true", "false"}


def to_numeric(series: pd.Series) -> pd.Series:
    """Parse numbers written as text, such as '$1,200' or '45%'."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = series.astype("string").str.replace(_CURRENCY, "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def to_datetime(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce", format="mixed")


def detect_kind(series: pd.Series, name: str = "") -> str:
    values = series.dropna()
    if values.empty or values.nunique() <= 1:
        return CONSTANT
    unique = values.nunique()
    if pd.api.types.is_bool_dtype(series):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return DATETIME
    if pd.api.types.is_numeric_dtype(series):
        is_whole = bool(np.all(np.mod(values, 1) == 0))
        if is_whole and unique / len(values) > 0.95 and _ID_NAME.search(name):
            return ID
        if unique == 2 and set(values.unique()) <= {0, 1}:
            return BOOLEAN
        return NUMERIC

    text = values.astype(str).str.strip()
    sample = text.head(500)
    if set(sample.str.lower().unique()) <= _BOOL_WORDS:
        return BOOLEAN
    if sample.str.contains(_DATE_HINT).mean() > 0.9 and to_datetime(sample).notna().mean() > 0.9:
        return DATETIME
    # Leading zeros (phone numbers, postal codes) are identifiers, not quantities.
    if not sample.str.match(r"^0\d+$").any() and to_numeric(sample).notna().mean() > 0.9:
        return NUMERIC
    if unique / len(values) > 0.95 and (_ID_NAME.search(name) or sample.str.len().mean() < 25) and len(values) > 20:
        return ID
    if sample.str.len().mean() > 40 or unique > max(50, 0.5 * len(values)):
        return TEXT
    return CATEGORICAL


def detect_kinds(df: pd.DataFrame) -> dict[str, str]:
    return {column: detect_kind(df[column], column) for column in df.columns}


def outlier_mask(series: pd.Series) -> pd.Series:
    """Tukey fences at 1.5 x IQR."""
    q1, q3 = series.quantile([0.25, 0.75])
    spread = q3 - q1
    if not spread > 0:
        return pd.Series(False, index=series.index)
    return (series < q1 - 1.5 * spread) | (series > q3 + 1.5 * spread)


def profile(df: pd.DataFrame) -> dict:
    kinds = detect_kinds(df)
    columns, issues = [], []
    for name in df.columns:
        series, kind = df[name], kinds[name]
        missing = float(series.isna().mean())
        info = {"name": name, "kind": kind, "missing_pct": round(missing * 100, 2),
                "unique": int(series.nunique())}
        if kind == NUMERIC:
            numbers = to_numeric(series).dropna()
            if len(numbers):
                info.update(mean=float(numbers.mean()), median=float(numbers.median()),
                            min=float(numbers.min()), max=float(numbers.max()),
                            outliers=int(outlier_mask(numbers).sum()))
            if not pd.api.types.is_numeric_dtype(series):
                issues.append(f"'{name}' holds numbers stored as text.")
        if missing > 0:
            issues.append(f"'{name}' is missing {missing:.1%} of its values.")
        if kind == CONSTANT:
            issues.append(f"'{name}' has a single value and carries no information.")
        columns.append(info)

    duplicates = int(df.duplicated().sum())
    if duplicates:
        issues.append(f"{duplicates} duplicated rows.")

    missing_ratio = float(df.isna().mean().mean())
    duplicate_ratio = duplicates / max(len(df), 1)
    constant_ratio = sum(k == CONSTANT for k in kinds.values()) / max(len(kinds), 1)
    score = 100 - 120 * missing_ratio - 100 * duplicate_ratio - 40 * constant_ratio

    return {
        "rows": int(len(df)),
        "columns_count": int(df.shape[1]),
        "duplicates": duplicates,
        "missing_cells": int(df.isna().sum().sum()),
        "quality_score": int(round(min(100, max(0, score)))),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        "kinds": kinds,
        "columns": columns,
        "issues": issues,
    }

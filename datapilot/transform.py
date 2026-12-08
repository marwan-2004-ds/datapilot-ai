"""Reshape data with a list of replayable steps. No step evaluates user-written code."""
from __future__ import annotations

import operator

import numpy as np
import pandas as pd

from . import profiling as p

OPERATIONS = ("Filter rows", "Calculate a column", "Split a date", "Change text case",
              "Rename a column", "Drop columns", "Group and summarise")
COMPARISONS = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge,
               "<": operator.lt, "<=": operator.le}
MATHS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
SUMMARIES = ("sum", "mean", "median", "min", "max", "count", "nunique")


def _need(df: pd.DataFrame, *columns: str) -> None:
    missing = [c for c in columns if c not in df]
    if missing:
        raise ValueError(f"Column not found: {', '.join(map(str, missing))}")


def _filter(df, step):
    column, op, value = step["column"], step["compare"], step["value"]
    _need(df, column)
    series = df[column]
    if op == "contains":
        mask = series.astype(str).str.contains(str(value), case=False, regex=False, na=False)
    elif p.detect_kind(series) == p.NUMERIC:
        mask = COMPARISONS[op](p.to_numeric(series), float(value))
    elif op in ("==", "!="):
        mask = COMPARISONS[op](series.astype(str), str(value))
    else:
        raise ValueError(f"'{op}' needs a numeric column; '{column}' is text.")
    return df[mask].reset_index(drop=True)


def _calculate(df, step):
    left, right, name = step["left"], step["right"], str(step["name"]).strip()
    _need(df, left, right)
    if not name:
        raise ValueError("Give the new column a name.")
    result = MATHS[step["math"]](p.to_numeric(df[left]), p.to_numeric(df[right]))
    return df.assign(**{name: result.replace([np.inf, -np.inf], np.nan)})


def _split_date(df, step):
    column = step["column"]
    _need(df, column)
    dates = p.to_datetime(df[column])
    if dates.notna().sum() == 0:
        raise ValueError(f"'{column}' does not contain dates.")
    return df.assign(**{f"{column}_year": dates.dt.year, f"{column}_month": dates.dt.month,
                        f"{column}_weekday": dates.dt.day_name()})


def _text_case(df, step):
    column, case = step["column"], step["case"]
    _need(df, column)
    if case not in ("lower", "upper", "title"):
        raise ValueError("Case must be lower, upper or title.")
    return df.assign(**{column: df[column].map(lambda v: getattr(v, case)() if isinstance(v, str) else v)})


def _rename(df, step):
    column, name = step["column"], str(step["name"]).strip()
    _need(df, column)
    if not name or name in df:
        raise ValueError("The new name must be non-empty and not already used.")
    return df.rename(columns={column: name})


def _drop(df, step):
    _need(df, *step["columns"])
    if len(step["columns"]) >= df.shape[1]:
        raise ValueError("At least one column must remain.")
    return df.drop(columns=step["columns"])


def _group(df, step):
    by, values, how = step["by"], step["values"], step["how"]
    if not by or not values:
        raise ValueError("Choose the columns to group by and the columns to summarise.")
    _need(df, *by, *values)
    if how not in SUMMARIES:
        raise ValueError(f"Unknown summary: {how}")
    data = df.copy()
    if how not in ("count", "nunique"):
        for column in values:
            data[column] = p.to_numeric(data[column])
    grouped = data.groupby(by, dropna=False)[[v for v in values if v not in by]].agg(how)
    return grouped.add_prefix(f"{how}_").reset_index()


_HANDLERS = dict(zip(OPERATIONS, (_filter, _calculate, _split_date, _text_case, _rename, _drop, _group)))


def apply_steps(df: pd.DataFrame, steps: list[dict]) -> pd.DataFrame:
    for step in steps:
        handler = _HANDLERS.get(step.get("op"))
        if handler is None:
            raise ValueError(f"Unknown step: {step.get('op')!r}")
        df = handler(df, step)
        if df.empty:
            raise ValueError(f"'{step['op']}' removed every row.")
    return df


def ml_ready(df: pd.DataFrame, target: str | None = None) -> pd.DataFrame:
    """All-numeric table for use in other tools: dates split, categories encoded, numbers scaled.

    It learns from every row, so split first if you will use it to measure a model.
    """
    parts = {}
    for column, kind in p.detect_kinds(df).items():
        if column == target:
            continue
        if kind == p.NUMERIC:
            values = p.to_numeric(df[column])
            values = values.fillna(values.median())
            parts[column] = (values - values.mean()) / (values.std() or 1)
        elif kind == p.DATETIME:
            dates = p.to_datetime(df[column])
            parts[f"{column}_year"] = dates.dt.year
            parts[f"{column}_month"] = dates.dt.month
        elif kind in (p.CATEGORICAL, p.BOOLEAN):
            values = df[column].astype(object).where(df[column].notna(), "missing").astype(str)
            for level in values.value_counts().index[:20]:
                parts[f"{column}={level}"] = (values == level).astype(int)
    if target and target in df:
        parts[target] = df[target]
    return pd.DataFrame(parts)

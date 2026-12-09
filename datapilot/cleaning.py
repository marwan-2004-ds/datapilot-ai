"""Cleaning as a recipe: a JSON list of steps that can be replayed on new files."""
from __future__ import annotations

import pandas as pd

from . import profiling as p

# Steps that only fix representation. They learn nothing from the data, so they are
# safe to apply before model training (imputation and clipping would leak).
STRUCTURAL_OPS = ("trim_text", "convert_types", "drop_duplicates", "drop_columns")


def suggest_recipe(df: pd.DataFrame, report: dict | None = None) -> list[dict]:
    report = report or p.profile(df)
    kinds = report["kinds"]
    steps: list[dict] = [{"op": "trim_text"}]

    types = {c: k for c, k in kinds.items() if k in (p.NUMERIC, p.DATETIME)}
    if types:
        steps.append({"op": "convert_types", "types": types})
    steps.append({"op": "drop_duplicates"})

    useless = [c["name"] for c in report["columns"]
               if c["kind"] == p.CONSTANT or c["missing_pct"] > 70]
    if useless:
        steps.append({"op": "drop_columns", "columns": useless})

    impute = {}
    for column in report["columns"]:
        name = column["name"]
        if not column["missing_pct"] or name in useless:
            continue
        if column["kind"] == p.NUMERIC:
            impute[name] = "median"
        elif column["kind"] in (p.CATEGORICAL, p.BOOLEAN):
            impute[name] = "mode"
    if impute:
        steps.append({"op": "impute", "columns": impute})
    return steps


def _trim_text(df, step):
    for column in df.select_dtypes(include=["object", "string"]).columns:
        stripped = df[column].map(lambda v: v.strip() if isinstance(v, str) else v)
        df[column] = stripped.mask(stripped.isin(["", "NA", "N/A", "null", "?"]))
    return df, "Trimmed text and normalised empty markers"


def _convert_types(df, step):
    done = []
    for column, kind in step["types"].items():
        if column not in df:
            continue
        if kind == p.NUMERIC and not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = p.to_numeric(df[column])
            done.append(column)
        elif kind == p.DATETIME and not pd.api.types.is_datetime64_any_dtype(df[column]):
            df[column] = p.to_datetime(df[column])
            done.append(column)
    return df, f"Converted types: {', '.join(done) or 'nothing to convert'}"


def _drop_duplicates(df, step):
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, f"Removed {before - len(df)} duplicated rows"


def _drop_columns(df, step):
    present = [c for c in step["columns"] if c in df]
    return df.drop(columns=present), f"Dropped columns: {', '.join(present) or 'none'}"


def _impute(df, step):
    filled = 0
    for column, strategy in step["columns"].items():
        if column not in df or not df[column].isna().any():
            continue
        if strategy == "median":
            value = p.to_numeric(df[column]).median()
        elif strategy == "mean":
            value = p.to_numeric(df[column]).mean()
        else:
            modes = df[column].mode(dropna=True)
            value = modes.iloc[0] if len(modes) else None
        if value is None or pd.isna(value):
            continue
        filled += int(df[column].isna().sum())
        df[column] = df[column].fillna(value)
    return df, f"Filled {filled} missing values"


def _clip_outliers(df, step):
    clipped = 0
    for column in step["columns"]:
        if column not in df or not pd.api.types.is_numeric_dtype(df[column]):
            continue
        q1, q3 = df[column].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        clipped += int(((df[column] < low) | (df[column] > high)).sum())
        df[column] = df[column].clip(low, high)
    return df, f"Clipped {clipped} outlier values"


_OPERATIONS = {
    "trim_text": _trim_text,
    "convert_types": _convert_types,
    "drop_duplicates": _drop_duplicates,
    "drop_columns": _drop_columns,
    "impute": _impute,
    "clip_outliers": _clip_outliers,
}


CHANGE_COLUMNS = ["row", "column", "before", "after", "reason"]


def _entries(rows, column, before, after, reason) -> pd.DataFrame:
    return pd.DataFrame({"row": [str(r) for r in rows], "column": str(column),
                         "before": before, "after": after, "reason": reason}, columns=CHANGE_COLUMNS)


def _text(values: pd.Series) -> list[str]:
    return ["" if pd.isna(v) else str(v) for v in values]


def _changes(old: pd.DataFrame, new: pd.DataFrame, step: dict, rows: pd.Series) -> list[pd.DataFrame]:
    """What one step did, cell by cell. rows holds each line's number in the original data."""
    op, found = step["op"], []
    if op == "drop_duplicates":
        keys = pd.util.hash_pandas_object(old, index=False)
        first = rows.groupby(keys.values).transform("first")
        for row, original in zip(rows[old.duplicated().values], first[old.duplicated().values]):
            found.append(_entries([row], "(whole row)", "", "removed", f"Repeats row {original}"))
        return found
    for column in old.columns:
        if column not in new:
            found.append(_entries(["all"], column, "", "removed", "Column removed: constant or mostly empty"))
            continue
        before, after = old[column], new[column]
        if op == "convert_types":
            if before.dtype == after.dtype:
                continue
            kind = "dates" if pd.api.types.is_datetime64_any_dtype(after) else "numbers"
            found.append(_entries(["all"], column, "text", kind, f"Column converted to {kind}"))
            changed, reason = before.notna() & after.isna(), f"Could not be read as {kind}"
        elif op == "impute":
            changed = before.isna() & after.notna()
            reason = f"Missing value filled with the {step['columns'].get(column, 'mode')}"
        else:
            changed = (before.notna() & (after.isna() | before.ne(after))).fillna(False).astype(bool)
            reason = "Outlier clipped" if op == "clip_outliers" else "Spaces trimmed or empty marker cleared"
        if changed.any():
            olds, news = _text(before[changed]), _text(after[changed])
            if op == "trim_text":  # quotes make the removed spaces visible
                olds, news = [f'"{v}"' for v in olds], [f'"{v}"' if v else "" for v in news]
            found.append(_entries(rows[changed.values], column, olds, news, reason))
    return found


def apply_recipe(df: pd.DataFrame, recipe: list[dict],
                 changes: list | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Run the recipe. Pass a list as changes to also collect every change made."""
    df, log = df.copy(), []
    rows = pd.Series(range(1, len(df) + 1))
    for step in recipe:
        operation = _OPERATIONS.get(step.get("op"))
        if operation is None:
            raise ValueError(f"Unknown cleaning step: {step.get('op')!r}")
        old = df.copy() if changes is not None else None
        df, message = operation(df, step)
        log.append(message)
        if changes is not None:
            changes.extend(_changes(old, df, step, rows))
            if step["op"] == "drop_duplicates":
                rows = rows[~old.duplicated().values].reset_index(drop=True)
    return df, log


def change_table(changes: list) -> pd.DataFrame:
    if not changes:
        return pd.DataFrame(columns=CHANGE_COLUMNS)
    return pd.concat(changes, ignore_index=True)


def structural_only(recipe: list[dict]) -> list[dict]:
    return [step for step in recipe if step["op"] in STRUCTURAL_OPS]

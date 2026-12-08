"""A plain-language record of everything the full analysis did to the data.

Each step is {"title", "what" (what was done and why), "found" (results), "table" (optional rows)}.
"""
from __future__ import annotations

import pandas as pd

from . import profiling as p

_KIND_NAMES = {p.NUMERIC: "number", p.DATETIME: "date", p.CATEGORICAL: "category", p.BOOLEAN: "yes/no",
               p.ID: "identifier", p.TEXT: "free text", p.CONSTANT: "single value"}


def _step(title: str, what: str, found: list[str], table: list[dict] | None = None) -> dict:
    return {"title": title, "what": what, "found": found, "table": table or []}


def _names(values, limit: int = 12) -> str:
    values = [str(v) for v in values]
    more = f" and {len(values) - limit} more" if len(values) > limit else ""
    return ", ".join(values[:limit]) + more if values else "none"


def _inspect(raw, profile):
    kinds = profile["kinds"]
    by_kind: dict[str, list] = {}
    for column, kind in kinds.items():
        by_kind.setdefault(_KIND_NAMES.get(kind, str(kind)), []).append(column)
    return [
        _step("Read the data", "Loaded the table and measured its size.",
              [f"{len(raw):,} rows and {raw.shape[1]} columns."]),
        _step("Recognise column types",
              "Looked at the values in each column to decide whether it is a number, date, category and so on.",
              [f"{len(columns)} × {kind}: {_names(columns)}" for kind, columns in by_kind.items()]),
        _step("Check data quality", "Counted missing values and repeated rows, and gave a score out of 100.",
              [f"Quality score {profile['quality_score']}/100.",
               f"{profile['missing_cells']:,} missing cells and {profile['duplicates']:,} repeated rows."]
              + list(profile["issues"]),
              [{"column": c["name"], "type": _KIND_NAMES.get(c["kind"], c["kind"]),
                "missing %": c["missing_pct"], "different values": c["unique"]} for c in profile["columns"]]),
    ]


def _cleaning(raw, cleaned, log):
    return _step("Clean the data",
                 "Applied the cleaning recipe in order. Your original file is not changed.",
                 list(log) + [f"Result: {len(raw):,} → {len(cleaned):,} rows, "
                              f"{raw.shape[1]} → {cleaned.shape[1]} columns."])


def _statistics(cleaned, numeric):
    if not numeric:
        return _step("Describe the numbers", "Summary statistics for numeric columns.",
                     ["Skipped: there are no numeric columns."])
    table = []
    for column in numeric:
        values = cleaned[column].dropna()
        table.append({"column": column, "average": round(float(values.mean()), 2),
                      "median": round(float(values.median()), 2), "smallest": round(float(values.min()), 2),
                      "largest": round(float(values.max()), 2), "std dev": round(float(values.std()), 2),
                      "skew": round(float(values.skew()), 2)})
    skewed = [r["column"] for r in table if abs(r["skew"]) > 1]
    return _step("Describe the numbers",
                 "Calculated the centre, range and spread of every numeric column.",
                 [f"Summarised {len(table)} numeric columns.",
                  f"Strongly lopsided columns (the average can mislead): {_names(skewed)}."], table)


def _categories(cleaned, categorical):
    if not categorical:
        return _step("Analyse categories", "Counted the values of category columns.",
                     ["Skipped: there are no category columns."])
    table = []
    for column in categorical:
        counts = cleaned[column].value_counts()
        if counts.empty:
            continue
        table.append({"column": column, "different values": int(len(counts)), "most common": str(counts.index[0]),
                      "share %": round(float(counts.iloc[0] / counts.sum() * 100), 1)})
    dominated = [r["column"] for r in table if r["share %"] >= 80]
    return _step("Analyse categories", "Found the most common value in each category column.",
                 [f"Analysed {len(table)} category columns.",
                  f"Columns dominated by one value (80% or more): {_names(dominated)}."], table)


def _relationships(cleaned, numeric):
    if len(numeric) < 2:
        return _step("Look for relationships", "Correlation between numeric columns.",
                     ["Skipped: at least two numeric columns are needed."])
    matrix = cleaned[numeric].corr()
    pairs = [(a, b, float(matrix.loc[a, b])) for i, a in enumerate(numeric) for b in numeric[i + 1:]
             if pd.notna(matrix.loc[a, b])]
    pairs.sort(key=lambda row: -abs(row[2]))
    strong = [row for row in pairs if abs(row[2]) >= 0.5]
    return _step("Look for relationships",
                 "Measured how pairs of numbers move together (-1 to +1). This shows association, not cause.",
                 [f"Compared {len(pairs)} pairs; {len(strong)} are strongly related."],
                 [{"first": a, "second": b, "correlation": round(r, 2)} for a, b, r in pairs[:8]])


def _outliers(cleaned, numeric, anomalies):
    table = []
    for column in numeric:
        values = cleaned[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        count = int(((values < low) | (values > high)).sum())
        if count:
            table.append({"column": column, "unusual values": count, "normal from": round(float(low), 2),
                          "normal to": round(float(high), 2)})
    return _step("Detect outliers and unusual rows",
                 "Checked each number against its normal range, then used Isolation Forest on whole rows. "
                 "Nothing was deleted: unusual is not the same as wrong.",
                 [f"{len(table)} columns contain values outside the normal range.",
                  f"{len(anomalies):,} rows look unusual as a whole."], table)


def _time(cleaned, dates):
    if not dates:
        return _step("Check time coverage", "Looks at date columns.", ["Skipped: there is no date column."])
    found = []
    for column in dates:
        values = cleaned[column].dropna()
        if len(values):
            found.append(f"{column}: from {values.min():%Y-%m-%d} to {values.max():%Y-%m-%d} "
                         f"({(values.max() - values.min()).days:,} days).")
    return _step("Check time coverage", "Found the period each date column covers.", found or ["No usable dates."])


def _model(model, note):
    if model is None:
        return [_step("Train models", "Predictive modelling.", [f"Skipped: {note}"])]
    deep = model.evaluation.get("deep", {})
    importance = [r for r in model.importance if r["importance"] > 0][:6]
    return [
        _step("Prepare the data for modelling",
              "Chose the columns to learn from; filled gaps, scaled numbers and encoded categories "
              "inside the training folds so the test rows stay unseen.",
              [f"Predicting '{model.target}' ({model.task}).",
               f"Learning from {len(model.features)} columns: {_names(model.features)}."] + list(model.warnings)),
        _step("Train and compare models",
              "Held back 20% of rows for testing and cross-validated every model on the rest, "
              "including a baseline and a deep neural network.",
              [f"Compared {len(model.leaderboard)} models. Winner: {model.best_name}."]
              + ([f"The deep network trained for {deep['epochs']} epochs."] if deep else []),
              model.leaderboard),
        _step("Test the winner", "Scored the best model on the rows it never saw.",
              [f"{name}: {value}" for name, value in model.metrics.items()]),
        _step("Explain the model", "Shuffled one column at a time to see how much the score drops.",
              [f"Most useful column: {importance[0]['feature']}." if importance
               else "No single column stands out."], importance),
    ]


def build(raw, cleaned, profile, log, insights, anomalies, charts, model, note) -> list[dict]:
    kinds = p.detect_kinds(cleaned)
    numeric = [c for c, k in kinds.items() if k == p.NUMERIC and pd.api.types.is_numeric_dtype(cleaned[c])]
    categorical = [c for c, k in kinds.items() if k in (p.CATEGORICAL, p.BOOLEAN)]
    dates = [c for c, k in kinds.items() if k == p.DATETIME and pd.api.types.is_datetime64_any_dtype(cleaned[c])]
    steps = _inspect(raw, profile)
    steps += [_cleaning(raw, cleaned, log), _statistics(cleaned, numeric), _categories(cleaned, categorical),
              _relationships(cleaned, numeric), _outliers(cleaned, numeric, anomalies), _time(cleaned, dates),
              _step("Write the key findings", "Turned the strongest patterns into sentences.",
                    [str(i).replace("**", "") for i in insights] or ["No strong patterns found."]),
              _step("Draw the charts", "Picked charts that suit the column types.",
                    [f"{len(charts)} charts created (see Results > Charts)."])]
    return steps + _model(model, note)


def as_text(steps: list[dict]) -> str:
    lines = ["# What was done to the data", ""]
    for number, step in enumerate(steps, 1):
        lines += [f"## {number}. {step['title']}", step["what"], ""]
        lines += [f"- {item}" for item in step["found"]] + [""]
    return "\n".join(lines)

"""Compare your own work with the application's, on equal terms."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from . import automl, cleaning, profiling as p

ROW_ID = "row_id"


@dataclass
class Challenge:
    """The same training rows and the same hidden test rows for you and for the app."""

    target: str
    task: str
    train: pd.DataFrame
    test: pd.DataFrame      # features only
    answers: pd.DataFrame   # row_id and the true value
    app_model: automl.ModelResult
    app_predictions: pd.DataFrame


def _labels(series: pd.Series) -> pd.Series:
    """Make 1, 1.0 and ' 1 ' compare equal."""
    def clean(value):
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            value = int(value)
        return str(value).strip()

    return series.map(clean)


def make_challenge(df: pd.DataFrame, target: str, seed: int = 42) -> Challenge:
    if ROW_ID in df:
        raise ValueError(f"Rename the column '{ROW_ID}' first.")
    if target not in df:
        raise ValueError(f"Target column '{target}' does not exist.")
    # Remove duplicates before splitting, so a test row cannot also be in training.
    data = df.drop_duplicates()
    data = data[data[target].notna()].reset_index(drop=True)
    if len(data) < 60:
        raise ValueError("At least 60 labelled rows are needed for a fair comparison.")
    data.insert(0, ROW_ID, np.arange(len(data)))

    numeric_target = p.to_numeric(data[target])
    if numeric_target.notna().all():
        data[target] = numeric_target
    task = automl.detect_task(data[target])
    stratify = None
    if task == automl.CLASSIFICATION and data[target].value_counts().min() >= 2:
        stratify = data[target]
    train, test = train_test_split(data, test_size=0.2, random_state=seed, stratify=stratify)

    model = automl.train(train.drop(columns=ROW_ID), target)
    features = test.drop(columns=target)
    scored = model.predict(features.drop(columns=ROW_ID))
    app_predictions = pd.DataFrame({ROW_ID: features[ROW_ID].to_numpy(),
                                    "prediction": scored[f"predicted_{target}"].to_numpy()})
    return Challenge(target, task, train.reset_index(drop=True), features.reset_index(drop=True),
                     test[[ROW_ID, target]].reset_index(drop=True), model, app_predictions)


def _score(task: str, truth: pd.Series, predicted: pd.Series) -> dict:
    if task == automl.CLASSIFICATION:
        truth, predicted = _labels(truth), _labels(predicted)
        unknown = set(predicted) - set(truth)
        if len(unknown) == predicted.nunique():
            raise ValueError(f"Predictions must use the labels {sorted(set(truth))}.")
        return {"F1 (macro)": f1_score(truth, predicted, average="macro", zero_division=0),
                "Accuracy": accuracy_score(truth, predicted)}
    predicted = p.to_numeric(predicted)
    if predicted.isna().any():
        raise ValueError("Every prediction must be a number.")
    truth = truth.astype("float64")
    return {"R²": r2_score(truth, predicted), "MAE (lower is better)": mean_absolute_error(truth, predicted)}


def score_submission(challenge: Challenge, submission: pd.DataFrame) -> dict:
    """Score a file with columns row_id and prediction against the hidden answers."""
    if not {ROW_ID, "prediction"} <= set(submission.columns):
        raise ValueError(f"The file needs two columns: {ROW_ID} and prediction.")
    if submission[ROW_ID].duplicated().any():
        raise ValueError("Each row_id must appear only once.")
    merged = challenge.answers.merge(submission[[ROW_ID, "prediction"]], on=ROW_ID, how="left")
    missing = int(merged["prediction"].isna().sum())
    if missing:
        raise ValueError(f"{missing} test rows have no prediction.")
    merged = merged.merge(challenge.app_predictions.rename(columns={"prediction": "app"}), on=ROW_ID)

    yours = _score(challenge.task, merged[challenge.target], merged["prediction"])
    app = _score(challenge.task, merged[challenge.target], merged["app"])
    headline = next(iter(yours))
    # A percentage of a score at or below zero has no meaning.
    percent = round(100 * yours[headline] / app[headline]) if app[headline] > 0 and yours[headline] >= 0 else None
    table = [{"metric": m, "you": round(float(yours[m]), 4), "app": round(float(app[m]), 4)} for m in yours]
    result = {"table": table, "headline": headline, "percent_of_app": percent,
              "test_rows": len(merged), "app_model": challenge.app_model.best_name}
    if challenge.task == automl.CLASSIFICATION:
        result["agreement"] = round(100 * float((_labels(merged["prediction"]) == _labels(merged["app"])).mean()))
    return result


def _problems(df: pd.DataFrame, kinds: dict) -> dict:
    """Count each kind of problem. `kinds` comes from the original file."""
    text = df.select_dtypes(include=["object", "string"])
    stray = sum(int(text[c].map(lambda v: isinstance(v, str) and v != v.strip()).sum()) for c in text)
    wrong_type = sum(
        (kind == p.NUMERIC and column in df and not pd.api.types.is_numeric_dtype(df[column]))
        for column, kind in kinds.items())
    return {"Duplicated rows": int(df.duplicated().sum()), "Missing cells": int(df.isna().sum().sum()),
            "Text with extra spaces": stray, "Numbers stored as text": int(wrong_type)}


def compare_cleaning(raw: pd.DataFrame, yours: pd.DataFrame) -> dict:
    """How much of each problem in the original file did you and the app fix?"""
    kinds = p.detect_kinds(raw)
    app, _ = cleaning.apply_recipe(raw, cleaning.suggest_recipe(raw))
    before, mine, theirs = (_problems(frame, kinds) for frame in (raw, yours, app))

    def fixed(after: int, start: int) -> int:
        return round(100 * max(0, start - after) / start)

    table = [{"problem": name, "in original": count, "left in yours": mine[name], "left in app's": theirs[name],
              "you fixed %": fixed(mine[name], count), "app fixed %": fixed(theirs[name], count)}
             for name, count in before.items() if count]
    average = lambda key: round(float(np.mean([row[key] for row in table]))) if table else 100
    unique_rows = max(len(raw.drop_duplicates()), 1)
    return {
        "table": table, "your_score": average("you fixed %"), "app_score": average("app fixed %"),
        "rows_kept": round(100 * min(len(yours), unique_rows) / unique_rows),
        "columns_kept": round(100 * len(set(yours.columns) & set(raw.columns)) / raw.shape[1]),
    }


def analysis_coverage(df: pd.DataFrame, analysed: list[str], findings: list[str], found: list[str]) -> dict:
    """Self-assessment: columns you examined and the app's findings you also reached."""
    kinds = p.detect_kinds(df)
    useful = [c for c, k in kinds.items() if k not in (p.ID, p.CONSTANT)]
    return {
        "columns": round(100 * len(set(analysed) & set(useful)) / len(useful)) if useful else 0,
        "findings": round(100 * len(set(found) & set(findings)) / len(findings)) if findings else 0,
        "not_examined": [c for c in useful if c not in analysed],
    }

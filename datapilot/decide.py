"""Decision lab: what-if simulation, fairness audit and a model card."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

from . import automl, cleaning, profiling as p


def typical_row(model: automl.ModelResult) -> dict:
    """A realistic starting point: median numbers and most common categories."""
    row = {}
    for column, kind in model.features.items():
        values = model.reference[column].dropna()
        if kind == p.NUMERIC:
            row[column] = float(values.median())
        else:
            modes = values.mode()
            row[column] = modes.iloc[0] if len(modes) else None
    return row


def _predict_rows(model: automl.ModelResult, rows: list[dict]):
    X = automl._prepare_features(pd.DataFrame(rows), model.features)
    prediction = model.pipeline.predict(X)
    if model.task == automl.CLASSIFICATION:
        return prediction, model.pipeline.predict_proba(X)
    return prediction, None


def what_if(model: automl.ModelResult, row: dict) -> dict:
    prediction, probabilities = _predict_rows(model, [row])
    if probabilities is None:
        return {"prediction": float(prediction[0])}
    chances = {str(c): float(v) for c, v in zip(model.pipeline.classes_, probabilities[0])}
    return {"prediction": str(prediction[0]), "probabilities": chances}


def best_changes(model: automl.ModelResult, row: dict, goal: str, limit: int = 5) -> list[dict]:
    """Single-column changes that move the model most towards a goal.

    goal: a class name for classification, 'increase' or 'decrease' for regression.
    These describe the model's behaviour. They are not proof of cause and effect.
    """
    candidates = []
    for column, kind in model.features.items():
        values = model.reference[column].dropna()
        if kind == p.NUMERIC:
            options = np.unique(values.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2))
        elif kind == p.DATETIME:
            continue
        else:
            options = values.value_counts().head(10).index
        candidates += [(column, option) for option in options if option != row[column]]
    if not candidates:
        return []

    rows = [{**row, column: option} for column, option in candidates]
    prediction, probabilities = _predict_rows(model, [row] + rows)
    if model.task == automl.CLASSIFICATION:
        classes = [str(c) for c in model.pipeline.classes_]
        scores = probabilities[:, classes.index(goal)]
    else:
        scores = prediction if goal == "increase" else -prediction

    best: dict[str, dict] = {}
    for (column, option), score, predicted in zip(candidates, scores[1:], prediction[1:]):
        gain = float(score - scores[0])
        if gain > 1e-6 and gain > best.get(column, {}).get("gain", 0):
            value = round(float(option), 2) if model.features[column] == p.NUMERIC else str(option)
            best[column] = {"column": column, "from": str(row[column]), "to": str(value), "gain": gain,
                            "new_prediction": str(predicted)}
    ordered = sorted(best.values(), key=lambda item: -item["gain"])[:limit]
    return [{**item, "gain": round(item["gain"], 3)} for item in ordered]


def fairness(model: automl.ModelResult, data: pd.DataFrame, group: str, positive: str) -> dict:
    """Compare out-of-fold predictions between groups (classification only)."""
    if model.task != automl.CLASSIFICATION:
        raise ValueError("The fairness audit works with classification models.")
    prepared, _ = cleaning.apply_recipe(data, model.recipe)
    if group not in prepared or group == model.target:
        raise ValueError("Choose a grouping column other than the target.")
    prepared = prepared[prepared[model.target].notna()]
    y = prepared[model.target].astype(str)
    classes = [str(c) for c in model.pipeline.classes_]
    prepared, y = prepared[y.isin(classes)], y[y.isin(classes)]
    if len(prepared) > automl.MAX_TRAIN_ROWS:
        prepared = prepared.sample(automl.MAX_TRAIN_ROWS, random_state=42)
        y = y.loc[prepared.index]
    if prepared[group].nunique() > 20:
        raise ValueError("Choose a column with at most 20 groups.")
    X = automl._prepare_features(prepared, model.features)
    folds = min(5, int(y.value_counts().min()))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=42) if folds > 1 else KFold(5)
    predicted = pd.Series(cross_val_predict(clone(model.pipeline), X, y, cv=splitter), index=y.index)

    rows = []
    for name, index in y.groupby(prepared[group].astype(str)).groups.items():
        truth, guess = y.loc[index], predicted.loc[index]
        actual_positive = truth == positive
        rows.append({
            "group": name, "rows": len(index),
            "predicted positive %": round(100 * float((guess == positive).mean()), 1),
            "actual positive %": round(100 * float(actual_positive.mean()), 1),
            "accuracy %": round(100 * float((truth == guess).mean()), 1),
            "found positives %": round(100 * float((guess[actual_positive] == positive).mean()), 1)
            if actual_positive.any() else None,
        })
    reliable = [r["predicted positive %"] for r in rows if r["rows"] >= 30]
    ratio = round(min(reliable) / max(reliable), 2) if len(reliable) > 1 and max(reliable) > 0 else None
    return {"group": group, "positive": positive, "table": rows, "ratio": ratio,
            "flag": ratio is not None and ratio < 0.8,
            "small_groups": [r["group"] for r in rows if r["rows"] < 30]}


def model_card(model: automl.ModelResult, audit: dict | None = None) -> str:
    """Document what the model is, how well it did and where to be careful."""
    lines = [
        f"# Model card: predicting `{model.target}`", "",
        f"- Created: {date.today().isoformat()} with DataPilot AI",
        f"- Task: {model.task}", f"- Selected model: {model.best_name}",
        f"- Inputs: {', '.join(model.features)}", "", "## Held-out performance",
        *[f"- {name}: {value}" for name, value in model.metrics.items()], "", "## Most influential inputs",
        *[f"- {i['feature']}: {i['importance']}" for i in model.importance[:5]], "", "## Data warnings",
        *([f"- {w}" for w in model.warnings] or ["- None recorded"]), "",
    ]
    if audit:
        lines += [f"## Fairness check by `{audit['group']}` (positive class: {audit['positive']})",
                  *[f"- {r['group']}: predicted positive {r['predicted positive %']}%, accuracy "
                    f"{r['accuracy %']}% ({r['rows']} rows)" for r in audit["table"]],
                  f"- Selection-rate ratio: {audit['ratio']}", ""]
    lines += ["## Intended use and limits",
              "- Decision support only; a person should review decisions that affect people.",
              "- Re-check with drift monitoring when new data arrives.",
              "- A fairness ratio is a screening signal, not a legal or ethical clearance."]
    return "\n".join(lines)

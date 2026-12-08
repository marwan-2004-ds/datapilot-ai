"""Has new data moved away from what the model was trained on? (Population Stability Index)"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cleaning, profiling as p


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.clip(expected / max(expected.sum(), 1), 1e-4, None)
    actual = np.clip(actual / max(actual.sum(), 1), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(model, new_data: pd.DataFrame) -> list[dict]:
    """Compare each model feature. PSI < 0.1 stable, 0.1-0.25 moderate, above that major."""
    prepared, _ = cleaning.apply_recipe(new_data, [s for s in model.recipe if s["op"] != "drop_duplicates"])
    rows = []
    for column, kind in model.features.items():
        if column not in prepared or kind == p.DATETIME:  # dates are expected to move
            continue
        old = model.reference[column].dropna()
        if kind == p.NUMERIC:
            new = p.to_numeric(prepared[column]).dropna()
            edges = np.unique(old.quantile(np.linspace(0, 1, 11)).to_numpy())
            if len(edges) < 3:
                edges = np.array([old.min(), old.mean(), old.max()])
            inner = edges[1:-1]
            bins = len(inner) + 1
            expected = np.bincount(np.searchsorted(inner, old, side="right"), minlength=bins)
            actual = np.bincount(np.searchsorted(inner, new, side="right"), minlength=bins)
        else:
            new = prepared[column].dropna().astype(str)
            old = old.astype(str)
            categories = sorted(set(old) | set(new))
            expected = old.value_counts().reindex(categories, fill_value=0).to_numpy()
            actual = new.value_counts().reindex(categories, fill_value=0).to_numpy()
        if not len(new):
            continue
        score = _psi(expected, actual)
        status = "stable" if score < 0.1 else "moderate" if score < 0.25 else "major"
        rows.append({"column": column, "psi": round(score, 3), "status": status})
    return sorted(rows, key=lambda row: -row["psi"])

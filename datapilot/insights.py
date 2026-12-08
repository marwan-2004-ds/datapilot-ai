"""Plain-language findings and multivariate anomaly detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import profiling as p


def _columns(kinds: dict, *wanted: str) -> list[str]:
    return [c for c, k in kinds.items() if k in wanted]


def correlation_pairs(df: pd.DataFrame, kinds: dict, threshold: float = 0.5) -> list[tuple]:
    numeric = _columns(kinds, p.NUMERIC)
    if len(numeric) < 2:
        return []
    matrix = df[numeric].corr()
    pairs = [(a, b, float(matrix.loc[a, b]))
             for i, a in enumerate(numeric) for b in numeric[i + 1:]
             if pd.notna(matrix.loc[a, b]) and abs(matrix.loc[a, b]) >= threshold]
    return sorted(pairs, key=lambda item: -abs(item[2]))


def generate_insights(df: pd.DataFrame, kinds: dict, limit: int = 12) -> list[str]:
    findings: list[tuple[float, str]] = []

    for a, b, r in correlation_pairs(df, kinds)[:5]:
        direction = "rise together" if r > 0 else "move in opposite directions"
        findings.append((abs(r), f"'{a}' and '{b}' {direction} (correlation {r:+.2f}). "
                                 "Correlation alone does not show cause."))

    numeric = _columns(kinds, p.NUMERIC)
    for column in numeric:
        values = df[column].dropna()
        if len(values) < 10:
            continue
        skew = float(values.skew())
        if abs(skew) > 2:
            findings.append((0.4, f"'{column}' is strongly skewed ({skew:+.1f}); "
                                  f"the median ({values.median():,.2f}) describes it better than the mean."))
        share = float(p.outlier_mask(values).mean())
        if share > 0.03:
            findings.append((0.3 + share, f"{share:.1%} of '{column}' values are outliers."))

    for column in _columns(kinds, p.CATEGORICAL, p.BOOLEAN):
        shares = df[column].value_counts(normalize=True)
        if len(shares) and shares.iloc[0] > 0.7:
            findings.append((0.45, f"'{column}' is imbalanced: '{shares.index[0]}' is {shares.iloc[0]:.0%} of rows."))

    # Biggest gap in a numeric measure between categories (effect size: eta squared).
    gaps = []
    for category in _columns(kinds, p.CATEGORICAL, p.BOOLEAN)[:8]:
        if df[category].nunique() > 12:
            continue
        for measure in numeric[:8]:
            data = df[[category, measure]].dropna()
            if len(data) < 30:
                continue
            total = float(((data[measure] - data[measure].mean()) ** 2).sum())
            if total == 0:
                continue
            stats = data.groupby(category)[measure].agg(["mean", "count"])
            between = float((stats["count"] * (stats["mean"] - data[measure].mean()) ** 2).sum())
            if between / total > 0.06:
                gaps.append((between / total, category, measure, stats["mean"]))
    for effect, category, measure, means in sorted(gaps, key=lambda g: -g[0])[:4]:
        findings.append((0.5 + effect,
                         f"Average '{measure}' differs by '{category}': highest for '{means.idxmax()}' "
                         f"({means.max():,.2f}), lowest for '{means.idxmin()}' ({means.min():,.2f})."))

    dates = _columns(kinds, p.DATETIME)
    if dates and numeric:
        date = dates[0]
        for measure in numeric[:3]:
            data = df[[date, measure]].dropna().sort_values(date)
            if len(data) < 30 or not pd.api.types.is_datetime64_any_dtype(data[date]):
                continue
            if abs(data[measure].corr(data[date].astype("int64"))) > 0.95:
                continue  # the measure is derived from the date itself
            third = len(data) // 3
            early, late = data[measure].iloc[:third].mean(), data[measure].iloc[-third:].mean()
            if early and abs(late - early) / abs(early) > 0.1:
                change = (late - early) / abs(early)
                findings.append((0.6, f"'{measure}' changed {change:+.0%} between the earliest and latest "
                                      f"third of the period."))

    ordered = [text for _, text in sorted(findings, key=lambda f: -f[0])]
    return ordered[:limit] or ["No strong patterns were found by the automatic checks."]


def detect_anomalies(df: pd.DataFrame, kinds: dict, contamination: float = 0.02) -> pd.DataFrame:
    """Rows that look unusual across all numeric columns together, most unusual first."""
    numeric = [c for c in _columns(kinds, p.NUMERIC) if df[c].notna().any()]
    if not numeric or len(df) < 50:
        return df.iloc[0:0]
    matrix = df[numeric].fillna(df[numeric].median())
    model = IsolationForest(contamination=contamination, random_state=42)
    flags = model.fit_predict(matrix)
    scores = -model.score_samples(matrix)
    result = df[flags == -1].copy()
    result.insert(0, "anomaly_score", np.round(scores[flags == -1], 3))
    return result.sort_values("anomaly_score", ascending=False)

"""Time-series forecasting chosen by backtest, so the method has to earn its place."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import Ridge

from . import profiling as p, viz

SEASON = {"D": 7, "W-MON": 52, "MS": 12}
LABEL = {"D": "days", "W-MON": "weeks", "MS": "months"}


def _series(df: pd.DataFrame, date_column: str, value_column: str | None, how: str):
    dates = p.to_datetime(df[date_column])
    values = p.to_numeric(df[value_column]) if how != "count" else pd.Series(1.0, index=df.index)
    frame = pd.DataFrame({"date": dates, "value": values}).dropna().sort_values("date")
    if frame.empty:
        raise ValueError("No usable dates and values.")
    span = (frame["date"].max() - frame["date"].min()).days
    frequency = "MS" if span > 550 else "W-MON" if span > 120 else "D"
    grouper = pd.Grouper(key="date", freq=frequency, closed="left", label="left")
    series = frame.groupby(grouper)["value"].agg("mean" if how == "mean" else "sum")
    # Half-finished first or last periods would look like sudden drops in a total.
    if how != "mean" and frequency != "D":
        step = pd.tseries.frequencies.to_offset(frequency)
        if frame["date"].min().normalize() > series.index[0]:
            series = series.iloc[1:]
        if len(series) and frame["date"].max().normalize() < series.index[-1] + step - pd.Timedelta(days=1):
            series = series.iloc[:-1]
    series = series.interpolate() if how == "mean" else series
    return series, frequency


def _naive(history: np.ndarray, horizon: int, season: int) -> np.ndarray:
    return np.repeat(history[-1], horizon)


def _seasonal(history: np.ndarray, horizon: int, season: int) -> np.ndarray:
    return np.resize(history[-season:], horizon)


def _trend(history: np.ndarray, horizon: int, season: int) -> np.ndarray:
    def design(positions):
        columns = [positions / len(history)]
        if len(history) >= 2 * season:
            columns += [(positions % season == k).astype(float) for k in range(season)]
        return np.column_stack(columns)

    model = Ridge(alpha=0.1).fit(design(np.arange(len(history))), history)
    return model.predict(design(np.arange(len(history), len(history) + horizon)))


def forecast(df: pd.DataFrame, date_column: str, value_column: str | None, how: str = "sum",
             horizon: int = 6) -> dict:
    series, frequency = _series(df, date_column, value_column, how)
    if len(series) < 12:
        raise ValueError(f"At least 12 {LABEL[frequency]} of history are needed (found {len(series)}).")
    horizon = int(min(max(horizon, 1), len(series) // 2))
    season, values = SEASON[frequency], series.to_numpy(dtype=float)
    test = max(3, min(horizon, len(values) // 4))
    methods = {"Last value": _naive, "Trend and seasonality": _trend}
    if len(values) - test >= season:
        methods["Same period last season"] = _seasonal
    errors = {name: values[-test:] - f(values[:-test], test, season) for name, f in methods.items()}
    scores = {name: float(np.mean(np.abs(e))) for name, e in errors.items()}
    best = min(scores, key=scores.get)

    predicted = methods[best](values, horizon, season)
    # About an 80% band, widening with distance.
    spread = 1.28 * float(np.sqrt(np.mean(errors[best] ** 2))) * np.sqrt(1 + np.arange(horizon) / test)
    future = pd.date_range(series.index[-1], periods=horizon + 1, freq=frequency)[1:]
    table = pd.DataFrame({"date": future, "forecast": predicted.round(2),
                          "low": (predicted - spread).round(2), "high": (predicted + spread).round(2)})
    if (values >= 0).all():
        table[["forecast", "low", "high"]] = table[["forecast", "low", "high"]].clip(lower=0)
    return {"history": series, "table": table, "method": best, "unit": LABEL[frequency],
            "backtest": [{"method": n, "average error": round(s, 2)} for n, s in sorted(scores.items(), key=lambda x: x[1])]}


def forecast_chart(result: dict, title: str) -> go.Figure:
    history, table = result["history"], result["table"]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=table["date"], y=table["high"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=table["date"], y=table["low"], fill="tonexty", line=dict(width=0),
                                fillcolor="rgba(244,114,48,0.2)", name="likely range"))
    figure.add_trace(go.Scatter(x=history.index, y=history.values, name="actual", line=dict(color=viz.PALETTE[0], width=2)))
    figure.add_trace(go.Scatter(x=table["date"], y=table["forecast"], name="forecast",
                                line=dict(color=viz.PALETTE[1], width=2)))
    return viz.style(figure, title)

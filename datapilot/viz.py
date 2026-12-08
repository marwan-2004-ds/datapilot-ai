"""Chart selection and a single consistent visual style."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import profiling as p

# Colour-blind-safe categorical order. Assign in this order and never cycle.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#257de0"]]
CHART_KINDS = ("bar", "line", "scatter", "histogram", "box")
AGGREGATIONS = ("mean", "sum", "count", "median", "min", "max")


def style(figure: go.Figure, title: str) -> go.Figure:
    figure.update_layout(
        title=title, template="plotly_white", colorway=PALETTE, height=380,
        margin=dict(l=40, r=20, t=60, b=40), bargap=0.15,
        font=dict(family='system-ui, "Segoe UI", sans-serif', color="#191919"),
    )
    return figure


# The app has a black background; exported reports stay light so they print well.
DARK_PALETTE = ["#e66767", "#3987e5", "#c98500", "#199e70", "#9085e9", "#d95926", "#008300", "#d55181"]
DARK_SEQUENTIAL = ["#221214", "#4d171a", "#7d1e22", "#b3262b", "#e8474a"]
DARK_DIVERGING = [[0.0, "#3987e5"], [0.5, "#2b2b2e"], [1.0, "#e66767"]]


def dark(figure: go.Figure) -> go.Figure:
    """A copy of the chart restyled for the dark interface."""
    figure = go.Figure(figure)
    swap = dict(zip(PALETTE, DARK_PALETTE))
    for trace in figure.data:
        if trace.type == "heatmap":
            trace.colorscale = DARK_DIVERGING if trace.zmin == -1 else DARK_SEQUENTIAL
            continue
        for part in ("marker", "line"):
            style_ = getattr(trace, part, None)
            colour = getattr(style_, "color", None)
            if isinstance(colour, str) and colour in swap:
                style_.color = swap[colour]
    figure.update_layout(template="plotly_dark", colorway=DARK_PALETTE, piecolorway=DARK_PALETTE,
                         treemapcolorway=DARK_PALETTE, sunburstcolorway=DARK_PALETTE,
                         iciclecolorway=DARK_PALETTE, funnelareacolorway=DARK_PALETTE,
                         paper_bgcolor="#141416", plot_bgcolor="#141416", font_color="#f4f4f5")
    if figure.layout.coloraxis.colorscale:
        figure.update_layout(coloraxis_colorscale=DARK_SEQUENTIAL)
    figure.update_geos(bgcolor="#141416", landcolor="#222226", showland=True)
    figure.update_polars(bgcolor="#141416")
    return figure


def _fold(series: pd.Series, keep: int) -> pd.Series:
    """Keep the most common categories and group the rest as 'Other'."""
    series = series.astype("string")
    top = series.value_counts().head(keep).index
    return series.where(series.isin(top) | series.isna(), "Other")


def build_chart(df: pd.DataFrame, kind: str, x: str, y: str | None = None,
                color: str | None = None, agg: str = "mean") -> go.Figure:
    if kind not in CHART_KINDS:
        raise ValueError(f"Unknown chart type '{kind}'. Use one of {CHART_KINDS}.")
    if agg not in AGGREGATIONS:
        raise ValueError(f"Unknown aggregation '{agg}'. Use one of {AGGREGATIONS}.")
    for column in (x, y, color):
        if column and column not in df:
            raise ValueError(f"Unknown column '{column}'.")
    if color in (x, y):
        color = None

    data = df[[c for c in dict.fromkeys((x, y, color)) if c]].copy()
    if color:
        # Scatter points sit anywhere, so fewer hues stay distinguishable.
        data[color] = _fold(data[color], 2 if kind == "scatter" else 7)

    if kind == "histogram":
        figure = px.histogram(data, x=x, color=color, nbins=40, color_discrete_sequence=PALETTE)
        return style(figure, f"Distribution of {x}")
    if kind == "box":
        figure = px.box(data, x=x, y=y, color=color, color_discrete_sequence=PALETTE)
        return style(figure, f"{y or x} by {x}" if y else f"Spread of {x}")
    if kind == "scatter":
        if not y:
            raise ValueError("A scatter chart needs both x and y.")
        if len(data) > 4000:
            data = data.sample(4000, random_state=42)
        figure = px.scatter(data, x=x, y=y, color=color, opacity=0.6, color_discrete_sequence=PALETTE)
        return style(figure, f"{y} against {x}")

    keys = [x] + ([color] if color else [])
    if pd.api.types.is_datetime64_any_dtype(data[x]):
        span = data[x].max() - data[x].min()
        frequency = "MS" if span.days > 180 else "W" if span.days > 45 else "D"
        keys = [pd.Grouper(key=x, freq=frequency)] + ([color] if color else [])
    if y and agg != "count":
        if not pd.api.types.is_numeric_dtype(data[y]):
            raise ValueError(f"'{y}' must be numeric to compute the {agg}.")
        grouped = data.groupby(keys, observed=True)[y].agg(agg).reset_index()
        value, label = y, f"{agg} of {y}"
    else:
        grouped = data.groupby(keys, observed=True).size().reset_index(name="rows")
        value, label = "rows", "row count"

    if kind == "line":
        figure = px.line(grouped, x=x, y=value, color=color, color_discrete_sequence=PALETTE)
        figure.update_traces(line_width=2)
    else:
        if not pd.api.types.is_datetime64_any_dtype(grouped[x]):
            order = grouped.groupby(x, observed=True)[value].sum().nlargest(15).index
            grouped = grouped[grouped[x].isin(order)].sort_values(value, ascending=False)
        figure = px.bar(grouped, x=x, y=value, color=color, barmode="group", color_discrete_sequence=PALETTE)
    return style(figure, f"{label.capitalize()} by {x}")


def correlation_heatmap(df: pd.DataFrame, columns: list[str]) -> go.Figure:
    matrix = df[columns].corr().round(2)
    figure = go.Figure(go.Heatmap(
        z=matrix.values, x=columns, y=columns, zmin=-1, zmax=1, colorscale=DIVERGING,
        text=matrix.values, texttemplate="%{text}" if len(columns) <= 10 else None, xgap=2, ygap=2,
    ))
    return style(figure, "Correlation between numeric columns")


def missing_chart(df: pd.DataFrame) -> go.Figure | None:
    missing = (df.isna().mean() * 100).round(1)
    missing = missing[missing > 0].sort_values(ascending=False).head(20)
    if missing.empty:
        return None
    figure = px.bar(x=missing.index, y=missing.values, labels={"x": "column", "y": "% missing"},
                    color_discrete_sequence=PALETTE)
    return style(figure, "Missing values by column (before cleaning)")


def importance_chart(importance: list[dict]) -> go.Figure:
    top = importance[:12][::-1]
    figure = go.Figure(go.Bar(x=[i["importance"] for i in top], y=[i["feature"] for i in top],
                              orientation="h", marker_color=PALETTE[0]))
    return style(figure, "What the model relies on (permutation importance)")


def confusion_chart(matrix: list[list[int]], labels: list[str]) -> go.Figure:
    figure = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, colorscale=SEQUENTIAL,
                                  text=matrix, texttemplate="%{text}", xgap=2, ygap=2))
    figure.update_xaxes(title="Predicted", type="category")
    figure.update_yaxes(title="Actual", type="category", autorange="reversed")
    return style(figure, "Confusion matrix (held-out rows)")


def actual_vs_predicted(actual: list[float], predicted: list[float]) -> go.Figure:
    figure = go.Figure(go.Scatter(x=actual, y=predicted, mode="markers", name="rows",
                                  marker=dict(color=PALETTE[0], opacity=0.6, size=8)))
    low, high = min(actual + predicted), max(actual + predicted)
    figure.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="perfect",
                                line=dict(color="#666666", dash="dash", width=2)))
    figure.update_xaxes(title="Actual")
    figure.update_yaxes(title="Predicted")
    return style(figure, "Actual against predicted (held-out rows)")


def auto_charts(df: pd.DataFrame, kinds: dict, target: str | None = None) -> list[go.Figure]:
    """Pick a useful set of charts from the column types."""
    kinds = {c: k for c, k in kinds.items() if c in df}
    numeric = [c for c, k in kinds.items() if k == p.NUMERIC]
    categorical = [c for c, k in kinds.items() if k in (p.CATEGORICAL, p.BOOLEAN)]
    dates = [c for c, k in kinds.items()
             if k == p.DATETIME and pd.api.types.is_datetime64_any_dtype(df[c])]
    charts: list[go.Figure] = []

    if target and target in df:
        if kinds.get(target) in (p.CATEGORICAL, p.BOOLEAN):
            charts.append(build_chart(df, "histogram", target))
            charts += [build_chart(df, "box", target, column) for column in numeric[:3]]
        elif target in numeric:
            charts += [build_chart(df, "bar", column, target) for column in categorical[:3]]

    if dates:
        measures = [target] if target in numeric else numeric[:2]
        charts += [build_chart(df, "line", dates[0], m, agg="mean") for m in measures]
    if len(numeric) > 1:
        charts.append(correlation_heatmap(df, numeric[:15]))
    charts += [build_chart(df, "histogram", c) for c in numeric[:4]]
    charts += [build_chart(df, "bar", c, agg="count") for c in categorical[:4] if c != target]
    return charts

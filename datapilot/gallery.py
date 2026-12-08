"""A catalogue of chart types. Each one declares the columns it needs and how to draw itself.

Roles: x, y, z, size, color (optional split), path (several categories), numbers (several numeric columns).
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import profiling as p
from .viz import AGGREGATIONS, DIVERGING, PALETTE, SEQUENTIAL, style

MAX_POINTS = 4000
TOP = 15
SEQ = {"color_discrete_sequence": PALETTE}
# What each role accepts: "category", "number", "date" or "any".


@dataclass
class Chart:
    group: str
    needs: dict          # role -> what it accepts; a trailing "?" marks it optional
    draw: Callable
    hint: str
    summary: bool = False  # whether the sum/mean/... choice applies


CHARTS: dict[str, Chart] = {}


def chart(name: str, group: str, needs: dict, hint: str, summary: bool = False):
    def register(function):
        CHARTS[name] = Chart(group, needs, function, hint, summary)
        return function
    return register


# --- helpers ------------------------------------------------------------------------------------
def _number(df, column):
    values = p.to_numeric(df[column])
    if values.notna().sum() == 0:
        raise ValueError(f"'{column}' has no numbers.")
    return values


def _date(df, column):
    values = p.to_datetime(df[column])
    if values.notna().sum() == 0:
        raise ValueError(f"'{column}' has no dates.")
    return values


def _top(series: pd.Series, keep: int = TOP) -> pd.Series:
    text = series.astype("string").fillna("(missing)")
    return text.where(text.isin(text.value_counts().head(keep).index), "Other")


def _sample(df: pd.DataFrame) -> pd.DataFrame:
    return df.sample(MAX_POINTS, random_state=42) if len(df) > MAX_POINTS else df


def _grouped(df, keys: list[str], y: str | None, agg: str, keep: int = TOP) -> tuple[pd.DataFrame, str]:
    """One row per combination of categories, with the chosen summary in column 'value'."""
    if agg not in AGGREGATIONS:
        raise ValueError(f"Unknown summary '{agg}'.")
    data = pd.DataFrame({k: _top(df[k], keep) for k in keys})
    if y and agg != "count":
        data["_y"] = _number(df, y)
        out = data.groupby(keys, observed=True)["_y"].agg(agg).reset_index(name="value")
        label = f"{agg} of {y}"
    else:
        out = data.groupby(keys, observed=True).size().reset_index(name="value")
        label = "row count"
    return out.sort_values("value", ascending=False, kind="stable"), label


def _positive(out: pd.DataFrame) -> pd.DataFrame:
    out = out[out["value"] > 0]
    if out.empty:
        raise ValueError("This chart needs values above zero.")
    return out


def _periods(df, x: str, y: str | None, agg: str, color: str | None = None):
    """Summaries per day, week or month depending on how long the data runs."""
    data = pd.DataFrame({x: _date(df, x)})
    span = (data[x].max() - data[x].min()).days
    frequency = "MS" if span > 180 else "W" if span > 45 else "D"
    keys = [pd.Grouper(key=x, freq=frequency)]
    if color:
        data[color] = _top(df[color], 6)
        keys.append(color)
    if y and agg != "count":
        data["_y"] = _number(df, y)
        out = data.dropna(subset=[x]).groupby(keys, observed=True)["_y"].agg(agg).reset_index(name="value")
        return out, f"{agg} of {y}"
    return data.dropna(subset=[x]).groupby(keys, observed=True).size().reset_index(name="value"), "row count"


def _bars(df, x, y, color, agg, **options):
    keys = [x] + ([color] if color and color != x else [])
    out, label = _grouped(df, keys, y, agg)
    return out, label, (color if len(keys) > 1 else None)


# --- comparison ---------------------------------------------------------------------------------
@chart("Column", "Comparison", {"x": "category", "y": "number?"}, "Compare a value between categories.", True)
def column(df, x, y=None, agg="mean", **_):
    out, label, _c = _bars(df, x, y, None, agg)
    return style(px.bar(out, x=x, y="value", labels={"value": label}, **SEQ), f"{label} by {x}")


@chart("Horizontal bar", "Comparison", {"x": "category", "y": "number?"}, "Best for long category names.", True)
def horizontal_bar(df, x, y=None, agg="mean", **_):
    out, label, _c = _bars(df, x, y, None, agg)
    figure = px.bar(out[::-1], x="value", y=x, orientation="h", labels={"value": label}, **SEQ)
    return style(figure, f"{label} by {x}")


def _split_bar(df, x, color, y, agg, mode, title):
    out, label, split = _bars(df, x, y, color, agg)
    figure = px.bar(out, x=x, y="value", color=split, barmode=mode, labels={"value": label}, **SEQ)
    return figure, label, style(figure, title.format(label=label, x=x))


@chart("Grouped column", "Comparison", {"x": "category", "color": "category", "y": "number?"},
       "Categories side by side, split by a second one.", True)
def grouped_column(df, x, color, y=None, agg="mean", **_):
    return _split_bar(df, x, color, y, agg, "group", "{label} by {x}")[2]


@chart("Stacked column", "Comparison", {"x": "category", "color": "category", "y": "number?"},
       "Totals and what they are made of.", True)
def stacked_column(df, x, color, y=None, agg="sum", **_):
    return _split_bar(df, x, color, y, agg, "relative", "{label} by {x}")[2]


@chart("100% stacked column", "Comparison", {"x": "category", "color": "category"},
       "Compare shares when group sizes differ.")
def percent_column(df, x, color, **_):
    out, _label, split = _bars(df, x, None, color, "count")
    out["share"] = out["value"] / out.groupby(x)["value"].transform("sum") * 100
    return style(px.bar(out, x=x, y="share", color=split, labels={"share": "% of rows"}, **SEQ),
                 f"Share within each {x}")


@chart("Lollipop", "Comparison", {"x": "category", "y": "number?"}, "A lighter bar chart.", True)
def lollipop(df, x, y=None, agg="mean", **_):
    out, label, _c = _bars(df, x, y, None, agg)
    stems_x, stems_y = [], []
    for name, value in zip(out[x], out["value"]):
        stems_x += [name, name, None]
        stems_y += [0, value, None]
    figure = go.Figure([go.Scatter(x=stems_x, y=stems_y, mode="lines", line=dict(color=PALETTE[0], width=2)),
                        go.Scatter(x=out[x], y=out["value"], mode="markers",
                                   marker=dict(color=PALETTE[0], size=13))])
    figure.update_layout(showlegend=False)
    return style(figure, f"{label} by {x}")


@chart("Dot plot", "Comparison", {"x": "category", "y": "number?"}, "Precise comparison of values.", True)
def dot_plot(df, x, y=None, agg="mean", **_):
    out, label, _c = _bars(df, x, y, None, agg)
    figure = px.scatter(out[::-1], x="value", y=x, labels={"value": label}, **SEQ)
    figure.update_traces(marker_size=13)
    return style(figure, f"{label} by {x}")


@chart("Radar", "Comparison", {"x": "category", "y": "number?"}, "A profile across a few categories.", True)
def radar(df, x, y=None, agg="mean", **_):
    out, label = _grouped(df, [x], y, agg, 8)
    figure = px.line_polar(out, r="value", theta=x, line_close=True, **SEQ)
    figure.update_traces(fill="toself")
    return style(figure, f"{label} by {x}")


@chart("Polar bar", "Comparison", {"x": "category", "y": "number?"}, "Bars around a circle.", True)
def polar_bar(df, x, y=None, agg="mean", **_):
    out, label = _grouped(df, [x], y, agg, 12)
    return style(px.bar_polar(out, r="value", theta=x, **SEQ), f"{label} by {x}")


# --- distribution -------------------------------------------------------------------------------
@chart("Histogram", "Distribution", {"x": "number", "color": "category?"}, "How values are spread.")
def histogram(df, x, color=None, **_):
    data = pd.DataFrame({x: _number(df, x)})
    if color and color != x:
        data[color] = _top(df[color], 6)
    return style(px.histogram(data, x=x, color=color if color != x else None, nbins=40, **SEQ),
                 f"Distribution of {x}")


def _spread(maker, df, y, x, title, **options):
    data = pd.DataFrame({y: _number(df, y)})
    if x and x != y:
        data[x] = _top(df[x], 8)
    figure = maker(_sample(data), y=y, x=x if x != y else None, **options, **SEQ)
    return style(figure, f"{title} of {y}" + (f" by {x}" if x and x != y else ""))


@chart("Box", "Distribution", {"y": "number", "x": "category?"}, "Median, quartiles and outliers.")
def box(df, y, x=None, **_):
    return _spread(px.box, df, y, x, "Box plot")


@chart("Violin", "Distribution", {"y": "number", "x": "category?"}, "The full shape of each group.")
def violin(df, y, x=None, **_):
    return _spread(px.violin, df, y, x, "Violin plot", box=True)


@chart("Strip", "Distribution", {"y": "number", "x": "category?"}, "Every single point.")
def strip(df, y, x=None, **_):
    return _spread(px.strip, df, y, x, "Strip plot")


@chart("Cumulative (ECDF)", "Distribution", {"x": "number", "color": "category?"},
       "What share of rows falls below each value.")
def ecdf(df, x, color=None, **_):
    data = pd.DataFrame({x: _number(df, x)})
    if color and color != x:
        data[color] = _top(df[color], 6)
    return style(px.ecdf(data, x=x, color=color if color != x else None, **SEQ), f"Cumulative share of {x}")


@chart("Density curve", "Distribution", {"x": "number"}, "A smoothed histogram.")
def density_curve(df, x, **_):
    values = _sample(pd.DataFrame({x: _number(df, x)}).dropna())[x].to_numpy(dtype=float)
    if len(values) < 3 or values.std() == 0:
        raise ValueError(f"'{x}' needs at least three different values.")
    width = 1.06 * values.std() * len(values) ** -0.2
    grid = np.linspace(values.min() - 2 * width, values.max() + 2 * width, 200)
    density = np.exp(-0.5 * ((grid[:, None] - values) / width) ** 2).sum(axis=1)
    density /= len(values) * width * np.sqrt(2 * np.pi)
    figure = go.Figure(go.Scatter(x=grid, y=density, fill="tozeroy", line=dict(color=PALETTE[0], width=2)))
    figure.update_xaxes(title=x)
    figure.update_yaxes(title="density")
    return style(figure, f"Density of {x}")


def _two_numbers(df, x, y):
    return _sample(pd.DataFrame({"x": _number(df, x), "y": _number(df, y)}).dropna())


@chart("2D histogram", "Distribution", {"x": "number", "y": "number"}, "Where two values cluster.")
def histogram_2d(df, x, y, **_):
    figure = px.density_heatmap(_two_numbers(df, x, y), x="x", y="y", labels={"x": x, "y": y},
                                color_continuous_scale=SEQUENTIAL)
    return style(figure, f"{y} and {x}")


@chart("Contour", "Distribution", {"x": "number", "y": "number"}, "Density as contour lines.")
def contour(df, x, y, **_):
    figure = px.density_contour(_two_numbers(df, x, y), x="x", y="y", labels={"x": x, "y": y}, **SEQ)
    return style(figure, f"Contours of {y} and {x}")


# --- relationship -------------------------------------------------------------------------------
@chart("Scatter", "Relationship", {"x": "number", "y": "number", "color": "category?"},
       "Does one value move with another?")
def scatter(df, x, y, color=None, **_):
    data = pd.DataFrame({"x": _number(df, x), "y": _number(df, y)})
    if color:
        data[color] = _top(df[color], 2)
    figure = px.scatter(_sample(data), x="x", y="y", color=color, opacity=0.6, labels={"x": x, "y": y}, **SEQ)
    return style(figure, f"{y} against {x}")


@chart("Scatter with trend line", "Relationship", {"x": "number", "y": "number"}, "The straight-line trend.")
def trend(df, x, y, **_):
    data = _two_numbers(df, x, y)
    if data["x"].nunique() < 2:
        raise ValueError(f"'{x}' needs at least two different values.")
    slope, start = np.polyfit(data["x"], data["y"], 1)
    ends = np.array([data["x"].min(), data["x"].max()])
    figure = go.Figure([
        go.Scatter(x=data["x"], y=data["y"], mode="markers", name="rows",
                   marker=dict(color=PALETTE[0], opacity=0.5)),
        go.Scatter(x=ends, y=slope * ends + start, mode="lines", name="trend",
                   line=dict(color=PALETTE[1], width=3))])
    figure.update_xaxes(title=x)
    figure.update_yaxes(title=y)
    return style(figure, f"Trend of {y} against {x}")


@chart("Bubble", "Relationship", {"x": "number", "y": "number", "size": "number", "color": "category?"},
       "Three values at once.")
def bubble(df, x, y, size, color=None, **_):
    data = pd.DataFrame({"x": _number(df, x), "y": _number(df, y), "size": _number(df, size).clip(lower=0)})
    if color:
        data[color] = _top(df[color], 2)
    figure = px.scatter(_sample(data.dropna()), x="x", y="y", size="size", color=color, opacity=0.6,
                        labels={"x": x, "y": y, "size": size}, **SEQ)
    return style(figure, f"{y} against {x}, sized by {size}")


def _numbers(df, numbers, least=2, most=6):
    if not numbers or len(numbers) < least:
        raise ValueError(f"Choose at least {least} numeric columns.")
    return _sample(pd.DataFrame({c: _number(df, c) for c in numbers[:most]}).dropna())


@chart("Scatter matrix", "Relationship", {"numbers": "number"}, "Every pair of numbers.")
def matrix(df, numbers, **_):
    data = _numbers(df, numbers, most=4)
    figure = px.scatter_matrix(data, opacity=0.5, **SEQ)
    figure.update_traces(diagonal_visible=False, marker_size=4)
    return style(figure, "Scatter matrix").update_layout(height=620)


@chart("Correlation heatmap", "Relationship", {"numbers": "number"}, "Which numbers move together.")
def correlation(df, numbers, **_):
    table = _numbers(df, numbers, most=15).corr().round(2)
    figure = go.Figure(go.Heatmap(z=table.values, x=table.columns, y=table.columns, zmin=-1, zmax=1,
                                  colorscale=DIVERGING, text=table.values, texttemplate="%{text}",
                                  xgap=2, ygap=2))
    return style(figure, "Correlation")


@chart("Parallel coordinates", "Relationship", {"numbers": "number"}, "Follow rows across many numbers.")
def parallel_coordinates(df, numbers, **_):
    data = _numbers(df, numbers, most=8)
    figure = go.Figure(go.Parcoords(line=dict(color=PALETTE[0]),
                                    dimensions=[dict(label=c, values=data[c]) for c in data]))
    return style(figure, "Parallel coordinates").update_layout(margin=dict(l=80, r=80, t=90, b=40))


@chart("Parallel categories", "Relationship", {"path": "category"}, "How categories combine.")
def parallel_categories(df, path, **_):
    if len(path or []) < 2:
        raise ValueError("Choose at least two category columns.")
    data = _sample(pd.DataFrame({c: _top(df[c], 6) for c in path[:4]}))
    return style(go.Figure(go.Parcats(dimensions=[dict(label=c, values=data[c]) for c in data],
                                      line=dict(color=PALETTE[0]))), "Parallel categories")


@chart("3D scatter", "Relationship", {"x": "number", "y": "number", "z": "number", "color": "category?"},
       "Rotate three values in space.")
def scatter_3d(df, x, y, z, color=None, **_):
    data = pd.DataFrame({"x": _number(df, x), "y": _number(df, y), "z": _number(df, z)})
    if color:
        data[color] = _top(df[color], 2)
    figure = px.scatter_3d(_sample(data.dropna()), x="x", y="y", z="z", color=color, opacity=0.6,
                           labels={"x": x, "y": y, "z": z}, **SEQ)
    figure.update_traces(marker_size=3)
    return style(figure, f"{x}, {y} and {z}").update_layout(height=560)


def _pivot(df, x, color, y, agg):
    if x == color:
        raise ValueError("Choose two different category columns.")
    out, label = _grouped(df, [x, color], y, agg, 12)
    return out.pivot(index=color, columns=x, values="value"), label


@chart("Heatmap (two categories)", "Relationship", {"x": "category", "color": "category", "y": "number?"},
       "A coloured cross-table.", True)
def pivot_heatmap(df, x, color, y=None, agg="mean", **_):
    table, label = _pivot(df, x, color, y, agg)
    figure = go.Figure(go.Heatmap(z=table.values, x=list(table.columns), y=list(table.index),
                                  colorscale=SEQUENTIAL, text=table.round(2).values, texttemplate="%{text}",
                                  xgap=2, ygap=2))
    return style(figure, f"{label} by {x} and {color}")


@chart("3D surface", "Relationship", {"x": "category", "color": "category", "y": "number?"},
       "A cross-table as a landscape.", True)
def surface(df, x, color, y=None, agg="mean", **_):
    table, label = _pivot(df, x, color, y, agg)
    figure = go.Figure(go.Surface(z=table.fillna(0).values, x=list(table.columns), y=list(table.index),
                                  colorscale=SEQUENTIAL))
    return style(figure, f"{label} by {x} and {color}").update_layout(height=560)


# --- over time ----------------------------------------------------------------------------------
@chart("Line", "Over time", {"x": "date", "y": "number?", "color": "category?"}, "Change over time.", True)
def line(df, x, y=None, color=None, agg="mean", **_):
    out, label = _periods(df, x, y, agg, color)
    figure = px.line(out, x=x, y="value", color=color, labels={"value": label}, **SEQ)
    return style(figure, f"{label} over time")


@chart("Step line", "Over time", {"x": "date", "y": "number?"}, "Values that change in jumps.", True)
def step_line(df, x, y=None, agg="mean", **_):
    out, label = _periods(df, x, y, agg)
    figure = px.line(out, x=x, y="value", line_shape="hv", labels={"value": label}, **SEQ)
    return style(figure, f"{label} over time")


@chart("Area", "Over time", {"x": "date", "y": "number?"}, "A line with its volume filled.", True)
def area(df, x, y=None, agg="sum", **_):
    out, label = _periods(df, x, y, agg)
    return style(px.area(out, x=x, y="value", labels={"value": label}, **SEQ), f"{label} over time")


@chart("Stacked area", "Over time", {"x": "date", "color": "category", "y": "number?"},
       "How the mix changes over time.", True)
def stacked_area(df, x, color, y=None, agg="sum", **_):
    out, label = _periods(df, x, y, agg, color)
    return style(px.area(out, x=x, y="value", color=color, labels={"value": label}, **SEQ), f"{label} over time")


@chart("Candlestick", "Over time", {"x": "date", "y": "number"}, "First, highest, lowest and last per period.")
def candlestick(df, x, y, **_):
    data = pd.DataFrame({"d": _date(df, x), "v": _number(df, y)}).dropna().sort_values("d")
    span = (data["d"].max() - data["d"].min()).days
    parts = data.set_index("d")["v"].resample("MS" if span > 180 else "W").ohlc().dropna()
    figure = go.Figure(go.Candlestick(x=parts.index, open=parts["open"], high=parts["high"], low=parts["low"],
                                      close=parts["close"]))
    return style(figure, f"{y}: open, high, low, close").update_layout(xaxis_rangeslider_visible=False)


@chart("Calendar heatmap", "Over time", {"x": "date", "y": "number?"}, "Busy weekdays and months.", True)
def calendar(df, x, y=None, agg="count", **_):
    dates = _date(df, x)
    data = pd.DataFrame({"day": dates.dt.day_name(), "month": dates.dt.strftime("%Y-%m")})
    if y and agg != "count":
        data["v"] = _number(df, y)
        table, label = data.pivot_table(index="day", columns="month", values="v", aggfunc=agg), f"{agg} of {y}"
    else:
        table, label = pd.crosstab(data["day"], data["month"]), "row count"
    week = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    table = table.reindex([d for d in week if d in table.index])
    figure = go.Figure(go.Heatmap(z=table.values, x=list(table.columns), y=list(table.index),
                                  colorscale=SEQUENTIAL, xgap=2, ygap=2))
    figure.update_xaxes(type="category")
    figure.update_yaxes(autorange="reversed")
    return style(figure, f"{label} by weekday and month")


@chart("Animated bar", "Over time", {"x": "category", "date": "date", "y": "number?"},
       "Press play to watch the years pass.", True)
def animated_bar(df, x, date, y=None, agg="count", **_):
    dates = _date(df, date)
    monthly = dates.dt.year.nunique() < 3
    data = pd.DataFrame({x: _top(df[x], 10), "period": dates.dt.strftime("%Y-%m" if monthly else "%Y")})
    keys = ["period", x]
    if y and agg != "count":
        data["v"] = _number(df, y)
        out = data.dropna().groupby(keys)["v"].agg(agg).reset_index(name="value")
    else:
        out = data.dropna().groupby(keys).size().reset_index(name="value")
    figure = px.bar(out.sort_values("period"), x=x, y="value", animation_frame="period",
                    range_y=[min(0, out["value"].min()), out["value"].max() * 1.1], **SEQ)
    return style(figure, f"{x} through time").update_layout(height=480)


# --- part of a whole ----------------------------------------------------------------------------
def _slices(df, x, y, agg, keep=7):
    out, label = _grouped(df, [x], y, agg, keep)
    return _positive(out), label


@chart("Pie", "Part of a whole", {"x": "category", "y": "number?"}, "Shares of a few categories.", True)
def pie(df, x, y=None, agg="count", **_):
    out, label = _slices(df, x, y, agg)
    return style(px.pie(out, names=x, values="value", **SEQ), f"{label} by {x}")


@chart("Donut", "Part of a whole", {"x": "category", "y": "number?"}, "A pie with a hole.", True)
def donut(df, x, y=None, agg="count", **_):
    out, label = _slices(df, x, y, agg)
    return style(px.pie(out, names=x, values="value", hole=0.55, **SEQ), f"{label} by {x}")


def _hierarchy(maker, df, path, y, agg, title):
    if not path:
        raise ValueError("Choose at least one category column.")
    out, label = _grouped(df, list(path[:3]), y, agg, 10)
    return style(maker(_positive(out), path=list(path[:3]), values="value", **SEQ), f"{title}: {label}")


@chart("Treemap", "Part of a whole", {"path": "category", "y": "number?"}, "Nested rectangles by size.", True)
def treemap(df, path, y=None, agg="count", **_):
    return _hierarchy(px.treemap, df, path, y, agg, "Treemap")


@chart("Sunburst", "Part of a whole", {"path": "category", "y": "number?"}, "Nested rings.", True)
def sunburst(df, path, y=None, agg="count", **_):
    return _hierarchy(px.sunburst, df, path, y, agg, "Sunburst")


@chart("Icicle", "Part of a whole", {"path": "category", "y": "number?"}, "A hierarchy in columns.", True)
def icicle(df, path, y=None, agg="count", **_):
    return _hierarchy(px.icicle, df, path, y, agg, "Icicle")


@chart("Funnel", "Part of a whole", {"x": "category", "y": "number?"}, "Stages that shrink.", True)
def funnel(df, x, y=None, agg="count", **_):
    out, label = _slices(df, x, y, agg, 10)
    return style(px.funnel(out, y=x, x="value", labels={"value": label}, **SEQ), f"{label} by {x}")


@chart("Waterfall", "Part of a whole", {"x": "category", "y": "number?"}, "How parts add up to the total.", True)
def waterfall(df, x, y=None, agg="count", **_):
    if agg not in ("sum", "count"):
        agg = "sum" if y else "count"  # only totals add up
    out, label = _grouped(df, [x], y, agg, 10)
    figure = go.Figure(go.Waterfall(x=[*out[x], "Total"], y=[*out["value"], 0],
                                    measure=["relative"] * len(out) + ["total"]))
    return style(figure, f"{label} by {x}")


# --- flow, indicators and maps ------------------------------------------------------------------
@chart("Sankey flow", "Flow and indicators", {"path": "category"}, "Flows from one category to the next.")
def sankey(df, path, **_):
    if len(path or []) < 2:
        raise ValueError("Choose at least two category columns.")
    labels, index, source, target, value = [], {}, [], [], []
    for left, right in zip(path[:3], path[1:3]):
        pairs = pd.DataFrame({"a": _top(df[left], 8), "b": _top(df[right], 8)}).value_counts()
        for (a, b), count in pairs.items():
            for key, text in (((left, a), a), ((right, b), b)):
                if key not in index:
                    index[key] = len(labels)
                    labels.append(f"{key[0]}: {text}")
            source.append(index[(left, a)])
            target.append(index[(right, b)])
            value.append(int(count))
    figure = go.Figure(go.Sankey(node=dict(label=labels, color=PALETTE[0], pad=14),
                                 link=dict(source=source, target=target, value=value)))
    return style(figure, "Flow between categories").update_layout(height=520)


def _single(df, y, agg):
    values = _number(df, y).dropna()
    return float(len(values) if agg == "count" else values.agg(agg)), values


@chart("KPI number", "Flow and indicators", {"y": "number"}, "One headline figure.", True)
def kpi(df, y, agg="mean", **_):
    value, _values = _single(df, y, agg)
    figure = go.Figure(go.Indicator(mode="number", value=value, number={"valueformat": ",.2f"}))
    return style(figure, f"{agg} of {y}")


@chart("Gauge", "Flow and indicators", {"y": "number"}, "A value on a dial.")
def gauge(df, y, **_):
    value, values = _single(df, y, "mean")
    figure = go.Figure(go.Indicator(mode="gauge+number", value=round(value, 2), gauge={
        "axis": {"range": [min(0.0, float(values.min())), float(values.max())]},
        "bar": {"color": PALETTE[0]}}))
    return style(figure, f"Average {y} against its maximum")


@chart("Data table", "Flow and indicators", {"x": "category", "y": "number?"}, "The exact numbers.", True)
def data_table(df, x, y=None, agg="mean", **_):
    out, label = _grouped(df, [x], y, agg, 20)
    figure = go.Figure(go.Table(header=dict(values=[x, label], fill_color=PALETTE[0], font_color="white"),
                                cells=dict(values=[out[x], out["value"].round(2)], fill_color="rgba(0,0,0,0)")))
    return style(figure, f"{label} by {x}")


@chart("World map", "Maps", {"x": "category", "y": "number?"},
       "Needs a column of country names in English.", True)
def world_map(df, x, y=None, agg="sum", **_):
    out, label = _grouped(df, [x], y, agg, 300)
    figure = px.choropleth(out, locations=x, locationmode="country names", color="value",
                           color_continuous_scale=SEQUENTIAL, labels={"value": label})
    return style(figure, f"{label} by country").update_layout(height=480)


@chart("Points on a map", "Maps", {"x": "number", "y": "number"},
       "X is longitude and Y is latitude.")
def point_map(df, x, y, **_):
    data = _two_numbers(df, x, y)
    data = data[data["x"].between(-180, 180) & data["y"].between(-90, 90)]
    if data.empty:
        raise ValueError("These columns are not longitude and latitude.")
    figure = px.scatter_geo(data, lon="x", lat="y", **SEQ)
    return style(figure, "Locations").update_layout(height=480)


# --- choosing columns ---------------------------------------------------------------------------
def groups() -> list[str]:
    return list(dict.fromkeys(c.group for c in CHARTS.values()))


def columns_for(df: pd.DataFrame) -> dict[str, list[str]]:
    kinds = p.detect_kinds(df)
    return {
        "number": [c for c, k in kinds.items() if k == p.NUMERIC],
        "date": [c for c, k in kinds.items() if k == p.DATETIME],
        "category": [c for c, k in kinds.items() if k in (p.CATEGORICAL, p.BOOLEAN)],
    }


def defaults(df: pd.DataFrame, name: str) -> dict:
    """A sensible column for each role, or ValueError when the data cannot feed this chart."""
    available = columns_for(df)
    used: set[str] = set()
    chosen: dict = {}
    for role, spec in CHARTS[name].needs.items():
        accepts, optional = spec.rstrip("?"), spec.endswith("?")
        pool = available[accepts]
        if role in ("numbers", "path"):
            chosen[role] = pool[:4 if role == "numbers" else 2]
            if len(chosen[role]) < 2:
                raise ValueError(f"'{name}' needs at least two {accepts} columns.")
            continue
        fresh = [c for c in pool if c not in used]
        if optional and role == "color":
            chosen[role] = None
            continue
        if not fresh:
            if optional:
                chosen[role] = None
                continue
            raise ValueError(f"'{name}' needs {'another ' if pool else 'a '}{accepts} column.")
        chosen[role] = fresh[0]
        used.add(fresh[0])
    return chosen


def default_summary(name: str) -> str:
    """Stacked and part-of-a-whole charts start on totals or counts, the rest on averages."""
    parameter = inspect.signature(CHARTS[name].draw).parameters.get("agg")
    return parameter.default if parameter else "mean"


def draw(df: pd.DataFrame, name: str, choices: dict, agg: str | None = None) -> go.Figure:
    entry = CHARTS.get(name)
    if entry is None:
        raise ValueError(f"Unknown chart: {name}")
    for role, spec in entry.needs.items():
        value = choices.get(role)
        if not value and not spec.endswith("?"):
            raise ValueError(f"Choose a column for '{role}'.")
        for column_name in value if isinstance(value, list) else [value]:
            if column_name and column_name not in df:
                raise ValueError(f"Unknown column '{column_name}'.")
    options = {k: v for k, v in choices.items() if v}
    if entry.summary and agg:
        options["agg"] = agg
    return entry.draw(df, **options)

"""Plot exactly the features the user picks: one, two, three or more."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import profiling as p, viz

NUMBER, CATEGORY, DATE = "number", "category", "date"
MAX_FEATURES = 8
MAX_LEVELS = 15
MAX_POINTS = 5_000
SUMMARISED = {"Bar of a number per group", "Heatmap of a number", "Line over time", "Area over time"}


def feature_types(df: pd.DataFrame) -> dict[str, str]:
    """Columns that can be plotted, in the order of the data."""
    types = {}
    for column, kind in p.detect_kinds(df).items():
        if kind == p.NUMERIC:
            types[column] = NUMBER
        elif kind == p.DATETIME:
            types[column] = DATE
        elif kind in (p.CATEGORICAL, p.BOOLEAN):
            types[column] = CATEGORY
    return types


def _split(df: pd.DataFrame, features: list[str]):
    types = feature_types(df)
    unknown = [f for f in features if f not in types]
    if unknown:
        raise ValueError(f"These columns cannot be plotted: {', '.join(unknown)}.")
    return tuple([f for f in features if types[f] == kind] for kind in (NUMBER, CATEGORY, DATE))


def options(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Every plot that makes sense for this combination, best first."""
    if not features:
        return []
    numbers, categories, dates = _split(df, features)
    n, c, d, total = len(numbers), len(categories), len(dates), len(features)
    plots: list[str] = []
    if total == 1:
        if n:
            return ["Histogram", "Box plot", "Violin plot", "Cumulative distribution"]
        if c:
            return ["Bar of counts", "Pie", "Donut", "Treemap"]
        return ["Line over time", "Area over time"]
    if d == 1 and n >= 1 and c <= 1 and total <= 3:
        plots += ["Line over time", "Area over time"]
    if d == 1 and n == 0 and c == 1:
        plots += ["Line over time", "Area over time"]
    if d == 0:
        if n == 2 and c <= 1:
            plots += ["Scatter", "Density heatmap", "Density contour"]
            if c:
                plots += ["Scatter in panels"]
        if n == 3 and c <= 1:
            plots += ["3D scatter", "Bubble chart"]
        if n == 1 and 1 <= c <= 2:
            plots += ["Box plot", "Violin plot", "Bar of a number per group", "Strip plot"]
            plots += ["Heatmap of a number"] if c == 2 else ["Histogram"]
        if n == 0 and c >= 2:
            plots += ["Grouped bar of counts", "Stacked bar of counts", "Heatmap of counts"] if c == 2 else []
            plots += ["Sunburst", "Treemap", "Parallel categories"]
        if n >= 1 and c >= 2:
            plots += ["Treemap", "Sunburst"]
    if n >= 3:
        plots += ["Scatter matrix", "Correlation heatmap", "Parallel coordinates"]
    if c >= 2 and "Parallel categories" not in plots:
        plots += ["Parallel categories"]
    if n == 2 and "Scatter matrix" not in plots:
        plots += ["Scatter matrix"]
    return list(dict.fromkeys(plots))


def _prepare(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    types = feature_types(df)
    data = pd.DataFrame(index=df.index)
    for column in features:
        if types[column] == NUMBER:
            data[column] = p.to_numeric(df[column])
        elif types[column] == DATE:
            data[column] = p.to_datetime(df[column])
        else:
            text = df[column].map(lambda v: None if pd.isna(v) else str(v))
            common = text.value_counts().index[:MAX_LEVELS]
            data[column] = text.where(text.isin(common) | text.isna(), "Other")
    data = data.dropna()
    if data.empty:
        raise ValueError("No rows have a value in all of these columns.")
    return data


def _over_time(data, date, number, split, agg, area):
    span = (data[date].max() - data[date].min()).days
    unit = "D" if span <= 90 else "W" if span <= 730 else "M"
    data = data.assign(**{date: data[date].dt.to_period(unit).dt.start_time})
    grouped = data.groupby([date] + ([split] if split else []), observed=True)
    if number:
        table = grouped[number].agg(agg).reset_index()
        value = number
    else:
        table = grouped.size().reset_index(name="rows")
        value = "rows"
    draw = px.area if area else px.line
    return draw(table, x=date, y=value, color=split, color_discrete_sequence=viz.PALETTE)


def draw(df: pd.DataFrame, features: list[str], plot: str, agg: str = "mean") -> go.Figure:
    if plot not in options(df, features):
        raise ValueError(f"'{plot}' does not suit these columns.")
    if agg not in viz.AGGREGATIONS:
        raise ValueError(f"Unknown aggregation '{agg}'.")
    numbers, categories, dates = _split(df, features)
    data = _prepare(df, features)
    points = data.sample(min(len(data), MAX_POINTS), random_state=42)
    colours = {"color_discrete_sequence": viz.PALETTE}
    first = features[0]
    group = categories[0] if categories else None
    other = categories[1] if len(categories) > 1 else None
    number = numbers[0] if numbers else None

    if plot in ("Line over time", "Area over time"):
        figure = _over_time(data, dates[0], number, group, agg, plot.startswith("Area"))
    elif plot == "Histogram":
        figure = px.histogram(data, x=number, color=group, barmode="overlay", **colours)
    elif plot in ("Box plot", "Violin plot", "Strip plot"):
        make = {"Box plot": px.box, "Violin plot": px.violin, "Strip plot": px.strip}[plot]
        figure = make(points, x=group, y=number, color=other or group, **colours)
    elif plot == "Cumulative distribution":
        figure = px.ecdf(data, x=number, **colours)
    elif plot == "Bar of counts":
        figure = px.bar(data[first].value_counts().rename_axis(first).reset_index(name="rows"),
                        x=first, y="rows", **colours)
    elif plot in ("Pie", "Donut"):
        counts = data[first].value_counts().rename_axis(first).reset_index(name="rows")
        figure = px.pie(counts, names=first, values="rows", hole=0.5 if plot == "Donut" else 0, **colours)
    elif plot in ("Treemap", "Sunburst"):
        make = px.treemap if plot == "Treemap" else px.sunburst
        if number and (data[number] >= 0).all():
            table = data.groupby(categories, observed=True)[number].sum().reset_index()
            figure = make(table, path=categories, values=number, **colours)
        else:
            table = data.groupby(categories, observed=True).size().reset_index(name="rows")
            figure = make(table, path=categories, values="rows", **colours)
    elif plot == "Bar of a number per group":
        table = data.groupby(categories, observed=True)[number].agg(agg).reset_index()
        figure = px.bar(table, x=group, y=number, color=other, barmode="group", **colours)
    elif plot == "Heatmap of a number":
        table = data.pivot_table(index=group, columns=other, values=number, aggfunc=agg)
        figure = px.imshow(table, text_auto=".3s", color_continuous_scale=viz.SEQUENTIAL, aspect="auto")
    elif plot in ("Grouped bar of counts", "Stacked bar of counts"):
        table = data.groupby(categories, observed=True).size().reset_index(name="rows")
        figure = px.bar(table, x=group, y="rows", color=other,
                        barmode="group" if plot.startswith("Grouped") else "stack", **colours)
    elif plot == "Heatmap of counts":
        figure = px.imshow(pd.crosstab(data[group], data[other]), text_auto=True,
                           color_continuous_scale=viz.SEQUENTIAL, aspect="auto")
    elif plot in ("Scatter", "Scatter in panels"):
        panels = plot.endswith("panels")
        figure = px.scatter(points, x=numbers[0], y=numbers[1], color=None if panels else group,
                            facet_col=group if panels else None, facet_col_wrap=3 if panels else 0, **colours)
    elif plot == "Density heatmap":
        figure = px.density_heatmap(data, x=numbers[0], y=numbers[1], color_continuous_scale=viz.SEQUENTIAL)
    elif plot == "Density contour":
        figure = px.density_contour(data, x=numbers[0], y=numbers[1], color=group, **colours)
    elif plot == "3D scatter":
        figure = px.scatter_3d(points, x=numbers[0], y=numbers[1], z=numbers[2], color=group, **colours)
        figure.update_traces(marker_size=3)
    elif plot == "Bubble chart":
        size = points[numbers[2]] - min(points[numbers[2]].min(), 0)
        figure = px.scatter(points.assign(_size=size), x=numbers[0], y=numbers[1], size="_size", color=group,
                            hover_data={numbers[2]: True, "_size": False}, **colours)
    elif plot == "Scatter matrix":
        figure = px.scatter_matrix(points, dimensions=numbers, color=group, **colours)
        figure.update_traces(diagonal_visible=False, marker_size=3)
    elif plot == "Correlation heatmap":
        figure = px.imshow(data[numbers].corr(), text_auto=".2f", zmin=-1, zmax=1,
                           color_continuous_scale=viz.DIVERGING, aspect="auto")
    elif plot == "Parallel coordinates":
        figure = px.parallel_coordinates(points, dimensions=numbers)
    else:  # Parallel categories
        figure = px.parallel_categories(points, dimensions=categories)

    figure = viz.style(figure, f"{plot}: {', '.join(features)}")
    figure.update_layout(height=520 if len(features) > 2 else 420)
    return figure

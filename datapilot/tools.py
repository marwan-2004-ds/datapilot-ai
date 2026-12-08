"""A fixed set of safe queries over the data.

The assistant never writes or executes code. It can only call these functions,
and every argument is validated here.
"""
from __future__ import annotations

import json

import pandas as pd

from . import profiling, viz

MAX_ROWS = 20
_OPERATORS = {
    "==": lambda s, v: s == v, "!=": lambda s, v: s != v, ">": lambda s, v: s > v,
    ">=": lambda s, v: s >= v, "<": lambda s, v: s < v, "<=": lambda s, v: s <= v,
    "contains": lambda s, v: s.astype(str).str.contains(str(v), case=False, regex=False),
}

_FILTERS = {
    "type": "array",
    "description": "Conditions that must all hold.",
    "items": {"type": "object", "properties": {
        "column": {"type": "string"}, "op": {"type": "string", "enum": list(_OPERATORS)},
        "value": {"description": "Number, string or boolean to compare with."},
    }, "required": ["column", "op", "value"]},
}


def _schema(name: str, description: str, properties: dict, required: tuple = ()) -> dict:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties, "required": list(required)}}


TOOL_DEFINITIONS = [
    _schema("describe_data", "Row count, column names, types, missing values and summary statistics.", {}),
    _schema("aggregate", "Compute a statistic, optionally per group and after filtering.", {
        "agg": {"type": "string", "enum": list(viz.AGGREGATIONS)},
        "column": {"type": "string", "description": "Numeric column. Omit when agg is count."},
        "group_by": {"type": "string"}, "filters": _FILTERS,
        "ascending": {"type": "boolean"}, "limit": {"type": "integer"},
    }, ("agg",)),
    _schema("value_counts", "Most frequent values of a column.",
            {"column": {"type": "string"}, "filters": _FILTERS}, ("column",)),
    _schema("correlations", "Correlation of one numeric column with the other numeric columns.",
            {"column": {"type": "string"}}, ("column",)),
    _schema("preview_rows", f"Show up to {MAX_ROWS} rows, optionally filtered and sorted.", {
        "filters": _FILTERS, "sort_by": {"type": "string"}, "ascending": {"type": "boolean"},
        "limit": {"type": "integer"},
    }),
    _schema("make_chart", "Draw a chart that is shown to the user.", {
        "kind": {"type": "string", "enum": list(viz.CHART_KINDS)}, "x": {"type": "string"},
        "y": {"type": "string"}, "color": {"type": "string"},
        "agg": {"type": "string", "enum": list(viz.AGGREGATIONS)},
    }, ("kind", "x")),
]


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


class DataTools:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.figures: list = []

    def run(self, name: str, arguments: dict) -> dict:
        handlers = {d["name"]: getattr(self, d["name"]) for d in TOOL_DEFINITIONS}
        if name not in handlers:
            raise ValueError(f"Unknown tool '{name}'.")
        return handlers[name](**arguments)

    def _column(self, name: str) -> pd.Series:
        if name not in self.df:
            raise ValueError(f"Unknown column '{name}'. Columns: {', '.join(self.df.columns)}")
        return self.df[name]

    def _filtered(self, filters: list | None) -> pd.DataFrame:
        mask = pd.Series(True, index=self.df.index)
        for item in filters or []:
            series, operator, value = self._column(item["column"]), item["op"], item["value"]
            if operator not in _OPERATORS:
                raise ValueError(f"Unknown operator '{operator}'.")
            if operator != "contains":
                if pd.api.types.is_datetime64_any_dtype(series):
                    value = pd.to_datetime(value)
                elif pd.api.types.is_numeric_dtype(series):
                    value = float(value)
                else:
                    series, value = series.astype(str), str(value)
            mask &= _OPERATORS[operator](series, value)
        return self.df[mask]

    def describe_data(self) -> dict:
        report = profiling.profile(self.df)
        return {"rows": report["rows"], "columns": report["columns"]}

    def aggregate(self, agg: str, column: str | None = None, group_by: str | None = None,
                  filters: list | None = None, ascending: bool = False, limit: int = MAX_ROWS) -> dict:
        if agg not in viz.AGGREGATIONS:
            raise ValueError(f"Unknown aggregation '{agg}'.")
        data = self._filtered(filters)
        if agg != "count":
            if column is None or not pd.api.types.is_numeric_dtype(self._column(column)):
                raise ValueError(f"'{agg}' needs a numeric column.")
        if group_by is None:
            value = len(data) if agg == "count" else data[column].agg(agg)
            return {"value": None if pd.isna(value) else round(float(value), 4), "rows_used": len(data)}
        self._column(group_by)
        grouped = data.groupby(group_by, observed=True)
        values = grouped.size() if agg == "count" else grouped[column].agg(agg)
        values = values.sort_values(ascending=ascending).head(max(1, min(int(limit), MAX_ROWS)))
        table = values.rename("value").reset_index()
        return {"groups": _records(table.round(4)), "rows_used": len(data)}

    def value_counts(self, column: str, filters: list | None = None) -> dict:
        self._column(column)
        counts = self._filtered(filters)[column].value_counts().head(MAX_ROWS)
        return {"counts": {str(k): int(v) for k, v in counts.items()}}

    def correlations(self, column: str) -> dict:
        if not pd.api.types.is_numeric_dtype(self._column(column)):
            raise ValueError(f"'{column}' is not numeric.")
        numeric = self.df.select_dtypes("number")
        result = numeric.corr()[column].drop(column).dropna()
        result = result.reindex(result.abs().sort_values(ascending=False).index).head(10)
        return {"correlations": {k: round(float(v), 3) for k, v in result.items()}}

    def preview_rows(self, filters: list | None = None, sort_by: str | None = None,
                     ascending: bool = True, limit: int = 5) -> dict:
        data = self._filtered(filters)
        if sort_by:
            self._column(sort_by)
            data = data.sort_values(sort_by, ascending=ascending)
        return {"matching_rows": len(data), "rows": _records(data.head(max(1, min(int(limit), MAX_ROWS))))}

    def make_chart(self, kind: str, x: str, y: str | None = None, color: str | None = None,
                   agg: str = "mean") -> dict:
        self.figures.append(viz.build_chart(self.df, kind, x, y, color, agg))
        return {"status": "The chart is now shown to the user."}

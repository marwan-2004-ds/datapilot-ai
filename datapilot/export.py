"""Hand-over files: a formatted Excel workbook, a Power BI project and one ZIP with everything."""
from __future__ import annotations

import base64
import io
import json
import re
import uuid
import zipfile
import zlib

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import decide, profiling as p, steps as story

EXCEL_ROWS = 100_000
POWERBI_ROWS = 20_000
_HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
_HEAD_FONT = Font(bold=True, color="FFFFFF")


# --- Excel ------------------------------------------------------------------------------------
def _value(value):
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.tz_localize(None).to_pydatetime() if value.tzinfo else value.to_pydatetime()
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (bool, int, float)):
        return value
    return ILLEGAL_CHARACTERS_RE.sub("", str(value))[:32_000]


def _write(sheet, row: int, values, header: bool = False) -> None:
    for column, raw in enumerate(values, 1):
        cell = sheet.cell(row=row, column=column, value=_value(raw))
        if cell.data_type == "f":  # data must never become a live formula
            cell.data_type = "s"
        if header:
            cell.fill, cell.font = _HEAD_FILL, _HEAD_FONT


def _table(sheet, frame: pd.DataFrame, top: int = 1) -> None:
    _write(sheet, top, frame.columns, header=True)
    for offset, row in enumerate(frame.itertuples(index=False, name=None), 1):
        _write(sheet, top + offset, row)
    for index, name in enumerate(frame.columns, 1):
        width = max([len(str(name))] + [len(str(v)) for v in frame.iloc[:200, index - 1]])
        letter = get_column_letter(index)
        sheet.column_dimensions[letter].width = max(sheet.column_dimensions[letter].width or 0,
                                                    min(width + 3, 45))


def _bar(sheet, title: str, first_row: int, last_row: int, anchor: str) -> None:
    chart = BarChart()
    chart.type, chart.title, chart.legend = "bar", title, None
    chart.add_data(Reference(sheet, min_col=2, min_row=first_row, max_row=last_row), titles_from_data=True)
    chart.set_categories(Reference(sheet, min_col=1, min_row=first_row + 1, max_row=last_row))
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.width, chart.height = 18, 7
    sheet.add_chart(chart, anchor)


def excel_report(result) -> bytes:
    book = Workbook()
    summary = book.active
    summary.title = "Summary"
    facts = [("Dataset", result.name), ("Rows", result.profile["rows"]),
             ("Columns", result.profile["columns_count"]), ("Quality score", result.profile["quality_score"]),
             ("Unusual rows", len(result.anomalies))]
    if result.model:
        facts += [("Predicted column", result.model.target), ("Best model", result.model.best_name)]
        facts += [(f"{k} (held-out)", v) for k, v in result.model.metrics.items()]
    _table(summary, pd.DataFrame(facts, columns=["Item", "Value"]))
    row = len(facts) + 3
    _write(summary, row, ["Key findings"], header=True)
    for finding in result.insights:
        row += 1
        _write(summary, row, [finding.replace("**", "")])
        summary.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
        summary.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="top")
        summary.row_dimensions[row].height = 32
    summary.column_dimensions["A"].width = 28
    summary.column_dimensions["B"].width = 30

    data = book.create_sheet("Clean data")
    _table(data, result.cleaned.head(EXCEL_ROWS))
    data.freeze_panes = "A2"
    data.auto_filter.ref = data.dimensions

    _table(book.create_sheet("Analysis steps"), pd.DataFrame(
        [{"step": number, "title": s["title"], "what was done": s["what"], "result": item}
         for number, s in enumerate(result.steps, 1) for item in s["found"]],
        columns=["step", "title", "what was done", "result"]))

    _table(book.create_sheet("Columns"), pd.DataFrame(result.profile["columns"]).astype(str))
    _table(book.create_sheet("Cleaning log"), pd.DataFrame({"step": result.cleaning_log}))
    _table(book.create_sheet("Changed cells"), result.changes.head(EXCEL_ROWS))

    categories = [c for c, k in p.detect_kinds(result.cleaned).items() if k in (p.CATEGORICAL, p.BOOLEAN)]
    if categories:
        sheet = book.create_sheet("Breakdowns")
        top = 1
        for column in categories[:4]:
            counts = result.cleaned[column].value_counts().head(10).rename_axis(column).reset_index(name="rows")
            _table(sheet, counts, top)
            _bar(sheet, f"Rows by {column}", top, top + len(counts), f"D{top}")
            top += max(len(counts), 14) + 3

    if result.model:
        sheet = book.create_sheet("Model")
        board = pd.DataFrame(result.model.leaderboard)
        _table(sheet, board)
        top = len(board) + 4
        importance = pd.DataFrame(result.model.importance[:12])
        _table(sheet, importance, top)
        _bar(sheet, "What drives the prediction", top, top + len(importance), f"E{top}")

    if len(result.anomalies):
        _table(book.create_sheet("Unusual rows"), result.anomalies.head(1000))

    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


# --- Power BI ---------------------------------------------------------------------------------
def _safe_name(name: str) -> str:
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", name)
    return re.sub(r"[^\w\-]+", "_", stem).strip("_")[:40] or "dataset"


def _powerbi_columns(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(name, Tabular data type, Power Query type)."""
    columns = []
    for name in frame.columns:
        series = frame[name]
        if pd.api.types.is_bool_dtype(series):
            columns.append((name, "boolean", "type logical"))
        elif pd.api.types.is_integer_dtype(series):
            columns.append((name, "int64", "Int64.Type"))
        elif pd.api.types.is_float_dtype(series):
            columns.append((name, "double", "type number"))
        elif pd.api.types.is_datetime64_any_dtype(series):
            columns.append((name, "dateTime", "type datetime"))
        else:
            columns.append((name, "string", "type text"))
    return columns


def _m_text(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def power_query(frame: pd.DataFrame) -> list[str]:
    """A self-contained query: the rows travel inside it, so there is no file path to fix."""
    columns = _powerbi_columns(frame)
    text = frame.copy()
    for name, kind, _ in columns:
        if kind == "dateTime":
            text[name] = text[name].dt.strftime("%Y-%m-%dT%H:%M:%S")
        elif kind == "string":
            text[name] = text[name].map(lambda v: None if pd.isna(v) else str(v))
    rows = json.loads(text.to_json(orient="values"))
    packer = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed = packer.compress(json.dumps(rows, ensure_ascii=False).encode("utf-8")) + packer.flush()
    blob = base64.b64encode(packed).decode("ascii")
    names = ", ".join(_m_text(n) for n, _, _ in columns)
    types = ", ".join(f"{{{_m_text(n)}, {t}}}" for n, _, t in columns)
    return [
        "let",
        f'    Packed = Binary.FromText("{blob}", BinaryEncoding.Base64),',
        "    Rows = Json.Document(Binary.Decompress(Packed, Compression.Deflate)),",
        f"    Source = Table.FromRows(Rows, {{{names}}}),",
        f'    Typed = Table.TransformColumnTypes(Source, {{{types}}}, "en-US")',
        "in",
        "    Typed",
    ]


def _measures(frame: pd.DataFrame) -> list[dict]:
    measures = [{"name": "Row count", "expression": "COUNTROWS('Data')", "formatString": "#,0"}]
    kinds = p.detect_kinds(frame)
    for name, kind, _ in _powerbi_columns(frame):
        if kind in ("int64", "double") and kinds.get(name) == p.NUMERIC:
            column = f"'Data'[{name.replace(']', ']]')}]"
            measures.append({"name": f"Total of {name}", "expression": f"SUM({column})", "formatString": "#,0.##"})
            measures.append({"name": f"Average of {name}", "expression": f"AVERAGE({column})",
                             "formatString": "#,0.##"})
    return measures[:13]


def _visual(kind: str, box: tuple, roles: dict) -> dict:
    """roles: visual role -> ("column" | "measure", name)."""
    x, y, width, height = box
    projections, select = {}, []
    for role, (what, name) in roles.items():
        reference = f"Data.{name}"
        key = "Column" if what == "column" else "Measure"
        select.append({key: {"Expression": {"SourceRef": {"Source": "d"}}, "Property": name}, "Name": reference})
        projections[role] = [{"queryRef": reference}]
    position = {"x": x, "y": y, "z": 0, "width": width, "height": height}
    config = {"name": uuid.uuid4().hex[:20], "layouts": [{"id": 0, "position": position}],
              "singleVisual": {"visualType": kind, "projections": projections,
                               "prototypeQuery": {"Version": 2, "From": [{"Name": "d", "Entity": "Data", "Type": 0}],
                                                  "Select": select}}}
    return {**position, "config": json.dumps(config, ensure_ascii=False), "filters": "[]"}


def power_bi_files(frame: pd.DataFrame, name: str) -> dict[str, str]:
    """A Power BI Project (.pbip) with data, measures and a first dashboard page."""
    title = _safe_name(name)
    data = frame.head(POWERBI_ROWS).reset_index(drop=True)
    measures = _measures(data)
    columns = [{"name": n, "dataType": t, "sourceColumn": n, "summarizeBy": "none"}
               for n, t, _ in _powerbi_columns(data)]
    query = power_query(data)
    model = {"compatibilityLevel": 1550, "model": {
        "culture": "en-US", "defaultPowerBIDataSourceVersion": "powerBI_V3",
        "tables": [{"name": "Data", "columns": columns, "measures": measures,
                    "partitions": [{"name": "Data", "mode": "import",
                                    "source": {"type": "m", "expression": query}}]}]}}

    visuals = [_visual("card", (20 + 320 * i, 20, 300, 130), {"Values": ("measure", m["name"])})
               for i, m in enumerate([m for m in measures if not m["name"].startswith("Total of ")][:4])]
    categories = [c for c, k in p.detect_kinds(data).items() if k in (p.CATEGORICAL, p.BOOLEAN)]
    for index, column in enumerate(categories[:4]):
        box = (20 + 630 * (index % 2), 170 + 270 * (index // 2), 610, 255)
        visuals.append(_visual("clusteredColumnChart", box,
                               {"Category": ("column", column), "Y": ("measure", "Row count")}))
    # Power BI Desktop refuses to load a report that does not name its base theme.
    settings = {"version": "5.43", "activeSectionIndex": 0,
                "themeCollection": {"baseTheme": {"name": "CY24SU10", "version": "5.43", "type": 2}}}
    layout = {"config": json.dumps(settings), "layoutOptimization": 0,
              "sections": [{"name": "overview", "displayName": "Overview", "displayOption": 1, "width": 1280,
                            "height": 720, "config": "{}", "filters": "[]", "visualContainers": visuals}]}

    def dump(value) -> str:
        return json.dumps(value, indent=2, ensure_ascii=False)

    theme = {"name": "DataPilot", "dataColors": ["#2563EB", "#0D9488", "#F59E0B", "#DC2626", "#7C3AED", "#475569"],
             "background": "#FFFFFF", "foreground": "#1F2937", "tableAccent": "#2563EB"}
    guide = (f"# Power BI\n\n1. Unzip, then open `{title}.pbip` in Power BI Desktop.\n"
             "   If it does not open: File > Options > Preview features > enable 'Power BI Project (.pbip)'.\n"
             "2. Press Refresh to load the data.\n3. View > Themes > Browse > theme.json (optional colours).\n\n"
             "If the project fails to open, use manual mode: Get data > Blank query > Advanced editor, "
             "paste power_query.m, then create the measures listed in measures.dax.\n"
             + (f"\nOnly the first {POWERBI_ROWS:,} rows are embedded.\n" if len(frame) > POWERBI_ROWS else ""))
    return {
        f"{title}.pbip": dump({"version": "1.0", "artifacts": [{"report": {"path": f"{title}.Report"}}],
                               "settings": {"enableAutoRecovery": True}}),
        f"{title}.Report/definition.pbir": dump({"version": "1.0", "datasetReference": {
            "byPath": {"path": f"../{title}.SemanticModel"}, "byConnection": None}}),
        f"{title}.Report/report.json": dump(layout),
        f"{title}.SemanticModel/definition.pbism": dump({"version": "1.0", "settings": {}}),
        f"{title}.SemanticModel/model.bim": dump(model),
        "power_query.m": "\n".join(query),
        "measures.dax": "\n".join(f"{m['name']} = {m['expression']}" for m in measures),
        "theme.json": dump(theme),
        "README.md": guide,
    }


# --- Everything in one file -------------------------------------------------------------------
def delivery_package(result) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("report.html", result.report_html())
        archive.writestr("report.xlsx", excel_report(result))
        archive.writestr("analysis_steps.md", story.as_text(result.steps))
        archive.writestr("cleaned.csv", result.cleaned.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("changes.csv", result.changes.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr("recipe.json", json.dumps(result.recipe, indent=2, ensure_ascii=False))
        archive.writestr("summary.json", json.dumps(result.summary(), indent=2, ensure_ascii=False))
        if result.model:
            archive.writestr("model_card.md", decide.model_card(result.model, None))
        for path, text in power_bi_files(result.cleaned, result.name).items():
            archive.writestr(f"powerbi/{path}", text)
    return buffer.getvalue()

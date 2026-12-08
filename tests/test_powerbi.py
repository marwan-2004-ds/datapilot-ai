import json

from datapilot import export, powerbi
from datapilot.sample import make_sample


def test_report_names_its_base_theme():
    # Power BI Desktop shows "Failed to load the report" without it.
    files = export.power_bi_files(make_sample().head(50), "demo.csv")
    layout = json.loads(next(v for k, v in files.items() if k.endswith("report.json")))
    assert json.loads(layout["config"])["themeCollection"]["baseTheme"]["name"]


def test_open_writes_a_new_project_and_starts_power_bi(tmp_path):
    started = []
    first = powerbi.open_project(make_sample().head(50), "demo.csv", "PBIDesktop.exe", tmp_path, started.append)
    second = powerbi.open_project(make_sample().head(50), "demo.csv", "PBIDesktop.exe", tmp_path, started.append)
    assert first.is_file() and second.is_file() and first.parent != second.parent
    assert started[0] == ["PBIDesktop.exe", str(first)]
    assert (first.parent / "demo.SemanticModel" / "model.bim").is_file()

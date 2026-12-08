import base64
import io
import json
import re
import zipfile
import zlib

import pandas as pd
import pytest
from openpyxl import load_workbook

from datapilot import discovery, export, transform
from datapilot.pipeline import run_pipeline
from datapilot.sample import make_sample


@pytest.fixture(scope="module")
def result():
    return run_pipeline(make_sample(400), "demo customers.csv")


def test_transform_steps_replay_in_order():
    df = pd.DataFrame({"city": ["cairo", "giza", "cairo"], "price": [10, 20, 30], "qty": [1, 0, 3],
                       "day": ["2025-01-01", "2025-02-01", "2025-03-01"]})
    out = transform.apply_steps(df, [
        {"op": "Calculate a column", "left": "price", "math": "/", "right": "qty", "name": "unit"},
        {"op": "Split a date", "column": "day"},
        {"op": "Filter rows", "column": "price", "compare": ">", "value": "5"},
        {"op": "Group and summarise", "by": ["city"], "values": ["price"], "how": "sum"},
    ])
    assert dict(zip(out["city"], out["sum_price"])) == {"cairo": 40, "giza": 20}
    with pytest.raises(ValueError, match="removed every row"):
        transform.apply_steps(df, [{"op": "Filter rows", "column": "price", "compare": ">", "value": "99"}])
    with pytest.raises(ValueError, match="not found"):
        transform.apply_steps(df, [{"op": "Rename a column", "column": "nope", "name": "x"}])
    ready = transform.ml_ready(df)
    assert all(pd.api.types.is_numeric_dtype(ready[c]) for c in ready)


def test_deep_network_is_trained_and_reported(result):
    deep = result.model.evaluation["deep"]
    assert len(deep["layers"]) == 4 and deep["epochs"] == len(deep["loss"]) > 1
    assert 0.5 < deep["score"] <= 1
    assert "Deep neural network" in [row["model"] for row in result.model.leaderboard]


def test_excel_has_sheets_charts_and_no_live_formulas(result):
    book = load_workbook(io.BytesIO(export.excel_report(result)))
    assert {"Summary", "Clean data", "Breakdowns", "Model"} <= set(book.sheetnames)
    assert book["Breakdowns"]._charts is not None

    attack = pd.DataFrame({"=cmd": ["=1+1", "ok"] * 20, "n": range(40)})
    book = load_workbook(io.BytesIO(export.excel_report(run_pipeline(attack, "a.csv", target=None))))
    assert not [c for sheet in book for row in sheet.iter_rows() for c in row if c.data_type == "f"]


def test_power_bi_project_carries_its_own_data(result):
    files = export.power_bi_files(result.cleaned, "demo customers.csv")
    assert "demo_customers.pbip" in files
    model = json.loads(files["demo_customers.SemanticModel/model.bim"])["model"]["tables"][0]
    assert [c["name"] for c in model["columns"]] == list(result.cleaned.columns)
    blob = re.search(r'FromText\("([^"]+)"', files["power_query.m"]).group(1)
    rows = json.loads(zlib.decompress(base64.b64decode(blob), -15))
    assert len(rows) == len(result.cleaned) and len(rows[0]) == result.cleaned.shape[1]
    page = json.loads(files["demo_customers.Report/report.json"])["sections"][0]
    assert page["visualContainers"]


def test_delivery_zip_and_saved_folder(result, tmp_path):
    names = zipfile.ZipFile(io.BytesIO(export.delivery_package(result))).namelist()
    assert {"report.html", "report.xlsx", "cleaned.csv", "model_card.md"} <= set(names)
    assert any(n.endswith(".pbip") for n in names)
    folder = result.save(tmp_path / "out")
    assert (folder / "report.xlsx").exists() and list((folder / "powerbi").glob("*.pbip"))


def test_arabic_requirement_becomes_search_words():
    assert discovery.keywords("عايز داتا عن تسرب العملاء في البنوك")[:3] == ["customer", "churn", "bank"]
    assert "housing" in discovery.keywords("I need a dataset for housing prices")


def test_search_and_load_with_fake_network():
    def fetch(url):
        if "api/datasets?" in url:
            return json.dumps([{"id": "a/churn", "cardData": {"license": "mit"}},
                               {"id": "a/secret", "gated": True}]).encode()
        if "datasets/list" in url:
            return json.dumps({"data": [{"id": 7, "name": "Bank churn"}]}).encode()
        if "api/dataset?" in url:
            return json.dumps({"data": {"data_url": "https://archive.ics.uci.edu/x.csv"}}).encode()
        if url.endswith("x.csv"):
            return b"a,b\n1,2\n"
        return json.dumps([{}, [{"country": {"value": "Egypt"}, "date": "2024", "value": 5}]]).encode()

    found, failed = discovery.search("تضخم مصر churn", fetch=fetch)
    assert not failed and found[0]["source"] == "World Bank" and found[0]["id"].startswith("EGY/")
    assert "a/secret" not in [f["id"] for f in found]
    assert discovery.load(found[0], fetch=fetch)[0]["value"].tolist() == [5]
    uci = next(f for f in found if f["source"] == "UCI")
    assert discovery.load(uci, fetch=fetch)[0].shape == (1, 2)


@pytest.mark.parametrize("url", ["http://huggingface.co/x", "https://evil.example/x",
                                 "https://huggingface.co.evil.example/x", "file:///c:/windows/win.ini"])
def test_downloads_are_limited_to_known_sources(url):
    with pytest.raises(ValueError, match="Blocked"):
        discovery._check(url)


def test_interface_transforms_and_opens_the_finder():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=300).run()
    app.sidebar.toggle[0].set_value(True).run()
    app.sidebar.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state["package"]
    next(s for s in app.selectbox if s.label == "Step").set_value("Split a date").run()
    app.selectbox(key="t-column").set_value("signup_date").run()
    next(b for b in app.button if "Add step" in b.label).click().run()
    assert not app.error and len(app.session_state["steps"]) == 1
    next(b for b in app.button if "Use as my dataset" in b.label).click().run()
    assert not app.exception and app.session_state["name"].endswith("_transformed.csv")
    app.sidebar.radio[0].set_value("🔎 Find data (chat)").run()
    assert not app.exception and app.chat_input


def test_help_button_explains_the_site():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=300).run()
    next(b for b in app.sidebar.button if "How it works" in b.label).click().run()
    assert not app.exception
    assert any("Three steps" in m.value for m in app.markdown)


def test_every_step_is_recorded_and_delivered(result, tmp_path):
    titles = [s["title"] for s in result.steps]
    assert len(titles) >= 14 and titles[0] == "Read the data" and "Explain the model" in titles
    assert all(s["what"] and s["found"] for s in result.steps)
    assert "What was done to the data" in result.report_html()
    assert "Analysis steps" in load_workbook(io.BytesIO(export.excel_report(result))).sheetnames
    assert (result.save(tmp_path / "o") / "analysis_steps.md").exists()
    bare = run_pipeline(pd.DataFrame({"city": ["a", "b"] * 30}), "c.csv", target=None)
    assert any("Skipped" in line for s in bare.steps for line in s["found"])

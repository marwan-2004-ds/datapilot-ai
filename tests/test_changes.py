import io
import zipfile

import pandas as pd
from openpyxl import load_workbook

from datapilot import cleaning, export
from datapilot.pipeline import run_pipeline


def test_every_change_points_at_the_original_row():
    raw = pd.DataFrame({"city": [" Cairo", "Giza", "Giza", None, "Giza"],
                        "price": ["10", "20", "20", "oops", None]})
    recipe = [{"op": "trim_text"}, {"op": "drop_duplicates"},
              {"op": "convert_types", "types": {"price": "numeric"}},
              {"op": "impute", "columns": {"city": "mode", "price": "median"}}]
    changes: list = []
    cleaned, _ = cleaning.apply_recipe(raw, recipe, changes)
    table = cleaning.change_table(changes)
    found = {(r.row, r.column): (r.before, r.after) for r in table.itertuples()}

    assert found[("1", "city")] == ('" Cairo"', '"Cairo"')
    assert found[("3", "(whole row)")] == ("", "removed")
    assert table.loc[table["row"] == "3", "reason"].item() == "Repeats row 2"
    assert found[("4", "price")] == ("", "15.0")  # filled after the unreadable value
    assert ("4", "city") in found and ("5", "price") in found  # numbering survives the removed row
    assert ("oops", "") in zip(table["before"], table["after"])
    assert cleaned.equals(cleaning.apply_recipe(raw, recipe)[0])


def test_no_changes_gives_an_empty_table():
    changes: list = []
    cleaning.apply_recipe(pd.DataFrame({"a": [1, 2]}), [{"op": "drop_duplicates"}], changes)
    assert list(cleaning.change_table(changes).columns) == cleaning.CHANGE_COLUMNS
    assert cleaning.change_table(changes).empty


def test_changes_are_delivered_in_the_zip_and_excel():
    raw = pd.DataFrame({"name": [" a", "b", "b", "c"] * 10, "value": [1.0, None, None, 4.0] * 10})
    result = run_pipeline(raw, "small.csv", target=None)
    assert len(result.changes)
    archive = zipfile.ZipFile(io.BytesIO(export.delivery_package(result)))
    assert len(pd.read_csv(archive.open("changes.csv"))) == len(result.changes)
    assert "Changed cells" in load_workbook(io.BytesIO(export.excel_report(result))).sheetnames

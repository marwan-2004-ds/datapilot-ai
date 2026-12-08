from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapilot import gallery, viz


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n = 300
    return pd.DataFrame({
        "day": pd.date_range("2024-01-01", periods=n, freq="3D"),
        "country": rng.choice(["Egypt", "Germany", "Jordan"], n),
        "plan": rng.choice(["basic", "pro"], n),
        "lon": rng.uniform(25, 35, n), "lat": rng.uniform(22, 31, n),
        "sales": rng.uniform(10, 500, n).round(2), "visits": rng.integers(1, 40, n),
    })


def test_library_is_large():
    assert len(gallery.CHARTS) >= 45 and len(gallery.groups()) >= 6


@pytest.mark.parametrize("name", list(gallery.CHARTS))
def test_every_chart_draws_in_light_and_dark(data, name):
    figure = gallery.draw(data, name, gallery.defaults(data, name))
    assert figure.data
    assert viz.dark(figure).to_json()


@pytest.mark.parametrize("name", list(gallery.CHARTS))
def test_every_chart_with_all_options(data, name):
    choices = gallery.defaults(data, name)
    if "color" in gallery.CHARTS[name].needs:
        choices["color"] = "plan" if choices.get("x") != "plan" else "country"
    if gallery.CHARTS[name].summary and "y" in choices:
        choices["y"] = "sales"
    assert gallery.draw(data, name, choices, "sum").data


def test_stacked_and_share_charts_do_not_start_on_averages():
    assert gallery.default_summary("Stacked column") == "sum"
    assert gallery.default_summary("Pie") == "count"
    assert gallery.default_summary("Column") == "mean"


def test_unsuitable_data_gives_a_clear_message():
    only_text = pd.DataFrame({"city": ["a", "b"] * 20})
    with pytest.raises(ValueError, match="needs"):
        gallery.defaults(only_text, "Scatter")
    with pytest.raises(ValueError):
        gallery.draw(only_text, "Pie", {"x": "missing"})


def test_interface_shows_the_library():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=300).run()
    app.sidebar.button[0].click().run()
    for name in gallery.groups():
        next(s for s in app.selectbox if s.label == "Category").set_value(name).run()
        next(t for t in app.toggle if t.key == "v-all").set_value(True).run()
        assert not app.exception, name

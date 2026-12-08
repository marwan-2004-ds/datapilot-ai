from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _flipped(app):
    return any("invert(1)" in m.value for m in app.markdown)


def test_icon_switches_between_dark_and_light_and_keeps_the_data():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.button[0].click().run()
    assert not _flipped(app)
    app.button(key="theme-toggle").click().run()
    assert not app.exception and _flipped(app)
    assert app.session_state["name"] == "demo_customers.csv"
    app.button(key="theme-toggle").click().run()
    assert not _flipped(app)

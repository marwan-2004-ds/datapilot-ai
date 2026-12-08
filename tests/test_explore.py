import itertools
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from datapilot import explore, viz
from datapilot.sample import make_sample

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def data():
    return make_sample().head(300)


def _mixes(types):
    """Up to three features of each type, in every combination of 1 to 4."""
    pools = {kind: [c for c, k in types.items() if k == kind][:3] for kind in set(types.values())}
    chosen = [c for pool in pools.values() for c in pool]
    seen = set()
    for size in range(1, 5):
        for mix in itertools.combinations(chosen, size):
            shape = tuple(sorted(types[c] for c in mix))
            if shape not in seen:
                seen.add(shape)
                yield list(mix)


def test_every_offered_plot_draws(data):
    types = explore.feature_types(data)
    assert set(types.values()) == {explore.NUMBER, explore.CATEGORY, explore.DATE}
    drawn = 0
    for mix in _mixes(types):
        for plot in explore.options(data, mix):
            figure = explore.draw(data, mix, plot)
            viz.dark(figure).to_json()
            drawn += 1
    assert drawn > 60


def test_one_two_and_three_features_have_choices(data):
    types = explore.feature_types(data)
    numbers = [c for c, k in types.items() if k == explore.NUMBER]
    assert "Histogram" in explore.options(data, numbers[:1])
    assert "Scatter" in explore.options(data, numbers[:2])
    assert "3D scatter" in explore.options(data, numbers[:3])
    assert explore.options(data, []) == []


def test_unsuitable_plot_is_refused(data):
    with pytest.raises(ValueError):
        explore.draw(data, ["churn"], "Scatter")


def test_screen_plots_chosen_features(data):
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.button[0].click().run()
    numbers = [c for c, k in explore.feature_types(data).items() if k == explore.NUMBER]
    app.multiselect(key="f-features").set_value(numbers[:2]).run()
    assert app.selectbox(key="f-plot").value == "Scatter"
    app.toggle(key="f-all").set_value(True).run()
    assert not app.exception and not app.warning

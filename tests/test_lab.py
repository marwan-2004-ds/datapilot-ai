from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from datapilot import lab
from datapilot.sample import make_sample

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def data():
    return make_sample().head(400)


@pytest.fixture(scope="module")
def numeric_target(data):
    from datapilot import profiling

    kinds = profiling.detect_kinds(data)
    return next(c for c, k in kinds.items() if k == profiling.NUMERIC and data[c].nunique() > 30)


@pytest.mark.parametrize("name", list(lab.REGRESSORS))
def test_every_regressor(data, numeric_target, name):
    run = lab.run_supervised(data, numeric_target, lab.REGRESSION, name)
    assert set(run.model.metrics) == {"r2", "mae", "rmse"}
    assert len(run.model.predict(data.head(5))) == 5


@pytest.mark.parametrize("name", list(lab.CLASSIFIERS))
def test_every_classifier(data, name):
    run = lab.run_supervised(data, "churn", lab.CLASSIFICATION, name)
    assert 0 <= run.model.metrics["accuracy"] <= 1
    assert "confidence" in run.model.predict(data.head(5))


@pytest.mark.parametrize("name", list(lab.CLUSTERERS))
def test_every_clusterer(data, name):
    run = lab.run_clusters(data, name)
    assert len(run.data) == len(run.points)
    assert sum(r["rows"] for r in run.sizes) == len(run.data)


@pytest.mark.parametrize("task", [lab.CLASSIFICATION, lab.REGRESSION])
def test_network_uses_chosen_design(data, numeric_target, task):
    target = "churn" if task == lab.CLASSIFICATION else numeric_target
    run = lab.run_network(data, target, task, [12, 6], activation="tanh", epochs=40)
    assert run.settings["hidden_layer_sizes"] == (12, 6)
    assert run.settings["activation"] == "tanh"
    assert 0 < run.network["epochs"] <= 40 and run.network["loss"]


def test_settings_and_columns_are_respected(data, numeric_target):
    inputs = [c for c in lab.usable_columns(data) if c != numeric_target][:2]
    run = lab.run_supervised(data, numeric_target, lab.REGRESSION, "Lasso regression", {"alpha": 5.0}, inputs)
    assert run.settings["alpha"] == 5.0
    assert set(run.model.features) <= set(inputs)


def test_regression_on_text_is_explained(data):
    with pytest.raises(ValueError, match="numeric"):
        lab.run_supervised(data, "churn", lab.REGRESSION, "Linear regression")


def test_screens_train_a_model_and_find_clusters():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.button[0].click().run()
    app.button(key="lab-train").click().run()
    assert not app.exception and not app.error
    app.radio(key="lab-task").set_value("Classification (predict a category)").run()
    app.button(key="lab-train").click().run()
    app.button(key="net-train").click().run()
    assert not app.exception and not app.error
    app.radio(key="lab-task").set_value("Clustering (find groups)").run()
    app.button(key="lab-cluster").click().run()
    assert not app.exception and not app.error
    assert any("groups" in s.value for s in app.subheader)

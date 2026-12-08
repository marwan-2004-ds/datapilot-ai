"""Screens for the model lab and the network designer."""
from __future__ import annotations

import io

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from . import automl, cleaning, lab, profiling, viz
from .loading import load_data

TASKS = {"Regression (predict a number)": lab.REGRESSION,
         "Classification (predict a category)": lab.CLASSIFICATION,
         "Clustering (find groups)": lab.CLUSTERING}


def _show(figure, key: str) -> None:
    st.plotly_chart(viz.dark(figure), width="stretch", key=key, theme=None)


def _line(values, title: str, x: list | None = None, x_name: str = "epoch"):
    curve = pd.DataFrame({x_name: x or range(1, len(values) + 1), "value": values})
    return viz.build_chart(curve, "line", x_name, "value", None, "mean").update_layout(title=title)


def _settings(algorithm: lab.Algorithm, prefix: str) -> dict:
    chosen = {}
    if not algorithm.settings:
        st.caption("This method has no settings to tune.")
        return chosen
    for box, item in zip(st.columns(len(algorithm.settings)), algorithm.settings):
        key = f"{prefix}-{item.key}"
        if item.options:
            chosen[item.key] = box.selectbox(item.label, item.options, key=key, help=item.help or None)
        else:
            whole = isinstance(item.default, int)
            chosen[item.key] = box.number_input(
                item.label, min_value=item.low, max_value=item.high, value=item.default, key=key,
                step=1 if whole else None, format=None if whole else "%.4f", help=item.help or None)
    return chosen


def _target_and_inputs(df: pd.DataFrame, task: str, prefix: str):
    kinds = profiling.detect_kinds(df)
    allowed = (profiling.NUMERIC,) if task == lab.REGRESSION else (
        profiling.CATEGORICAL, profiling.BOOLEAN, profiling.NUMERIC)
    targets = [c for c, k in kinds.items() if k in allowed]
    if task == lab.CLASSIFICATION:
        targets = [c for c in targets if df[c].nunique() <= 30]
    if not targets:
        st.info(f"Your data has no column that suits {task}.")
        return None, None
    suggested = automl.suggest_target(df[targets], kinds)
    left, right = st.columns([3, 1])
    target = left.selectbox("Column to predict", targets, key=f"{prefix}-target-{task}",
                            index=targets.index(suggested) if suggested in targets else 0)
    share = right.slider("Test share", 10, 40, 20, 5, key=f"{prefix}-share", format="%d%%",
                         help="Rows hidden from the model and used to score it.")
    inputs = [c for c in lab.usable_columns(df) if c != target]
    picked = st.multiselect("Input columns", inputs, default=inputs, key=f"{prefix}-inputs-{task}-{target}")
    return (target, picked), share / 100


def _remember(prefix: str, fingerprint: str, run) -> None:
    st.session_state[prefix] = (fingerprint, run)
    history = st.session_state.get("experiments")
    if not history or history[0] != fingerprint:
        history = (fingerprint, [])
    history[1].append({"model": run.model.best_name, "task": run.model.task, "target": run.model.target,
                       "test score": run.test_score, "train score": run.train_score,
                       "settings": ", ".join(f"{k}={v}" for k, v in run.settings.items())})
    st.session_state.experiments = history


def _results(prefix: str, run: lab.LabRun) -> None:
    model = run.model
    st.subheader(f"{model.best_name}: results for '{model.target}'")
    for warning in model.warnings:
        st.warning(warning)
    for tile, (metric, value) in zip(st.columns(len(model.metrics)), model.metrics.items()):
        tile.metric(metric.upper(), f"{value:,.3f}")
    line = f"Score ({model.metric_name}): {run.train_score:.3f} on training rows, {run.test_score:.3f} on hidden rows."
    if model.leaderboard:
        row = model.leaderboard[0]
        line += f" Cross-validation: {row['cv_score']:.3f} ± {row['cv_std']:.3f}."
    st.caption(line)
    if run.network:
        st.write(f"Trained for {run.network['epochs']} epochs with {run.network['weights']:,} weights.")
        left, right = st.columns(2)
        with left:
            _show(_line(run.network["loss"], "Training loss per epoch"), f"{prefix}-loss")
        with right:
            if run.network["validation"]:
                _show(_line(run.network["validation"], "Validation score per epoch"), f"{prefix}-validation")
    left, right = st.columns(2)
    with left:
        _show(viz.importance_chart(model.importance), f"{prefix}-importance")
    with right:
        if model.task == lab.CLASSIFICATION:
            _show(viz.confusion_chart(model.evaluation["confusion"], model.evaluation["labels"]), f"{prefix}-matrix")
        else:
            _show(viz.actual_vs_predicted(model.evaluation["actual"], model.evaluation["predicted"]), f"{prefix}-fit")
    if run.coefficients:
        with st.expander("Model weights (inputs are standardised first)"):
            zeros = sum(r["weight"] == 0 for r in run.coefficients)
            if zeros:
                st.caption(f"{zeros} weights are exactly zero: the model ignores those inputs.")
            st.dataframe(pd.DataFrame(run.coefficients), hide_index=True, width="stretch")
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    st.download_button("⬇️ Download this model", buffer.getvalue(), "my_model.joblib", key=f"{prefix}-download")
    new_file = st.file_uploader("Predict new rows with this model", key=f"{prefix}-new",
                                type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"])
    if new_file is not None:
        try:
            predictions = model.predict(load_data(new_file.getvalue(), new_file.name))
        except Exception as error:
            st.error(str(error))
        else:
            st.dataframe(predictions.head(200), width="stretch")
            st.download_button("⬇️ Predictions", predictions.to_csv(index=False).encode("utf-8-sig"),
                               "predictions.csv", "text/csv", key=f"{prefix}-predictions")


def _history(fingerprint: str, key: str) -> None:
    history = st.session_state.get("experiments")
    if history and history[0] == fingerprint and history[1]:
        st.subheader("My experiments")
        st.dataframe(pd.DataFrame(history[1]), hide_index=True, width="stretch", key=key)
        st.caption("Compare scores only between runs with the same task, target and test share.")


def _clustering(df: pd.DataFrame, fingerprint: str) -> None:
    name = st.selectbox("Algorithm", list(lab.CLUSTERERS), key="lab-algorithm-clustering")
    st.caption(lab.CLUSTERERS[name].about)
    settings = _settings(lab.CLUSTERERS[name], f"lab-{name}")
    inputs = lab.usable_columns(df)
    picked = st.multiselect("Input columns", inputs, default=inputs, key="lab-inputs-clustering")
    if st.button("▶️ Find clusters", type="primary", key="lab-cluster"):
        try:
            with st.spinner("Grouping the rows..."):
                st.session_state["lab-clusters"] = (fingerprint, lab.run_clusters(df, name, settings, picked))
        except Exception as error:
            st.session_state.pop("lab-clusters", None)
            st.error(str(error))
    stored = st.session_state.get("lab-clusters")
    if not stored or stored[0] != fingerprint:
        return
    run = stored[1]
    st.subheader(f"{run.algorithm}: {len(run.sizes)} groups")
    for note in run.notes:
        st.warning(note)
    if run.scores:
        a, b, c = st.columns(3)
        a.metric("Silhouette (higher is better)", run.scores["silhouette"])
        b.metric("Davies-Bouldin (lower is better)", run.scores["davies_bouldin"])
        c.metric("Calinski-Harabasz (higher is better)", f"{run.scores['calinski_harabasz']:,.0f}")
    left, right = st.columns([1, 2])
    left.dataframe(pd.DataFrame(run.sizes), hide_index=True, width="stretch")
    with right:
        _show(viz.style(px.scatter(run.points.head(5000), x="component 1", y="component 2", color="cluster",
                                   color_discrete_sequence=viz.PALETTE), "Clusters in two dimensions (PCA)"),
              "lab-points")
    st.write("**What each group looks like** (average numbers, most common categories)")
    st.dataframe(pd.DataFrame(run.profile), hide_index=True, width="stretch")
    if run.elbow:
        ks = [r["k"] for r in run.elbow]
        left, right = st.columns(2)
        with left:
            _show(_line([r["inertia"] for r in run.elbow], "Elbow method (inertia)", ks, "k"), "lab-elbow")
        with right:
            _show(_line([r["silhouette"] for r in run.elbow], "Silhouette per k", ks, "k"), "lab-silhouette")
    st.download_button("⬇️ Data with cluster labels", run.data.to_csv(index=False).encode("utf-8-sig"),
                       "clusters.csv", "text/csv", key="lab-cluster-download")


def render_ml(df: pd.DataFrame, fingerprint: str) -> None:
    """Choose a task and an algorithm, then see its results."""
    st.write("Choose what to do and which algorithm to use. No full analysis is needed first.")
    task = TASKS[st.radio("Task", list(TASKS), horizontal=True, key="lab-task")]
    if task == lab.CLUSTERING:
        _clustering(df, fingerprint)
        return
    algorithms = lab.ALGORITHMS[task]
    name = st.selectbox("Algorithm", list(algorithms), key=f"lab-algorithm-{task}")
    st.caption(algorithms[name].about)
    if task == lab.REGRESSION:
        st.caption("Logistic regression is under Classification, because it predicts categories.")
    settings = _settings(algorithms[name], f"lab-{task}-{name}")
    choice, share = _target_and_inputs(df, task, "lab")
    if choice and st.button("▶️ Train this model", type="primary", key="lab-train"):
        try:
            with st.spinner(f"Training {name}..."):
                _remember("lab-ml", fingerprint,
                          lab.run_supervised(df, choice[0], task, name, settings, choice[1], share))
        except Exception as error:
            st.session_state.pop("lab-ml", None)
            st.error(str(error))
    stored = st.session_state.get("lab-ml")
    if stored and stored[0] == fingerprint:
        _results("lab-ml", stored[1])
    _history(fingerprint, "lab-history")


def render_network(df: pd.DataFrame, fingerprint: str) -> None:
    """Design the layers and training settings of a neural network."""
    st.write("Design your own neural network, then train it.")
    tasks = {k: v for k, v in TASKS.items() if v != lab.CLUSTERING}
    task = tasks[st.radio("Task", list(tasks), horizontal=True, key="net-task")]
    count = st.slider("Hidden layers", 1, 6, 2, key="net-layers")
    layers = [box.number_input(f"Neurons in layer {i + 1}", 1, 512, max(8, 64 >> i), key=f"net-size-{i}")
              for i, box in enumerate(st.columns(count))]
    a, b, c = st.columns(3)
    activation = a.selectbox("Activation", lab.ACTIVATIONS, key="net-activation")
    optimizer = b.selectbox("Optimizer", lab.OPTIMIZERS, key="net-optimizer")
    rate = c.select_slider("Learning rate", [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1], 0.001, key="net-rate")
    a, b, c = st.columns(3)
    batch = a.select_slider("Batch size", [16, 32, 64, 128, 256], 64, key="net-batch")
    epochs = b.slider("Maximum epochs", 20, 600, 200, 20, key="net-epochs")
    alpha = c.select_slider("L2 regularisation", [0.0, 0.0001, 0.001, 0.01, 0.1, 1.0], 0.001, key="net-alpha")
    stopping = st.toggle("Early stopping", True, key="net-stopping",
                         help="Stop when a validation slice stops improving.")
    choice, share = _target_and_inputs(df, task, "net")
    if choice and st.button("▶️ Train my network", type="primary", key="net-train"):
        try:
            with st.spinner("Training the network..."):
                _remember("lab-net", fingerprint, lab.run_network(
                    df, choice[0], task, layers, activation, optimizer, rate, alpha, batch, epochs, stopping,
                    choice[1], share))
        except Exception as error:
            st.session_state.pop("lab-net", None)
            st.error(str(error))
    stored = st.session_state.get("lab-net")
    if stored and stored[0] == fingerprint:
        _results("lab-net", stored[1])
    _history(fingerprint, "net-history")

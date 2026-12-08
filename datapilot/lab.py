"""Model lab: the user picks the task, the algorithm and its settings."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, calinski_harabasz_score, confusion_matrix, davies_bouldin_score,
                             f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import automl, cleaning, profiling as p
from .automl import CLASSIFICATION, REGRESSION

CLUSTERING = "clustering"
SLOW_ROWS = 5_000  # SVM and hierarchical clustering grow with the square of the row count


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    default: object
    low: float | None = None
    high: float | None = None
    options: tuple = ()
    help: str = ""


@dataclass(frozen=True)
class Algorithm:
    about: str
    build: object                     # settings -> estimator
    settings: tuple[Setting, ...] = ()


def _int(key, label, default, low, high, help=""):
    return Setting(key, label, int(default), int(low), int(high), help=help)


def _float(key, label, default, low, high, help=""):
    return Setting(key, label, float(default), float(low), float(high), help=help)


def _choice(key, label, options, help=""):
    return Setting(key, label, options[0], options=tuple(options), help=help)


ALPHA = _float("alpha", "Alpha (penalty strength)", 0.1, 0.0001, 1000, "Bigger means a simpler model.")
DEPTH = _int("max_depth", "Maximum depth", 6, 1, 40)
TREES = _int("n_estimators", "Number of trees", 150, 10, 600)
NEIGHBOURS = _int("n_neighbors", "Neighbours (k)", 7, 1, 100)
LEARNING = _float("learning_rate", "Learning rate", 0.1, 0.001, 1.0)
ITERATIONS = _int("max_iter", "Boosting rounds", 150, 10, 600)
KERNEL = _choice("kernel", "Kernel", ("rbf", "linear", "poly", "sigmoid"))
C = _float("C", "C (less penalty when bigger)", 1.0, 0.001, 1000)
BALANCE = _choice("class_weight", "Class weights", ("equal", "balanced"), "Balanced helps rare classes.")
CLUSTERS = _int("n_clusters", "Number of clusters", 3, 2, 20)


def _weight(value):
    return "balanced" if value == "balanced" else None


REGRESSORS = {
    "Linear regression": Algorithm("A straight-line fit. Simple and easy to explain.",
                                   lambda s: LinearRegression()),
    "Lasso regression": Algorithm("Linear fit that can set weak columns to zero.",
                                  lambda s: Lasso(alpha=s["alpha"], max_iter=20_000), (ALPHA,)),
    "Ridge regression": Algorithm("Linear fit that shrinks large weights.",
                                  lambda s: Ridge(alpha=s["alpha"]), (ALPHA,)),
    "Elastic net": Algorithm("A mix of Lasso and Ridge.",
                             lambda s: ElasticNet(alpha=s["alpha"], l1_ratio=s["l1_ratio"], max_iter=20_000),
                             (ALPHA, _float("l1_ratio", "Lasso share", 0.5, 0.0, 1.0))),
    "Polynomial regression": Algorithm(
        "Curves instead of straight lines.",
        lambda s: Pipeline([("powers", PolynomialFeatures(s["degree"], include_bias=False)),
                            ("scale", StandardScaler()), ("fit", Ridge(alpha=s["alpha"]))]),
        (_int("degree", "Degree", 2, 2, 3), ALPHA)),
    "K-nearest neighbours": Algorithm("Averages the most similar rows.",
                                      lambda s: KNeighborsRegressor(s["n_neighbors"]), (NEIGHBOURS,)),
    "Decision tree": Algorithm("A set of if-then rules.",
                               lambda s: DecisionTreeRegressor(max_depth=s["max_depth"], random_state=42), (DEPTH,)),
    "Random forest": Algorithm("Many trees voting together.",
                               lambda s: RandomForestRegressor(s["n_estimators"], max_depth=s["max_depth"],
                                                               random_state=42), (TREES, DEPTH)),
    "Gradient boosting": Algorithm("Trees that fix each other's mistakes.",
                                   lambda s: HistGradientBoostingRegressor(learning_rate=s["learning_rate"],
                                                                           max_iter=s["max_iter"], random_state=42),
                                   (LEARNING, ITERATIONS)),
    "AdaBoost": Algorithm("Small trees focused on the hardest rows.",
                          lambda s: AdaBoostRegressor(n_estimators=s["n_estimators"],
                                                      learning_rate=s["learning_rate"], random_state=42),
                          (TREES, LEARNING)),
    "Support vector machine (SVR)": Algorithm(
        "Fits a margin around the values.",
        lambda s: TransformedTargetRegressor(SVR(C=s["C"], kernel=s["kernel"]), transformer=StandardScaler()),
        (C, KERNEL)),
}

CLASSIFIERS = {
    "Logistic regression": Algorithm("Despite its name, a classification method: gives a probability per class.",
                                     lambda s: LogisticRegression(C=s["C"], class_weight=_weight(s["class_weight"]),
                                                                  max_iter=3000), (C, BALANCE)),
    "K-nearest neighbours": Algorithm("Votes among the most similar rows.",
                                      lambda s: KNeighborsClassifier(s["n_neighbors"]), (NEIGHBOURS,)),
    "Naive Bayes": Algorithm("Very fast probability model.", lambda s: GaussianNB()),
    "Support vector machine (SVM)": Algorithm(
        "Finds the widest border between classes.",
        lambda s: SVC(C=s["C"], kernel=s["kernel"], class_weight=_weight(s["class_weight"]), probability=True,
                      random_state=42), (C, KERNEL, BALANCE)),
    "Decision tree": Algorithm("A set of if-then rules.",
                               lambda s: DecisionTreeClassifier(max_depth=s["max_depth"], random_state=42,
                                                                class_weight=_weight(s["class_weight"])),
                               (DEPTH, BALANCE)),
    "Random forest": Algorithm("Many trees voting together.",
                               lambda s: RandomForestClassifier(s["n_estimators"], max_depth=s["max_depth"],
                                                                class_weight=_weight(s["class_weight"]),
                                                                random_state=42), (TREES, DEPTH, BALANCE)),
    "Gradient boosting": Algorithm("Trees that fix each other's mistakes.",
                                   lambda s: HistGradientBoostingClassifier(learning_rate=s["learning_rate"],
                                                                            max_iter=s["max_iter"], random_state=42),
                                   (LEARNING, ITERATIONS)),
    "AdaBoost": Algorithm("Small trees focused on the hardest rows.",
                          lambda s: AdaBoostClassifier(n_estimators=s["n_estimators"],
                                                       learning_rate=s["learning_rate"], random_state=42),
                          (TREES, LEARNING)),
}

CLUSTERERS = {
    "K-Means": Algorithm("Splits rows around k centres.",
                         lambda s: KMeans(s["n_clusters"], n_init=10, random_state=42), (CLUSTERS,)),
    "Hierarchical": Algorithm("Merges the closest rows step by step.",
                              lambda s: AgglomerativeClustering(s["n_clusters"], linkage=s["linkage"]),
                              (CLUSTERS, _choice("linkage", "Linkage", ("ward", "average", "complete", "single")))),
    "DBSCAN": Algorithm("Finds dense areas and marks the rest as noise. No cluster count needed.",
                        lambda s: DBSCAN(eps=s["eps"], min_samples=s["min_samples"]),
                        (_float("eps", "Neighbourhood size (eps)", 1.5, 0.05, 20),
                         _int("min_samples", "Minimum rows in a group", 10, 2, 200))),
    "Gaussian mixture": Algorithm("Soft, oval-shaped clusters.",
                                  lambda s: GaussianMixture(s["n_clusters"], random_state=42), (CLUSTERS,)),
}

ALGORITHMS = {REGRESSION: REGRESSORS, CLASSIFICATION: CLASSIFIERS, CLUSTERING: CLUSTERERS}


def defaults(task: str, algorithm: str) -> dict:
    return {s.key: s.default for s in ALGORITHMS[task][algorithm].settings}


@dataclass
class LabRun:
    model: automl.ModelResult
    settings: dict
    train_score: float
    test_score: float
    coefficients: list[dict]
    network: dict | None = None


def _coefficients(pipeline: Pipeline) -> list[dict]:
    model = pipeline.named_steps["model"]
    values = getattr(model, "coef_", None)
    if values is None:
        return []
    values = np.atleast_2d(values)
    names = [n.split("__", 1)[-1] for n in pipeline.named_steps["prepare"].get_feature_names_out()]
    classes = getattr(model, "classes_", None)
    rows = []
    for row, weights in enumerate(values):
        label = None
        if classes is not None:
            label = str(classes[-1] if len(values) == 1 else classes[row])
        for name, weight in zip(names, weights):
            entry = {"input": name, "weight": round(float(weight), 4)}
            if label is not None:
                entry["class"] = label
            rows.append(entry)
    return sorted(rows, key=lambda r: -abs(r["weight"]))


def _fit(df, target, task, name, estimator, settings, columns, test_size, folds, slow) -> LabRun:
    data, X, y, features, task, notes, recipe = automl.prepare_training(df, target, None, task, columns)
    if slow and len(X) > SLOW_ROWS:
        X = X.sample(SLOW_ROWS, random_state=42)
        y = y.loc[X.index]
        notes.append(f"This method is slow on big data: used {SLOW_ROWS:,} rows.")
    stratify = y if task == CLASSIFICATION else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42,
                                                        stratify=stratify)
    classification = task == CLASSIFICATION
    scoring = "accuracy" if classification else "r2"
    pipeline = Pipeline([("prepare", automl._preprocessor(features)), ("model", estimator)])
    leaderboard = []
    if folds:
        count = min(folds, int(y_train.value_counts().min())) if classification else folds
        splitter = (StratifiedKFold if classification else KFold)(max(2, count), shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X_train, y_train, cv=splitter, scoring=scoring)
        leaderboard = [{"model": name, "cv_score": round(float(scores.mean()), 4),
                        "cv_std": round(float(scores.std()), 4)}]
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    if classification:
        classes = pipeline.classes_
        metrics = {"accuracy": accuracy_score(y_test, predicted),
                   "precision": precision_score(y_test, predicted, average="macro", zero_division=0),
                   "recall": recall_score(y_test, predicted, average="macro", zero_division=0),
                   "f1": f1_score(y_test, predicted, average="macro")}
        if len(classes) == 2:
            metrics["roc_auc"] = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
        evaluation = {"labels": [str(c) for c in classes],
                      "confusion": confusion_matrix(y_test, predicted, labels=classes).tolist()}
    else:
        metrics = {"r2": r2_score(y_test, predicted), "mae": mean_absolute_error(y_test, predicted),
                   "rmse": float(np.sqrt(mean_squared_error(y_test, predicted)))}
        evaluation = {"actual": y_test.head(1000).tolist(), "predicted": predicted[:1000].tolist()}
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    train_score = float(pipeline.score(X_train, y_train))
    test_score = metrics[scoring]
    if test_score >= 0.995:
        notes.append("Almost perfect score: one of the input columns probably already contains the answer "
                     "(for example a sign-up date when predicting months as a customer). "
                     "Remove it from the input columns and train again.")
    if train_score - test_score > 0.15:
        notes.append("Much better on training rows than on new rows: the model is overfitting. "
                     "Try a simpler setting.")

    sample = X_test.sample(min(len(X_test), 800), random_state=42)
    weighed = permutation_importance(pipeline, sample, y_test.loc[sample.index], n_repeats=3,
                                     random_state=42, scoring=scoring)
    importance = sorted(({"feature": c, "importance": round(float(v), 4)}
                         for c, v in zip(sample.columns, weighed.importances_mean)),
                        key=lambda r: -r["importance"])
    model = automl.ModelResult(
        target=target, task=task, best_name=name, metric_name=scoring, leaderboard=leaderboard,
        metrics=metrics, importance=importance, warnings=notes, features=features, recipe=recipe,
        pipeline=pipeline, reference=X.sample(min(len(X), 2000), random_state=42), evaluation=evaluation)
    return LabRun(model, settings, round(train_score, 4), round(float(test_score), 4), _coefficients(pipeline))


def run_supervised(df: pd.DataFrame, target: str, task: str, algorithm: str, settings: dict | None = None,
                   columns: list[str] | None = None, test_size: float = 0.2) -> LabRun:
    """Train the chosen regression or classification algorithm and score it on held-out rows."""
    settings = {**defaults(task, algorithm), **(settings or {})}
    estimator = ALGORITHMS[task][algorithm].build(settings)
    slow = algorithm.startswith("Support vector")
    return _fit(df, target, task, algorithm, estimator, settings, columns, test_size, 5, slow)


ACTIVATIONS = ("relu", "tanh", "logistic", "identity")
OPTIMIZERS = ("adam", "sgd")


def run_network(df: pd.DataFrame, target: str, task: str, layers: list[int], activation: str = "relu",
                optimizer: str = "adam", learning_rate: float = 0.001, alpha: float = 0.001,
                batch_size: int = 64, epochs: int = 200, early_stopping: bool = True,
                columns: list[str] | None = None, test_size: float = 0.2) -> LabRun:
    """Train a neural network with the layers and training settings the user chose."""
    layers = [int(n) for n in layers]
    if not layers or min(layers) < 1:
        raise ValueError("Add at least one hidden layer with one or more neurons.")
    params = dict(hidden_layer_sizes=tuple(layers), activation=activation, solver=optimizer,
                  learning_rate_init=float(learning_rate), alpha=float(alpha), batch_size=int(batch_size),
                  max_iter=int(epochs), early_stopping=bool(early_stopping), validation_fraction=0.15,
                  n_iter_no_change=20, random_state=42)
    if task == CLASSIFICATION:
        estimator = automl.DeepClassifier(settings=params)
    else:
        estimator = TransformedTargetRegressor(MLPRegressor(**params), transformer=StandardScaler())
    name = "Neural network (" + " → ".join(map(str, layers)) + ")"
    run = _fit(df, target, task, name, estimator, params, columns, test_size, 0, False)
    model = run.model.pipeline.named_steps["model"]
    network = model.network_ if task == CLASSIFICATION else model.regressor_
    run.network = {"epochs": int(network.n_iter_),
                   "weights": int(sum(w.size for w in network.coefs_) + sum(b.size for b in network.intercepts_)),
                   "loss": [float(v) for v in network.loss_curve_],
                   "validation": [float(v) for v in (network.validation_scores_ or [])] if early_stopping else []}
    if run.network["epochs"] >= int(epochs):
        run.model.warnings.append("Training used every epoch and may not be finished: try more epochs.")
    return run


@dataclass
class ClusterRun:
    algorithm: str
    settings: dict
    data: pd.DataFrame            # the rows used, with a "cluster" column
    sizes: list[dict]
    profile: list[dict]
    scores: dict
    points: pd.DataFrame          # two components, for plotting
    elbow: list[dict]
    notes: list[str]


def usable_columns(df: pd.DataFrame) -> list[str]:
    skip = (p.ID, p.TEXT, p.CONSTANT)
    return [c for c, k in p.detect_kinds(df).items() if k not in skip]


def run_clusters(df: pd.DataFrame, algorithm: str, settings: dict | None = None,
                 columns: list[str] | None = None) -> ClusterRun:
    """Group similar rows. No target column is needed."""
    settings = {**defaults(CLUSTERING, algorithm), **(settings or {})}
    recipe = cleaning.structural_only(cleaning.suggest_recipe(df))
    data, _ = cleaning.apply_recipe(df, recipe)
    kinds = p.detect_kinds(data)
    features = {c: k for c, k in kinds.items() if k not in (p.ID, p.TEXT, p.CONSTANT)}
    if columns is not None:
        features = {c: k for c, k in features.items() if c in columns}
    if not features:
        raise ValueError("Choose at least one usable input column.")
    if len(data) < 30:
        raise ValueError("At least 30 rows are needed for clustering.")
    notes = []
    limit = SLOW_ROWS if algorithm == "Hierarchical" else automl.MAX_TRAIN_ROWS
    if len(data) > limit:
        data = data.sample(limit, random_state=42)
        notes.append(f"Used a random sample of {limit:,} rows.")
    data = data.reset_index(drop=True)
    matrix = automl._preprocessor(features).fit_transform(automl._prepare_features(data, features))

    labels = ALGORITHMS[CLUSTERING][algorithm].build(settings).fit_predict(matrix)
    names = np.array(["noise" if label < 0 else f"Cluster {label + 1}" for label in labels])
    grouped = labels >= 0
    scores = {}
    if 1 < len(set(labels[grouped])) < grouped.sum():
        scores = {"silhouette": round(float(silhouette_score(matrix[grouped], labels[grouped],
                                                             sample_size=min(int(grouped.sum()), 5000),
                                                             random_state=42)), 3),
                  "davies_bouldin": round(float(davies_bouldin_score(matrix[grouped], labels[grouped])), 3),
                  "calinski_harabasz": round(float(calinski_harabasz_score(matrix[grouped], labels[grouped])), 1)}
    else:
        notes.append("Fewer than two clusters were found. Change the settings (for DBSCAN, try another eps).")

    data = data.assign(cluster=names)
    sizes = [{"cluster": name, "rows": int(count), "share": f"{count / len(data):.1%}"}
             for name, count in data["cluster"].value_counts().sort_index().items()]
    profile = []
    for name, part in data.groupby("cluster"):
        row = {"cluster": name}
        for column, kind in features.items():
            if kind == p.NUMERIC:
                row[column] = round(float(p.to_numeric(part[column]).mean()), 2)
            elif kind != p.DATETIME:
                common = part[column].mode()
                row[column] = str(common.iloc[0]) if len(common) else ""
        profile.append(row)

    flat = PCA(min(2, matrix.shape[1]), random_state=42).fit_transform(matrix)
    points = pd.DataFrame({"component 1": flat[:, 0],
                           "component 2": flat[:, 1] if flat.shape[1] > 1 else 0.0, "cluster": names})
    elbow = []
    if algorithm == "K-Means":
        trial = matrix[np.random.RandomState(42).permutation(len(matrix))[:3000]]
        for k in range(2, 11):
            fitted = KMeans(k, n_init=4, random_state=42).fit(trial)
            if len(set(fitted.labels_)) > 1:
                elbow.append({"k": k, "inertia": float(fitted.inertia_),
                              "silhouette": float(silhouette_score(trial, fitted.labels_))})
    return ClusterRun(algorithm, settings, data, sizes, profile, scores, points, elbow, notes)

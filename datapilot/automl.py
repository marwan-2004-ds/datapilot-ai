"""Train, compare and explain models without leaking test data."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from . import cleaning, profiling as p

CLASSIFICATION, REGRESSION = "classification", "regression"
MAX_TRAIN_ROWS = 20_000
DEEP_NAME = "Deep neural network"
DEEP_LAYERS = (128, 64, 32, 16)
_TARGET_NAMES = re.compile(r"churn|target|label|class|price|sales|revenue|default|fraud|outcome|survived",
                           re.IGNORECASE)


class DateParts(BaseEstimator, TransformerMixin):
    """Turn each date column into year, month, day and weekday numbers."""

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        parts = {}
        for column in self.columns_:
            dates = p.to_datetime(X[column])
            for part in ("year", "month", "day", "dayofweek"):
                parts[f"{column}_{part}"] = getattr(dates.dt, part).astype("float64")
        return pd.DataFrame(parts, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_{part}" for c in self.columns_
                         for part in ("year", "month", "day", "dayofweek")])


@dataclass
class ModelResult:
    target: str
    task: str
    best_name: str
    metric_name: str
    leaderboard: list[dict]
    metrics: dict
    importance: list[dict]
    warnings: list[str]
    features: dict          # column name -> kind
    recipe: list[dict]
    pipeline: Pipeline
    reference: pd.DataFrame  # training sample, used for drift checks
    evaluation: dict = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score new, raw rows. Returns the input plus prediction columns."""
        prepared, _ = cleaning.apply_recipe(df, [s for s in self.recipe if s["op"] != "drop_duplicates"])
        missing = [c for c in self.features if c not in prepared]
        if missing:
            raise ValueError(f"The new data is missing columns the model needs: {', '.join(missing)}")
        X = _prepare_features(prepared, self.features)
        output = df.reset_index(drop=True).copy()
        output[f"predicted_{self.target}"] = self.pipeline.predict(X)
        if self.task == CLASSIFICATION:
            output["confidence"] = np.round(self.pipeline.predict_proba(X).max(axis=1), 3)
        return output

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "ModelResult":
        # joblib files can run code when opened: only load models you created yourself.
        return joblib.load(path)


def suggest_target(df: pd.DataFrame, kinds: dict) -> str | None:
    usable = [c for c in df.columns if kinds.get(c) in (p.NUMERIC, p.CATEGORICAL, p.BOOLEAN)]
    named = [c for c in usable if _TARGET_NAMES.search(c)]
    return named[-1] if named else None


def detect_task(target: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target):
        return REGRESSION if target.nunique() > 15 else CLASSIFICATION
    return CLASSIFICATION


def _prepare_features(df: pd.DataFrame, features: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for column, kind in features.items():
        if kind == p.NUMERIC:
            X[column] = p.to_numeric(df[column]).astype("float64")
        elif kind == p.DATETIME:
            X[column] = p.to_datetime(df[column])
        else:
            X[column] = df[column].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return X


def _find_leaks(X: pd.DataFrame, y: pd.Series, features: dict, task: str) -> list[str]:
    """Columns that reproduce the target almost exactly, usually recorded after the outcome."""
    numeric_y = y if task == REGRESSION else pd.Series(pd.factorize(y)[0], index=y.index)
    binary_or_numeric = task == REGRESSION or y.nunique() == 2
    leaks = []
    for column, kind in features.items():
        if kind == p.NUMERIC and binary_or_numeric:
            r = X[column].corr(numeric_y)
            if pd.notna(r) and abs(r) > 0.98:
                leaks.append(column)
        elif kind in (p.CATEGORICAL, p.BOOLEAN) and task == CLASSIFICATION:
            groups = y.groupby(X[column])
            if X[column].nunique() <= 20 and groups.size().min() >= 5 and (groups.nunique() == 1).all():
                leaks.append(column)
    return leaks


def _preprocessor(features: dict) -> ColumnTransformer:
    numeric = [c for c, k in features.items() if k == p.NUMERIC]
    dates = [c for c, k in features.items() if k == p.DATETIME]
    categorical = [c for c, k in features.items() if k not in (p.NUMERIC, p.DATETIME)]
    parts = []
    if numeric:
        parts.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                                           ("scale", StandardScaler())]), numeric))
    if categorical:
        parts.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30,
                                     sparse_output=False)),
        ]), categorical))
    if dates:
        parts.append(("dates", Pipeline([("parts", DateParts()),
                                         ("impute", SimpleImputer(strategy="median")),
                                         ("scale", StandardScaler())]), dates))
    return ColumnTransformer(parts)


def _deep(kind):
    """Four hidden layers; training stops when a validation slice stops improving."""
    return kind(hidden_layer_sizes=DEEP_LAYERS, alpha=0.01, batch_size=64, early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=20, max_iter=300, random_state=42)


class DeepClassifier(ClassifierMixin, BaseEstimator):
    """Deep network on numbered classes: scikit-learn's early stopping fails on text labels."""

    def __init__(self, settings=None):
        self.settings = settings

    def fit(self, X, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        settings = getattr(self, "settings", None)
        network = MLPClassifier(**settings) if settings else _deep(MLPClassifier)
        self.network_ = network.fit(X, self.encoder_.transform(y))
        return self

    def predict_proba(self, X):
        return self.network_.predict_proba(X)

    def predict(self, X):
        return self.encoder_.inverse_transform(self.network_.predict(X))


def _candidates(task: str) -> dict:
    if task == CLASSIFICATION:
        return {
            "Baseline (majority class)": DummyClassifier(strategy="prior"),
            "Logistic regression": LogisticRegression(max_iter=2000),
            "Random forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=42),
            "Gradient boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150,
                                                                random_state=42),
            "Neural network": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=400, random_state=42),
            DEEP_NAME: DeepClassifier(),
        }
    return {
        "Baseline (mean)": DummyRegressor(),
        "Ridge regression": Ridge(),
        "Random forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42),
        "Gradient boosting": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200,
                                                           random_state=42),
        "Neural network": TransformedTargetRegressor(
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=600, random_state=42), transformer=StandardScaler()),
        DEEP_NAME: TransformedTargetRegressor(_deep(MLPRegressor), transformer=StandardScaler()),
    }


def prepare_training(df: pd.DataFrame, target: str, recipe: list[dict] | None = None,
                     task: str | None = None, columns: list[str] | None = None):
    """Rows, inputs and answer ready for training, with notes about everything left out."""
    if target not in df:
        raise ValueError(f"Target column '{target}' does not exist.")
    recipe = cleaning.structural_only(recipe if recipe is not None else cleaning.suggest_recipe(df))
    # The target must survive even if the recipe would drop it.
    recipe = [{**s, "columns": [c for c in s["columns"] if c != target]} if s["op"] == "drop_columns" else s
              for s in recipe]
    data, _ = cleaning.apply_recipe(df, recipe)
    data = data[data[target].notna()].reset_index(drop=True)
    notes: list[str] = []
    if len(data) < 30:
        raise ValueError("At least 30 rows with a known target are needed to train a model.")

    if len(data) > MAX_TRAIN_ROWS:
        data = data.sample(MAX_TRAIN_ROWS, random_state=42).reset_index(drop=True)
        notes.append(f"Trained on a random sample of {MAX_TRAIN_ROWS:,} rows.")

    task = task or detect_task(data[target])
    if task == REGRESSION:
        numbers = p.to_numeric(data[target])
        if numbers.notna().mean() < 0.9:
            raise ValueError(f"Regression needs a numeric column; '{target}' is text. Use classification.")
        data = data.assign(**{target: numbers})[numbers.notna()].reset_index(drop=True)
    if task == CLASSIFICATION:
        counts = data[target].value_counts()
        rare = counts[counts < 5].index
        if len(rare):
            data = data[~data[target].isin(rare)].reset_index(drop=True)
            notes.append(f"Removed {len(rare)} classes with fewer than 5 rows.")
        if data[target].nunique() < 2:
            raise ValueError("The target needs at least two classes with 5 or more rows each.")
        if data[target].nunique() > 30:
            raise ValueError("The target has more than 30 classes; choose a different column.")
        y = data[target].astype(str)
    else:
        y = data[target].astype("float64")

    kinds = p.detect_kinds(data.drop(columns=[target]))
    features = {c: k for c, k in kinds.items() if k not in (p.ID, p.TEXT, p.CONSTANT)}
    skipped = [c for c in kinds if c not in features]
    if skipped:
        notes.append(f"Ignored identifier, free-text or constant columns: {', '.join(skipped)}.")
    if columns is not None:
        features = {c: k for c, k in features.items() if c in columns}
        if not features:
            raise ValueError("Choose at least one usable input column.")
    X = _prepare_features(data, features)
    leaks = _find_leaks(X, y, features, task)
    if leaks:
        notes.append(f"Excluded possible target leakage: {', '.join(leaks)}.")
        features = {c: k for c, k in features.items() if c not in leaks}
        X = X.drop(columns=leaks)
    if not features:
        raise ValueError("No usable feature columns remain for modelling.")

    return data, X, y, features, task, notes, recipe


def train(df: pd.DataFrame, target: str, recipe: list[dict] | None = None) -> ModelResult:
    """Train on raw data. Only structural cleaning happens before the train/test split."""
    data, X, y, features, task, notes, recipe = prepare_training(df, target, recipe)

    stratify = y if task == CLASSIFICATION else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)

    if task == CLASSIFICATION:
        folds = min(5, int(y_train.value_counts().min()))
        splitter = StratifiedKFold(folds, shuffle=True, random_state=42)
        binary = y.nunique() == 2
        scoring, metric_name = ("roc_auc", "ROC AUC") if binary else ("f1_macro", "F1 (macro)")
    else:
        splitter = KFold(5, shuffle=True, random_state=42)
        scoring, metric_name = "r2", "R²"

    leaderboard, pipelines = [], {}
    for name, estimator in _candidates(task).items():
        pipeline = Pipeline([("prepare", _preprocessor(features)), ("model", estimator)])
        scores = cross_val_score(pipeline, X_train, y_train, cv=splitter, scoring=scoring)
        leaderboard.append({"model": name, "cv_score": round(float(scores.mean()), 4),
                            "cv_std": round(float(scores.std()), 4)})
        pipelines[name] = pipeline
    leaderboard.sort(key=lambda row: -row["cv_score"])
    best_name = leaderboard[0]["model"]
    if best_name.startswith("Baseline"):
        notes.append("No model beat the baseline: these columns do not appear to predict the target.")

    # The deep network is always reported, so it can be compared with the winner on the same rows.
    deep = pipelines[DEEP_NAME].fit(X_train, y_train)
    network = deep.named_steps["model"]
    network = network.network_ if task == CLASSIFICATION else network.regressor_
    measure = accuracy_score if task == CLASSIFICATION else r2_score
    deep_report = {"layers": list(DEEP_LAYERS), "epochs": int(network.n_iter_),
                   "loss": [float(v) for v in network.loss_curve_],
                   "validation": [float(v) for v in network.validation_scores_],
                   "score_name": "accuracy" if task == CLASSIFICATION else "r2",
                   "score": round(float(measure(y_test, deep.predict(X_test))), 4)}

    best = pipelines[best_name].fit(X_train, y_train)
    predictions = best.predict(X_test)
    if task == CLASSIFICATION:
        metrics = {"accuracy": accuracy_score(y_test, predictions),
                   "f1_macro": f1_score(y_test, predictions, average="macro")}
        labels = [str(c) for c in best.classes_]
        if len(labels) == 2:
            metrics["roc_auc"] = roc_auc_score(y_test, best.predict_proba(X_test)[:, 1])
        evaluation = {"labels": labels,
                      "confusion": confusion_matrix(y_test, predictions, labels=best.classes_).tolist()}
    else:
        metrics = {"r2": r2_score(y_test, predictions),
                   "mae": mean_absolute_error(y_test, predictions),
                   "rmse": float(np.sqrt(mean_squared_error(y_test, predictions)))}
        evaluation = {"actual": y_test.head(1000).tolist(), "predicted": predictions[:1000].tolist()}
    metrics = {name: round(float(value), 4) for name, value in metrics.items()}
    evaluation["deep"] = deep_report

    sample = X_test.sample(min(len(X_test), 1500), random_state=42)
    result = permutation_importance(best, sample, y_test.loc[sample.index], n_repeats=5,
                                    random_state=42, scoring=scoring)
    importance = sorted(
        ({"feature": c, "importance": round(float(v), 4)} for c, v in zip(sample.columns, result.importances_mean)),
        key=lambda row: -row["importance"])

    # Final model uses every labelled row; the metrics above come from the held-out split.
    final = pipelines[best_name].fit(X, y)
    return ModelResult(
        target=target, task=task, best_name=best_name, metric_name=metric_name, leaderboard=leaderboard,
        metrics=metrics, importance=importance, warnings=notes, features=features, recipe=recipe,
        pipeline=final, reference=X.sample(min(len(X), 2000), random_state=42), evaluation=evaluation,
    )

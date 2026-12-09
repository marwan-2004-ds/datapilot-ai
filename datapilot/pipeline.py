"""The one-click run shared by the GUI, the command line and the folder watcher."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import automl, cleaning, insights, profiling, report, steps as story, viz
from .loading import SUPPORTED, load_data


@dataclass
class RunResult:
    name: str
    profile: dict
    recipe: list[dict]
    cleaning_log: list[str]
    cleaned: pd.DataFrame
    insights: list[str]
    charts: list
    anomalies: pd.DataFrame
    model: automl.ModelResult | None
    model_note: str
    seconds: float
    steps: list = field(default_factory=list)
    changes: pd.DataFrame = field(default_factory=lambda: cleaning.change_table([]))

    def report_html(self) -> str:
        return report.build_report(self)

    def summary(self) -> dict:
        data = {
            "dataset": self.name, "rows": self.profile["rows"], "columns": self.profile["columns_count"],
            "quality_score": self.profile["quality_score"], "cleaning": self.cleaning_log,
            "insights": self.insights, "anomalies": len(self.anomalies), "seconds": self.seconds,
        }
        if self.model:
            data["model"] = {"target": self.model.target, "task": self.model.task,
                             "best": self.model.best_name, "metrics": self.model.metrics,
                             "warnings": self.model.warnings}
        elif self.model_note:
            data["model_note"] = self.model_note
        return data

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "report.html").write_text(self.report_html(), encoding="utf-8")
        (folder / "analysis_steps.md").write_text(story.as_text(self.steps), encoding="utf-8")
        self.cleaned.to_csv(folder / "cleaned.csv", index=False, encoding="utf-8-sig")
        self.changes.to_csv(folder / "changes.csv", index=False, encoding="utf-8-sig")
        (folder / "recipe.json").write_text(json.dumps(self.recipe, indent=2, ensure_ascii=False), "utf-8")
        (folder / "summary.json").write_text(json.dumps(self.summary(), indent=2, ensure_ascii=False), "utf-8")
        if self.model:
            self.model.save(folder / "model.joblib")
        from . import export  # imported here: export needs the finished result
        (folder / "report.xlsx").write_bytes(export.excel_report(self))
        for path, text in export.power_bi_files(self.cleaned, self.name).items():
            target_file = folder / "powerbi" / path
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(text, encoding="utf-8")
        return folder


def run_pipeline(df: pd.DataFrame, name: str = "dataset", target: str | None = "auto",
                 recipe: list[dict] | None = None, progress=lambda fraction, message: None) -> RunResult:
    """Profile, clean, analyse and model. target: a column name, 'auto', or None to skip."""
    started = time.time()
    progress(0.05, "Reading the data, recognising column types and checking quality")
    report_ = profiling.profile(df)
    recipe = recipe if recipe is not None else cleaning.suggest_recipe(df, report_)

    progress(0.2, "Cleaning: text, types, repeated rows and missing values")
    changes: list = []
    cleaned, log = cleaning.apply_recipe(df, recipe, changes)
    kinds = profiling.detect_kinds(cleaned)

    if target == "auto":
        target = automl.suggest_target(cleaned, kinds)

    progress(0.35, "Looking for patterns, relationships and unusual rows")
    findings = insights.generate_insights(cleaned, kinds)
    anomalies = insights.detect_anomalies(cleaned, kinds)

    progress(0.5, "Drawing charts")
    charts = viz.auto_charts(cleaned, kinds, target)
    missing = viz.missing_chart(df)
    if missing is not None:
        charts.insert(0, missing)

    model, note = None, ""
    if target:
        progress(0.65, f"Training and testing models to predict '{target}' (the longest step)")
        try:
            model = automl.train(df, target, recipe)
        except ValueError as error:
            note = str(error)
    else:
        note = "No target column selected, so no model was trained."

    progress(0.95, "Writing down every step")
    record = story.build(df, cleaned, report_, log, findings, anomalies, charts, model, note)
    progress(1.0, "Done")
    return RunResult(name, report_, recipe, log, cleaned, findings, charts, anomalies, model, note,
                     round(time.time() - started, 1), record,
                     cleaning.change_table(changes))


def run_file(path: Path, output_root: Path, target: str | None = "auto",
             recipe: list[dict] | None = None) -> Path:
    result = run_pipeline(load_data(path), path.name, target, recipe)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return result.save(output_root / f"{path.stem}-{stamp}")


def process_inbox(inbox: Path, output_root: Path, target: str | None = "auto",
                  recipe: list[dict] | None = None, settle_seconds: float = 1.0) -> list[tuple[str, str]]:
    """Process every waiting file once. Finished files move to processed/ or failed/."""
    results = []
    for path in sorted(inbox.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        size = path.stat().st_size
        time.sleep(settle_seconds)
        if path.stat().st_size != size:  # still being copied; pick it up next round
            continue
        try:
            outcome, bucket = str(run_file(path, output_root, target, recipe)), "processed"
        except Exception as error:  # one bad file must not stop the automation
            outcome, bucket = f"{type(error).__name__}: {error}", "failed"
        destination = inbox / bucket
        destination.mkdir(exist_ok=True)
        target_path = destination / path.name
        if target_path.exists():
            target_path = destination / f"{path.stem}-{int(time.time())}{path.suffix}"
        path.rename(target_path)
        results.append((path.name, outcome))
    return results

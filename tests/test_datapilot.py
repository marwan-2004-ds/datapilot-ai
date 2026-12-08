from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from datapilot import automl, cleaning, compare, decide, privacy, profiling
from datapilot.forecast import forecast
from datapilot.assistant import ClaudeAssistant, OfflineAssistant
from datapilot.drift import drift_report
from datapilot.loading import load_data
from datapilot.pipeline import process_inbox, run_pipeline
from datapilot.sample import make_sample
from datapilot.tools import DataTools


@pytest.fixture(scope="module")
def raw():
    return make_sample(600)


@pytest.fixture(scope="module")
def result(raw):
    return run_pipeline(raw, "demo.csv")


def test_loads_semicolon_csv_with_arabic_windows_encoding():
    df = load_data("الاسم;المبلغ\nمنى;10\nعلي;20\n".encode("cp1256"), "x.csv")
    assert list(df.columns) == ["الاسم", "المبلغ"] and df["المبلغ"].sum() == 30


def test_rejects_unknown_file_type():
    with pytest.raises(ValueError):
        load_data(b"x", "virus.exe")


def test_detects_column_types(raw):
    kinds = profiling.detect_kinds(raw)
    assert kinds["customer_id"] == profiling.ID
    assert kinds["signup_date"] == profiling.DATETIME
    assert kinds["monthly_charges"] == profiling.NUMERIC
    assert kinds["churn"] == profiling.BOOLEAN


def test_money_text_becomes_numbers_but_phone_numbers_do_not():
    assert profiling.detect_kind(pd.Series(["$1,200", "$30", "$45", "$1,200"])) == profiling.NUMERIC
    assert profiling.detect_kind(pd.Series(["0100", "0111", "0122", "0100"])) != profiling.NUMERIC


def test_cleaning_fixes_duplicates_gaps_and_spaces(raw):
    cleaned, _ = cleaning.apply_recipe(raw, cleaning.suggest_recipe(raw))
    assert cleaned.duplicated().sum() == 0
    assert cleaned["monthly_charges"].isna().sum() == 0
    assert " Cairo " not in set(cleaned["region"])


def test_pipeline_trains_a_useful_model(result):
    assert result.model.target == "churn" and result.model.task == "classification"
    assert result.model.metrics["roc_auc"] > 0.65
    assert "customer_id" not in result.model.features
    assert result.insights and result.charts


def test_saved_model_scores_raw_rows(result, raw, tmp_path):
    result.model.save(tmp_path / "m.joblib")
    model = automl.ModelResult.load(tmp_path / "m.joblib")
    new_rows = raw.drop(columns=["churn"]).head(20)
    scored = model.predict(new_rows)
    assert len(scored) == 20 and set(scored["predicted_churn"]) <= {"Yes", "No"}
    with pytest.raises(ValueError, match="missing columns"):
        model.predict(new_rows.drop(columns=["contract"]))


def test_leaking_column_is_excluded(raw):
    leaky = raw.assign(cancel_flag=np.where(raw["churn"] == "Yes", "closed", "open"))
    model = automl.train(leaky, "churn")
    assert "cancel_flag" not in model.features


def test_regression(raw):
    model = automl.train(raw, "monthly_charges")
    assert model.task == "regression" and model.metrics["r2"] > 0.5


def test_drift_is_flagged_only_when_data_moves(result, raw):
    stable = {r["column"]: r["status"] for r in drift_report(result.model, raw)}
    assert stable["monthly_charges"] == "stable"
    shifted = raw.assign(monthly_charges=raw["monthly_charges"] + 60)
    moved = {r["column"]: r["status"] for r in drift_report(result.model, shifted)}
    assert moved["monthly_charges"] == "major"


def test_report_escapes_malicious_values():
    attack = "</script><script>alert(1)</script>"
    df = pd.DataFrame({attack: [attack, "b"] * 40, "n": range(80)})
    html = run_pipeline(df, attack, target=None).report_html()
    assert "<script>alert(1)" not in html


def test_watch_folder_survives_a_bad_file(tmp_path, raw):
    inbox, out = tmp_path / "inbox", tmp_path / "out"
    inbox.mkdir()
    raw.head(150).to_csv(inbox / "good.csv", index=False)
    (inbox / "bad.xlsx").write_bytes(b"not an excel file")
    process_inbox(inbox, out, target=None, settle_seconds=0)
    assert (inbox / "processed" / "good.csv").exists()
    assert (inbox / "failed" / "bad.xlsx").exists()
    assert next(out.glob("good-*/report.html")).stat().st_size > 1000


def test_tools_filter_and_aggregate(raw):
    cleaned, _ = cleaning.apply_recipe(raw, cleaning.suggest_recipe(raw))
    tools = DataTools(cleaned)
    answer = tools.run("aggregate", {"agg": "count", "filters": [{"column": "churn", "op": "==", "value": "Yes"}]})
    assert answer["value"] == (cleaned["churn"] == "Yes").sum()
    with pytest.raises(ValueError):
        tools.run("aggregate", {"agg": "mean", "column": "nope"})
    with pytest.raises(ValueError):
        tools.run("__init__", {})


@pytest.mark.parametrize("question", [
    "average monthly charges by contract", "متوسط monthly_charges حسب contract",
])
def test_offline_assistant_understands_english_and_arabic(raw, question):
    cleaned, _ = cleaning.apply_recipe(raw, cleaning.suggest_recipe(raw))
    text, figures = OfflineAssistant(cleaned).ask(question)
    assert "Two year" in text and len(figures) == 1


def test_claude_tool_loop_with_fake_client(raw):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            block = SimpleNamespace(type="tool_use", id="t1", name="value_counts", input={"column": "churn"})
            return SimpleNamespace(stop_reason="tool_use", content=[block])
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="done")])

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    assistant = ClaudeAssistant(raw, client=client)
    assert assistant.ask("how many churned?") == ("done", [])
    tool_result = assistant.messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and "Yes" in tool_result["content"]


def test_the_word_none_is_a_real_category():
    df = pd.DataFrame({"service": ["None", "DSL", " "]})
    cleaned, _ = cleaning.apply_recipe(df, [{"op": "trim_text"}])
    assert cleaned["service"].iloc[0] == "None" and pd.isna(cleaned["service"].iloc[2])


def test_neural_network_is_compared(result):
    assert "Neural network" in [row["model"] for row in result.model.leaderboard]


def test_challenge_scores_both_on_the_same_hidden_rows(raw):
    challenge = compare.make_challenge(raw, "churn")
    assert "churn" not in challenge.test
    assert not set(challenge.train["row_id"]) & set(challenge.test["row_id"])
    same_as_app = compare.score_submission(challenge, challenge.app_predictions)
    assert same_as_app["percent_of_app"] == 100 and same_as_app["agreement"] == 100
    perfect = challenge.answers.rename(columns={"churn": "prediction"})
    assert compare.score_submission(challenge, perfect)["percent_of_app"] > 100
    with pytest.raises(ValueError, match="no prediction"):
        compare.score_submission(challenge, perfect.head(5))
    with pytest.raises(ValueError, match="labels"):
        compare.score_submission(challenge, perfect.assign(prediction=1))


def test_regression_challenge(raw):
    challenge = compare.make_challenge(raw, "total_charges")
    outcome = compare.score_submission(challenge, challenge.app_predictions)
    assert outcome["headline"] == "R²" and "agreement" not in outcome


def test_cleaning_comparison(raw):
    untouched = compare.compare_cleaning(raw, raw)
    assert untouched["your_score"] == 0 and untouched["app_score"] > 50
    app, _ = cleaning.apply_recipe(raw, cleaning.suggest_recipe(raw))
    assert compare.compare_cleaning(raw, app)["your_score"] == untouched["app_score"]


def test_analysis_coverage(raw):
    outcome = compare.analysis_coverage(raw, ["churn", "contract"], ["a", "b"], ["a"])
    assert outcome["findings"] == 50 and 0 < outcome["columns"] < 100


def test_interface_runs_the_analysis():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=300).run()
    app.sidebar.button[0].click().run()
    next(b for b in app.button if "Run full analysis" in b.label).click().run()
    next(b for b in app.button if "Create the challenge" in b.label).click().run()
    assert not app.exception and not app.error


def test_what_if_and_best_changes(result):
    row = {**decide.typical_row(result.model), "contract": "Month-to-month", "tenure_months": 3.0,
           "support_tickets": 4.0}
    before = decide.what_if(result.model, row)["probabilities"]["No"]
    changes = decide.best_changes(result.model, row, "No")
    assert changes
    top = changes[0]
    kind = result.model.features[top["column"]]
    value = float(top["to"]) if kind == "numeric" else top["to"]
    assert decide.what_if(result.model, {**row, top["column"]: value})["probabilities"]["No"] > before


def test_fairness_audit_and_model_card(result, raw):
    audit = decide.fairness(result.model, raw, "region", "Yes")
    assert sum(r["rows"] for r in audit["table"]) == len(raw.drop_duplicates())
    assert "Fairness check" in decide.model_card(result.model, audit)
    with pytest.raises(ValueError):
        decide.fairness(result.model, raw, "churn", "Yes")


def test_forecast_follows_a_seasonal_trend():
    dates = pd.date_range("2022-01-01", "2025-12-31", freq="D")
    month = (dates.year - 2022) * 12 + dates.month - 1
    level = 10 + 0.2 * month + 5 * (dates.month == 12)
    df = pd.DataFrame({"day": dates.strftime("%Y-%m-%d"), "sales": level})
    outcome = forecast(df, "day", "sales", "mean", 12)
    assert outcome["method"] == "Trend and seasonality" and len(outcome["table"]) == 12
    values = outcome["table"]["forecast"]
    assert values.iloc[-1] > values.iloc[:-1].max()  # next December peaks
    with pytest.raises(ValueError):
        forecast(df.head(5), "day", "sales")


def test_personal_data_is_found_and_protected():
    df = pd.DataFrame({"contact": ["a@x.com", "b@y.org"] * 5, "mobile_no": ["01012345678", "01198765432"] * 5,
                       "card": ["4111111111111111"] * 10, "amount": range(10)})
    found = privacy.find_personal_data(df)
    assert set(found) == {"contact", "mobile_no", "card"}
    safe = privacy.protect(df, list(found), "pseudonym")
    assert "a@x.com" not in safe.to_csv() and safe["contact"].nunique() == 2
    assert list(privacy.protect(df, list(found), "drop").columns) == ["amount"]
    assert privacy.protect(df, ["contact"], "mask")["contact"].iloc[0].startswith("a@•")

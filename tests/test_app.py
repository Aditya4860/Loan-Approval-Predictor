from pathlib import Path

import joblib
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from loan_predictor import config
from loan_predictor.data import load_test_frame
from loan_predictor.decision_log import append_decisions
from loan_predictor.predict import predict_applicants

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def app(tree_bundle: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {key: value for key, value in tree_bundle.items() if key != "explainer"}, model_path
    )
    monkeypatch.setattr(config, "MODEL_PATH", model_path)
    st.cache_resource.clear()
    return AppTest.from_file(str(APP_PATH), default_timeout=120)


def reasons_shown(app: AppTest) -> list[str]:
    return [element.value for element in app.markdown if "the risk" in element.value]


@pytest.mark.parametrize(
    ("credit_choice", "expected_banner"),
    [("Meets guidelines", "Approve"), ("Does not meet guidelines", "Reject")],
)
def test_single_mode_shows_reasons_for_approvals_and_rejections(
    app: AppTest, credit_choice: str, expected_banner: str
) -> None:
    app.run()
    assert not app.exception
    app.selectbox(key="single_credit").select(credit_choice)
    app.button[0].click().run()
    assert not app.exception
    banners = [element.value for element in [*app.success, *app.error]]
    assert banners == [expected_banner]
    assert len(reasons_shown(app)) == config.TOP_REASONS


def test_batch_mode_scores_the_sample_file_with_reasons(app: AppTest) -> None:
    app.run()
    app.segmented_control(key="mode").set_value("Batch CSV").run()
    app.button(key="use_sample").click().run()
    assert not app.exception
    table = app.dataframe[0].value
    assert {"decision", "risk_probability", "top_reasons"} <= set(table.columns)
    assert table["top_reasons"].str.contains("the risk").all()


def test_what_if_mode_compares_before_and_after(app: AppTest) -> None:
    app.run()
    app.segmented_control(key="mode").set_value("What-if").run()
    assert not app.exception
    labels = [metric.label for metric in app.metric]
    assert "Approval probability, after" in labels
    assert len(reasons_shown(app)) == config.TOP_REASONS
    app.number_input(key="new").set_value(5000.0).run()
    assert not app.exception
    after = next(metric for metric in app.metric if metric.label == "Approval probability, after")
    assert after.delta.startswith("-")


def test_what_if_mode_handles_categorical_changes(app: AppTest) -> None:
    app.run()
    app.segmented_control(key="mode").set_value("What-if").run()
    app.selectbox(key="field").select("Credit history").run()
    app.selectbox(key="new_credit").select("Does not meet guidelines").run()
    assert not app.exception
    assert app.warning


def test_batch_mode_lists_invalid_rows_and_scores_the_rest(
    app: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = pd.read_csv(config.SAMPLE_BATCH_PATH, dtype=str).head(4)
    sample.loc[1, config.APPLICANT_INCOME] = "-100"
    sample.loc[2, config.PROPERTY_AREA] = "Metro"
    upload = tmp_path / "applicants.csv"
    sample.to_csv(upload, index=False)
    monkeypatch.setattr(config, "SAMPLE_BATCH_PATH", upload)
    app.run()
    app.segmented_control(key="mode").set_value("Batch CSV").run()
    app.button(key="use_sample").click().run()
    assert not app.exception
    assert "2 of 4 rows have invalid values" in app.warning[0].value
    problems, scored = app.dataframe[0].value, app.dataframe[1].value
    assert list(problems["row"]) == [2, 3]
    assert list(problems["column"]) == [config.APPLICANT_INCOME, config.PROPERTY_AREA]
    assert len(scored) == 2


def test_single_mode_warns_about_a_loan_outside_the_training_range(app: AppTest) -> None:
    app.run()
    app.number_input(key="single_loan").set_value(5000)
    app.button[0].click().run()
    assert not app.exception
    warnings = [element.value for element in app.warning]
    assert any("Loan amount" in text and "training applicants" in text for text in warnings)


def test_batch_mode_reports_drift_for_a_shifted_batch(
    app: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = load_test_frame().head(config.DRIFT_MIN_ROWS)
    batch[config.LOAN_AMOUNT] = batch[config.LOAN_AMOUNT] * 3
    upload = tmp_path / "shifted.csv"
    batch.to_csv(upload, index=False)
    monkeypatch.setattr(config, "SAMPLE_BATCH_PATH", upload)
    app.run()
    app.segmented_control(key="mode").set_value("Batch CSV").run()
    app.button(key="use_sample").click().run()
    assert not app.exception
    assert any("Loan amount" in element.value for element in app.warning)
    drift_table = app.dataframe[-1].value
    assert drift_table.iloc[0]["label"] == "Loan amount"


def test_batch_mode_explains_why_small_batches_skip_drift(app: AppTest) -> None:
    app.run()
    app.segmented_control(key="mode").set_value("Batch CSV").run()
    app.button(key="use_sample").click().run()
    assert any("at least" in element.value for element in app.caption)


def test_a_rejection_offers_recourse_a_letter_and_joins_the_history(app: AppTest) -> None:
    app.run()
    app.selectbox(key="single_credit").select("Does not meet guidelines")
    app.button[0].click().run()
    assert not app.exception
    headings = [element.value for element in app.subheader]
    assert "How to get approved" in headings
    assert "Applicants scored this session (1)" in headings
    assert len(app.get("download_button")) == 1
    app.button(key="clear_history").click().run()
    assert not [element.value for element in app.subheader if "session" in element.value]


def test_model_insights_tab_shows_metrics_and_the_cost_explorer(app: AppTest) -> None:
    app.run()
    app.segmented_control(key="mode").set_value("Model insights").run()
    assert not app.exception
    assert "What if the costs were different?" in [element.value for element in app.subheader]
    app.slider(key="cost_false_approval").set_value(10.0).run()
    assert not app.exception
    labels = [metric.label for metric in app.metric]
    assert "Theoretical threshold" in labels
    theory = next(metric for metric in app.metric if metric.label == "Theoretical threshold")
    assert theory.value == f"{1 / 11:.2f}"


def test_fairness_tab_switches_between_audits(app: AppTest) -> None:
    app.run()
    app.segmented_control(key="mode").set_value("Fairness").run()
    assert not app.exception
    assert "Largest gap per attribute and rate" in [element.value for element in app.subheader]
    assert len(app.dataframe) == 2
    app.segmented_control(key="fairness_audit").set_value("Training set, out-of-fold").run()
    assert not app.exception


def test_monitoring_tab_summarises_the_api_decision_log(
    app: AppTest, tree_bundle: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "decisions.jsonl"
    frame = load_test_frame().head(config.DRIFT_MIN_ROWS)[config.FEATURE_COLUMNS]
    append_decisions(log, frame, predict_applicants(frame, tree_bundle), tree_bundle)
    monkeypatch.setenv(config.DECISION_LOG_ENV, str(log))
    app.run()
    app.segmented_control(key="mode").set_value("Monitoring").run()
    assert not app.exception
    decisions = next(metric for metric in app.metric if metric.label == "Decisions")
    assert decisions.value == str(config.DRIFT_MIN_ROWS)
    assert "Do logged applicants look like the training data?" in [
        element.value for element in app.subheader
    ]


def test_monitoring_tab_explains_how_to_start_logging(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(config.DECISION_LOG_ENV, raising=False)
    app.run()
    app.segmented_control(key="mode").set_value("Monitoring").run()
    assert not app.exception
    assert config.DECISION_LOG_ENV in app.info[0].value

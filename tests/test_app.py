from pathlib import Path

import joblib
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from loan_predictor import config
from loan_predictor.data import load_test_frame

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

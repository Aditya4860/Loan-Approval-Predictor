import re
from pathlib import Path

import pytest

from scripts.render_docs import (
    PLACEHOLDER,
    PUBLISHED_OUTPUTS,
    format_value,
    fresh_fold_leads,
    lookup,
    render_all,
)

ROOT = Path(__file__).resolve().parents[1]
LOCAL_LINK = re.compile(r"\]\(((?:reports|DECISIONS)[^)#]*)\)")


@pytest.fixture(scope="module")
def rendered() -> dict[str, str]:
    return render_all()


@pytest.mark.parametrize("output", sorted(PUBLISHED_OUTPUTS.values()))
def test_committed_document_matches_the_generated_reports(
    rendered: dict[str, str], output: str
) -> None:
    committed = (ROOT / output).read_text(encoding="utf-8")
    assert committed == rendered[output], f"{output} is out of date; run `make docs`"


def test_rendered_documents_have_no_placeholders_left(rendered: dict[str, str]) -> None:
    for text in rendered.values():
        assert not PLACEHOLDER.search(text)
        assert "{{" not in text


def test_readme_links_point_at_files_that_exist(rendered: dict[str, str]) -> None:
    links = LOCAL_LINK.findall(rendered["README.md"])
    assert links
    for target in links:
        assert (ROOT / target).exists(), target


def test_lookup_follows_nested_dicts_and_lists() -> None:
    assert lookup({"a": [{"b": 2}]}, "a.0.b") == 2


def test_format_value_handles_points_and_interval_verdicts() -> None:
    assert format_value(-0.151, "pp") == "-15.1 pts"
    assert format_value({"lower": -0.2, "upper": -0.1}, "verdict") == "excludes zero"
    assert format_value({"lower": -0.001, "upper": 0.05}, "verdict") == "includes zero"
    assert format_value(0.1234, ".1%") == "12.3%"
    assert format_value("Loan amount", "lower") == "loan amount"


def test_fresh_fold_leads_counts_shuffles_the_selected_model_won() -> None:
    models = [
        {"model": "lightgbm", "pr_auc_by_repeat": [0.8, 0.7, 0.9]},
        {"model": "logistic_regression", "pr_auc_by_repeat": [0.7, 0.75, 0.8]},
    ]
    cv = {"winner": {"model": "lightgbm"}, "finalists_on_fresh_folds": {"models": models}}
    assert fresh_fold_leads(cv) == 2

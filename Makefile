.DEFAULT_GOAL := help

VENV ?= .venv
ifeq ($(OS),Windows_NT)
BIN := $(VENV)/Scripts
PYTHON_BOOTSTRAP ?= python
else
BIN := $(VENV)/bin
PYTHON_BOOTSTRAP ?= python3
endif
PYTHON := $(BIN)/python

.PHONY: help install train baseline evaluate docs benchmark fixtures api app test lint format docker smoke drift realdata clean

help: ## List the available targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-10s %s\n", $$1, $$2}'

install: ## Create .venv and install the package with every extra
	$(PYTHON_BOOTSTRAP) -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[serve,app,train,dev]"

train: ## Compare, tune, calibrate and cost-tune models; write models/ and reports/cv_results.json
	$(PYTHON) -m loan_predictor.train

baseline: ## Retrain the legacy recipe on the shared split; write reports/baseline.json
	$(PYTHON) scripts/evaluate_baseline.py

evaluate: ## Score the test set once, then SHAP, fairness, drift and range checks, and the docs
	$(PYTHON) -m loan_predictor.evaluate
	$(PYTHON) -m loan_predictor.explain
	$(PYTHON) -m loan_predictor.fairness
	$(PYTHON) -m loan_predictor.monitoring
	$(PYTHON) -m scripts.render_docs

realdata: ## Run the same recipe on 30,000 real credit card clients; write reports/real_data_benchmark.json
	$(PYTHON) -m loan_predictor.real_data

docs: ## Rewrite README.md and the untracked RESUME.md from docs/ templates and the reports
	$(PYTHON) -m scripts.render_docs

benchmark: ## Measure prediction latency on this machine; write reports/latency.json
	$(PYTHON) -m scripts.benchmark_latency

fixtures: ## Regenerate the demo CSV and the regression fixture after an intentional retrain
	$(PYTHON) -m scripts.make_sample_applicants
	$(PYTHON) -m scripts.make_regression_fixture

api: ## Serve the API on http://localhost:8000 (docs at /docs)
	$(BIN)/uvicorn api.main:app --reload --port 8000

app: ## Run the Streamlit app on http://localhost:8501
	$(BIN)/streamlit run app/streamlit_app.py

test: export TEST_SUMMARY_PATH = reports/test_summary.json
test: ## Run the test suite with coverage; write reports/test_summary.json and reports/coverage.json
	$(PYTHON) -m pytest --cov --cov-report=term-missing:skip-covered --cov-report=json:reports/coverage.json

lint: ## Check linting and formatting without changing files
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: ## Format and auto-fix lint findings
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

docker: ## Build the image and start the API (8000) and the app (8501)
	docker compose up --build

smoke: ## Build and start both containers, check them over HTTP, then stop them
	docker compose up --build --detach --wait --wait-timeout 300; \
	status=$$?; \
	if [ $$status -eq 0 ]; then $(PYTHON) -m scripts.smoke_test_containers; status=$$?; fi; \
	if [ $$status -ne 0 ]; then docker compose ps; docker compose logs --tail 100; fi; \
	docker compose down; \
	exit $$status

drift: ## Drift of logged API traffic against training: make drift LOG=logs/decisions.jsonl
	$(PYTHON) -m loan_predictor.monitoring --decision-log $(LOG)

clean: ## Remove caches and coverage data
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov

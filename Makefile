# MyPGx Risk Predictor — one target per phase.
#
# On Windows without GNU make, use the equivalent PowerShell shim:
#   .\make.ps1 <target>

PYTHON ?= python
VENV   ?= .venv
PIP    := $(VENV)/bin/pip
PY     := $(VENV)/bin/python
MYPGX  := $(VENV)/bin/mypgx

.DEFAULT_GOAL := help
.PHONY: help install lint typecheck test coverage check-data etl simulate polypharmacy \
        train explain policy report api app all docker docker-down clean freeze

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Create the virtualenv and install the package in editable mode
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

freeze:  ## Regenerate requirements.lock.txt with exact pins
	$(PIP) freeze --exclude-editable > requirements.lock.txt

lint:  ## ruff
	$(PY) -m ruff check .

typecheck:  ## mypy
	$(PY) -m mypy src/mypgx

test:  ## Full test suite with coverage
	$(PY) -m pytest -q --cov=src/mypgx --cov-report=term-missing

coverage:  ## Phase 9: enforce the coverage gates, overall and per package
	$(PY) -m pytest -q --cov=src/mypgx --cov-report=term-missing
	@echo "--- statistical core: the gate is 95%, not 85% ---"
	$(PY) -m coverage report --include="*/simulation/*"   --fail-under=95
	$(PY) -m coverage report --include="*/polypharmacy/*" --fail-under=95
	$(PY) -m coverage report --include="*/policy/*"       --fail-under=95

check-data:  ## Phase 1: verify input files are present and valid
	$(MYPGX) check-data

etl:  ## Phase 2: build the Parquet + DuckDB warehouse
	$(MYPGX) etl

simulate:  ## Phase 3: Hardy-Weinberg Monte Carlo cohorts and risk-gap tables
	$(MYPGX) simulate

polypharmacy:  ## Phase 4: cumulative regimen risk
	$(MYPGX) polypharmacy

train:  ## Phase 5: train and calibrate the actionability classifiers
	$(MYPGX) train

explain:  ## Phase 5: SHAP global and local explanations
	$(MYPGX) explain

policy:  ## Phase 6: National Screening Priority Index
	$(MYPGX) policy

api:  ## Phase 7: serve the FastAPI app on :8000
	$(PY) -m uvicorn mypgx.api.main:app --host 127.0.0.1 --port 8000 --reload

app:  ## Phase 8: serve the Streamlit dashboard on :8501
	$(PY) -m streamlit run app/streamlit_app.py

report:  ## Phase 10: refresh the README figures in docs/figures
	$(MYPGX) report

all:  ## Run the entire pipeline end to end
	$(MYPGX) all

docker:  ## Phase 10: build the image and serve the API and the dashboard
	docker compose up -d --build
	@echo "api -> http://127.0.0.1:8000/docs   app -> http://127.0.0.1:8501"

docker-down:  ## Stop the containers and remove the volumes
	docker compose down -v

clean:  ## Remove generated artifacts and caches (keeps data/seed and data/sample)
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf data/processed/* outputs/figures/* outputs/tables/* outputs/models/* outputs/reports/*
	find data/processed outputs -type d -exec touch {}/.gitkeep \; 2>/dev/null || true

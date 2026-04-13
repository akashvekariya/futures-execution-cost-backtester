SHELL := /bin/bash
UV ?= uv
RUN := $(UV) run
CONFIG ?= configs/default.yaml
DATA ?= data/market
RESULTS ?= data/results

.DEFAULT_GOAL := help

.PHONY: help install lint format typecheck test cov check generate backtest walkforward report \
        research notebooks figures docker-build lab lab-down clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## Create .venv and install the locked dependencies
	$(UV) sync --frozen

lint: ## Ruff lint and format check
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts

format: ## Apply ruff formatting and safe fixes
	$(RUN) ruff check --fix src tests scripts
	$(RUN) ruff format src tests scripts

typecheck: ## mypy --strict on the package
	$(RUN) mypy

test: ## Fast test suite
	$(RUN) pytest -q

cov: ## Tests with coverage (fails under 80%)
	$(RUN) pytest -q --cov --cov-report=term-missing --cov-fail-under=80

check: lint typecheck cov ## Everything CI runs

generate: ## Generate the synthetic market into data/market
	$(RUN) edgecosts generate --config $(CONFIG) --out $(DATA)

backtest: ## One example backtest under every fill model
	$(RUN) edgecosts backtest --config $(CONFIG) --data $(DATA) --strategy ofi_momentum

walkforward: ## Full grid x folds x fill models (writes data/results)
	$(RUN) edgecosts walkforward --config $(CONFIG) --data $(DATA) --out $(RESULTS)

report: ## Apply the pre-registered decision rule, write docs/report.md and figures
	$(RUN) edgecosts report --config $(CONFIG) --data $(DATA) --results $(RESULTS)

research: generate walkforward report ## The whole pipeline end to end

notebooks: ## Execute all notebooks headless (outputs are not written back)
	$(RUN) python scripts/run_notebooks.py

docker-build: ## Build the JupyterLab image
	docker compose build

lab: ## Start JupyterLab on http://127.0.0.1:18888
	docker compose up -d lab

lab-down: ## Stop JupyterLab
	docker compose down

clean: ## Remove caches (keeps data/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .hypothesis .coverage htmlcov

.DEFAULT_GOAL := help
.PHONY: help install check train serve

export MLFLOW_TRACKING_URI ?= sqlite:///$(CURDIR)/mlflow.db
BIN := .venv/bin

help: ## Show this help
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "%-10s %s\n", $$1, $$2}'

install: ## Create .venv with the package and dev tools
	python3.12 -m venv .venv
	$(BIN)/pip install -e '.[dev]'

check: ## Lint, type-check, and test
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy
	$(BIN)/pytest --cov=sentiment_analysis

train: ## Download data (~320 MB), train a model, and run the gate
	$(BIN)/sentiment download
	$(BIN)/sentiment train
	$(BIN)/sentiment gate

serve: ## Serve the latest trained model on localhost:5001
	PATH="$(CURDIR)/$(BIN):$$PATH" mlflow models serve -m models:/sentiment_analysis@challenger -p 5001 --env-manager local

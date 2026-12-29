# forecast_vol developer helpers
#
#   make dev-install   : pip install -e ".[dev]"
#   make test          : pytest
#   make demo          : sample features, baselines, HAR-MLP, metrics, plot
#   make download      : Alpaca minute bars into data/raw
#   make pipeline      : optional full-study path (needs minute CSVs)

PY      ?= python
ARGS    ?=

.PHONY: help dev-install lint typecheck test demo download \
		build-sessions \
        restrict resample build-dataset preprocess \
        hmm gnn gnn-snapshots synergy \
		stochastic \
		attention-merge attention-train attention \
		forecast pipeline

help:
	@echo "Common targets:"
	@echo "  dev-install     : pip install -e \".[dev]\""
	@echo "  test            : pytest -q"
	@echo "  demo            : run the committed sample demo"
	@echo "  download        : fetch Alpaca minute bars into data/raw"
	@echo "  lint            : Ruff autofix + re-lint"
	@echo "  typecheck       : mypy --strict"
	@echo ""
	@echo "Real-data forecast path (minute CSVs required):"
	@echo "  build-sessions  : create NYSE active-session JSON"
	@echo "  preprocess      : minute-level cleaning and feature engineering"
	@echo "  attention       : purged train/eval of persistence, HAR-style, HAR-MLP"
	@echo "  forecast        : build-sessions -> preprocess -> attention"
	@echo "  pipeline        : same as forecast"
	@echo ""
	@echo "Optional research layers, not required for the forecast:"
	@echo "  synergy         : experimental HMM labels + correlation GCN"
	@echo "  stochastic      : fractal dimension, EGARCH, log-RV roughness"

dev-install:
	$(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy --strict src/forecast_vol

test:
	$(PY) -m pytest -q

demo:
	$(PY) -m forecast_vol.demo $(ARGS)

download:
	$(PY) scripts/download_alpaca.py $(ARGS)

build-sessions:
	$(PY) -m forecast_vol.market.build_sessions $(ARGS)

restrict:
	$(PY) -m forecast_vol.preprocess.restrict $(ARGS)

resample:
	$(PY) -m forecast_vol.preprocess.resample $(ARGS)

build-dataset:
	$(PY) -m forecast_vol.preprocess.build_dataset $(ARGS)

preprocess: restrict resample build-dataset

hmm:
	$(PY) -m forecast_vol.synergy.hmm_fit $(ARGS)

gnn:
	$(PY) -m forecast_vol.synergy.optuna_search $(ARGS)

gnn-snapshots:
	$(PY) -m forecast_vol.synergy.gnn_snapshots $(ARGS)

synergy: hmm gnn gnn-snapshots

stochastic:
	$(PY) -m forecast_vol.stochastic.fit_all $(ARGS)

attention-merge:
	$(PY) -m forecast_vol.attention.data $(ARGS)

attention-train:
	$(PY) -m forecast_vol.attention.train $(ARGS)

attention: attention-merge attention-train

forecast: build-sessions preprocess attention

pipeline: forecast

.DEFAULT_GOAL := help

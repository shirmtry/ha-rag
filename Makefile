# Run from the repository root. Use PYTHON=/path/to/python to override discovery.
.DEFAULT_GOAL := help
ifneq ($(wildcard .venv/Scripts/python.exe),)
PYTHON ?= .venv/Scripts/python.exe
else ifneq ($(wildcard .venv/bin/python),)
PYTHON ?= .venv/bin/python
else
PYTHON ?= python
endif
CONFIG ?= configs/default.yaml
LATEXMK ?= latexmk
export PYTHONPATH := $(CURDIR)/src
export PYTHONHASHSEED ?= 42
export PYTHONUTF8 := 1
export PIP_DISABLE_PIP_VERSION_CHECK := 1

.PHONY: help setup test lint data baselines train run-all evaluate eval figures paper reproduce

help:
	$(info Phase 0 targets are setup, test and lint.)
	$(info Planned pipeline targets are data, baselines, train, run-all, evaluate (eval), figures, paper and reproduce.)

setup:
	"$(PYTHON)" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 'Use CPython 3.11 in a virtual environment')"
	"$(PYTHON)" -m pip install pip==25.3
	"$(PYTHON)" -m pip install --requirement requirements.txt
	"$(PYTHON)" -m pip check

test:
	"$(PYTHON)" -m pytest -q tests

lint:
	"$(PYTHON)" -m ruff check src scripts data/scripts tests
	"$(PYTHON)" -m ruff format --check src scripts data/scripts tests

data:
	"$(PYTHON)" data/scripts/download_data.py --config "$(CONFIG)"

baselines:
	"$(PYTHON)" scripts/run_baseline.py --config "$(CONFIG)" --all

train:
	"$(PYTHON)" scripts/run_ha_rag.py --config "$(CONFIG)" --train

# The policy needs baseline Recall@10 on the development partitions before fitting.
run-all:
	$(MAKE) baselines
	$(MAKE) train
	"$(PYTHON)" scripts/run_ha_rag.py --config "$(CONFIG)" --all
	"$(PYTHON)" scripts/run_ablation.py --config "$(CONFIG)" --all

evaluate:
	"$(PYTHON)" scripts/run_significance.py --config "$(CONFIG)"

eval: evaluate

figures:
	"$(PYTHON)" scripts/make_figures.py --config "$(CONFIG)"

paper:
	$(LATEXMK) -cd -pdf -interaction=nonstopmode -halt-on-error paper/main.tex

# One stage must finish before the next can consume its artifacts, even with -j.
reproduce:
	$(MAKE) setup
	$(MAKE) test
	$(MAKE) data
	$(MAKE) run-all
	$(MAKE) evaluate
	$(MAKE) figures
	$(MAKE) paper

# Optional convenience Makefile for Underwater Image Enhancement.
# Every target has a cross-platform Python equivalent documented in README.md.

PYTHON ?= python

.PHONY: test lint format splits synthetic help

help:
	$(PYTHON) -m uie --help

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests scripts

format:
	$(PYTHON) -m ruff format src tests scripts

splits:
	$(PYTHON) -m uie splits --seed 42 --data-root data/raw/UIEB

synthetic:
	$(PYTHON) scripts/make_synthetic.py --output-dir data/synthetic --seed 42


# FoodoBERT Project Makefile
# Works on macOS, Linux, and Windows (with make installed)

.PHONY: install install-dev install-ci setup demo test lint format notebook clean help kg-check kg-check-full

# Default target
help:
	@echo "FoodoBERT Development Commands"
	@echo "==============================="
	@echo "make setup        - Create .venv and install light CI dependencies"
	@echo "make demo         - Run the ontology reasoner demo (needs Java)"
	@echo "make install      - Create venv and install core dependencies"
	@echo "make install-dev  - Install with dev tools (pytest, ruff)"
	@echo "make install-gpu  - Install with GPU extras (pykeen, faiss)"
	@echo "make test         - Run test suite"
	@echo "make lint         - Check code style with ruff"
	@echo "make format       - Auto-format code with ruff"
	@echo "make notebook     - Launch JupyterLab"
	@echo "make clean        - Remove caches and temp files"
	@echo "make check        - Run lint + tests"
	@echo "make kg-check     - Run reasoner, competency questions and SHACL on the sample KG"
	@echo "make kg-check-full - Same on the full kg.nt (all 37 CQs)"

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements-ci.txt
demo:
	$(PYTHON) -m src.kg.reasoning
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

install-gpu:
	pip install -e ".[gpu]"

install-all:
	pip install -e ".[all]"

test:
	pytest tests/ -v --tb=short

lint:
	ruff check .

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

notebook:
	jupyter lab

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .coverage htmlcov/ 2>/dev/null || true

check: lint test
PYTHON ?= .venv/bin/python
KG ?= knowledge_graph/triples/sample_kg.nt
KG_FULL ?= knowledge_graph/triples/kg.nt
kg-check:
	$(PYTHON) -m src.kg.reasoning
	$(PYTHON) -m src.kg.cq_tests --kg $(KG) --sample --out /tmp/cq_results_sample.json
	$(PYTHON) -m src.kg.validate --kg $(KG)

# needs the full 3K-recipe kg.nt (not in the repo) and about 1 GB of RAM
kg-check-full:
	$(PYTHON) -m src.kg.reasoning
	$(PYTHON) -m src.kg.cq_tests --kg $(KG_FULL)
	$(PYTHON) -m src.kg.validate --kg $(KG_FULL)

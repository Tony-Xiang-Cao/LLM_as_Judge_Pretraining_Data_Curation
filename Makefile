.PHONY: help install dev test lint dataset experiments figures docx all clean

help:
	@echo "make install      - install the core package (no third-party deps)"
	@echo "make dev          - install with dev extras (pytest, ruff)"
	@echo "make test         - run the test suite"
	@echo "make lint         - run ruff"
	@echo "make dataset      - generate the mini-curation benchmark + taxonomy"
	@echo "make experiments  - run method comparison + ablation"
	@echo "make figures      - render all SVG figures"
	@echo "make docx         - render paper/paper.md to paper/paper.docx"
	@echo "make all          - dataset + experiments + figures"

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts

dataset:
	python scripts/generate_dataset.py

experiments:
	python scripts/run_experiments.py
	python scripts/run_ablation.py

figures:
	python scripts/make_figures.py

docx:
	pip install -e ".[docx]"
	python scripts/build_docx.py

all: dataset experiments figures

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

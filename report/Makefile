PYTHON ?= ../.venv/bin/python
LATEX ?= pdflatex
OUTPUT_DIR ?= ../artifacts/report
RESULTS_CONFIG ?= experiments.toml

.PHONY: pdf tables

# Tracked aggregate tables allow PDF builds without local data/model artifacts.
pdf:
	mkdir -p "$(OUTPUT_DIR)"
	$(LATEX) -interaction=nonstopmode -halt-on-error -output-directory="$(OUTPUT_DIR)" draft.tex
	$(LATEX) -interaction=nonstopmode -halt-on-error -output-directory="$(OUTPUT_DIR)" draft.tex

# Refresh only when the configured experiment artifacts exist locally.
tables:
	$(PYTHON) collect_results.py --config "$(RESULTS_CONFIG)"

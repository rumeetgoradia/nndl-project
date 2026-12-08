PYTHON ?= ../.venv/bin/python
LATEX ?= pdflatex
OUTPUT_DIR ?= ../output/pdf
SOURCE ?= main.tex
JOBNAME ?= report
RESULTS_CONFIG ?= experiments.toml

.PHONY: pdf tables

# Tracked aggregate tables allow PDF builds without local data/model artifacts.
pdf:
	mkdir -p "$(OUTPUT_DIR)"
	$(LATEX) -interaction=nonstopmode -halt-on-error -output-directory="$(OUTPUT_DIR)" -jobname="$(JOBNAME)" "$(SOURCE)"
	$(LATEX) -interaction=nonstopmode -halt-on-error -output-directory="$(OUTPUT_DIR)" -jobname="$(JOBNAME)" "$(SOURCE)"

# Refresh only when the configured experiment artifacts exist locally.
tables:
	$(PYTHON) collect_results.py --config "$(RESULTS_CONFIG)"

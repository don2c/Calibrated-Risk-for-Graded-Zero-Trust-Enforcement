#!/usr/bin/env bash
# Regenerate the LaTeX macros, machine-readable tables, plots and consistency report.
source scripts/common.sh
$PY src/make_numbers.py
$PY src/make_plots.py
$PY src/export_tables.py
$PY src/verify_artifact.py

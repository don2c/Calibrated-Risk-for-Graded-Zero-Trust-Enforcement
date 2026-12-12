"""Central path configuration. Every path can be overridden with an environment variable.

  HTTA_RAW      raw dataset root (see data/README.md for the expected layout)
  HTTA_DATA     processed arrays written by prep.py
  HTTA_RESULTS  run outputs (metrics JSON, logs, predictions, checkpoints)
  HTTA_FIGURES  figures and the LaTeX macro file written by make_plots.py / make_numbers.py
  HTTA_TABLES   machine-readable tables written by export_tables.py
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("HTTA_RAW", os.path.join(ROOT, "data", "raw"))
DATA = os.environ.get("HTTA_DATA", os.path.join(ROOT, "data", "processed"))
RESULTS = os.environ.get("HTTA_RESULTS", os.path.join(ROOT, "results", "runs"))
FIGURES = os.environ.get("HTTA_FIGURES", os.path.join(ROOT, "figures"))
TABLES = os.environ.get("HTTA_TABLES", os.path.join(ROOT, "results", "tables"))

UNSW_DIR = os.path.join(RAW, "unsw-nb15")                      # UNSW-NB15_1..4.csv + NUSW-NB15_features.csv
DDOS_FULL_0112 = os.path.join(RAW, "cicddos2019", "CSV-01-12")  # official CSVs, training day
DDOS_FULL_0311 = os.path.join(RAW, "cicddos2019", "CSV-03-11")  # official CSVs, testing day
DDOS_0112 = os.path.join(RAW, "cicddos2019_0112_sampled")       # written by sample_cicddos2019.py
DDOS_0311 = os.path.join(RAW, "cicddos2019_0311_sampled")
MANIFESTS = os.path.join(ROOT, "data", "manifests")

for _d in (DATA, RESULTS, FIGURES, TABLES):
    os.makedirs(_d, exist_ok=True)

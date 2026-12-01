# Strategic Data Analytics: Code Companion (R + Python)

Runnable code for the methods in the Strategic Data Analytics Cheat Sheet (7S Edition).
Every module exists twice, `R/NN_name.R` and `python/NN_name.py`, with matching sections.

## Quick start
1. Open this folder as an RStudio project (`analytics-companion.Rproj`) or in VS Code.
2. Python: `pip install -r requirements.txt`. R: run `R/00_setup.R` once.
3. `python generate_data.py` creates the shared CSVs in `data/` (already included).
4. Run module 01 first (it writes `data/customers_clean.csv`), then any module.
5. Everything at once: `python run_all.py` (Python) or `targets::tar_make()` (R pipeline example).

Tests: `pytest -q python/tests` and `testthat::test_dir("R/tests/testthat")`.
Reports: `quarto render R/23_report.qmd -P region:West` (same for python/).

## Testing status
Python modules were run end to end on Python 3.13 with the versions in requirements.txt.
R modules mirror them using current CRAN interfaces but were not executed in the build
environment; run each once and pin versions with `renv::snapshot()`.

All data are synthetic. No real customer information is included.

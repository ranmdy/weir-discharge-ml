# Weir discharge coefficient, refit with ML

My undergrad thesis fitted a single discharge-coefficient relation to flume runs over a weir. This project goes back to that data and asks two things: does a data-driven Cd model (Gaussian process, gradient boosting) actually beat the classical relation once it's tested on runs it hasn't seen, and how honest are the uncertainty bands each method gives.

Work in progress. The pipeline is written, the thesis data isn't in yet.

## Running it

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/run_all.py
```

`run_all.py` reads `data/weir_runs.csv` (column spec in `data/README.md`) and writes every table to `paper/tables/` and every figure to `paper/figures/`. Nothing in the paper is typed in by hand.

## Layout

- `data/` lab data, raw sheets in `data/raw/`
- `src/weir.py` the weir equation, measured Cd, dimensionless inputs
- `src/models.py` refit linear Cd, Gaussian process, gradient boosting with CV+ intervals
- `src/run_all.py` cross-validation, scoring, figures
- `notes/` working notes and `errors.md`
- `paper/` the write-up

## Assumptions so far

Water at 20 C if the sheets don't give a temperature (only affects the Reynolds-number input). Cd is defined through the plain rectangular weir equation Q = Cd (2/3) sqrt(2g) b H^1.5 with the measured head, no effective-head correction, so it lines up with how the thesis reported it. If the thesis used Kindsvater-Carter effective head and width, that changes.

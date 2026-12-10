# Weir discharge coefficient, refit with ML and honest intervals

My B.Eng. thesis (Ekiti State University, 2024) measured flow over a semicircular broad-crested weir model and fitted a discharge coefficient to it. I came back to it wanting to do the job properly: refit Cd with machine learning, put real uncertainty bands on it, and write it up as a short journal-style paper.

That plan ran into the data. The thesis has 10 runs over one weir, the depths were read from the channel bed, and the crest height was never written down, so there's no head over the crest and nothing for a multi-input model to learn from. So the project has two parts:

1. **The ML refit**, done on an open data set that can actually carry it: 440 tilting-weir runs published by Pugh et al. (Colorado State / INRAE, CC0). A Gaussian process and gradient boosting with CV+ intervals go up against the Kindsvater-Carter relation and a least-squares refit, tested on held-out runs, held-out weir configurations and a different flume.
2. **The thesis as a case study**: what those 10 runs can and can't tell you about Cd once you admit the crest height is unknown, and what a repeat study has to measure.

The paper draft is [`paper/paper.md`](paper/paper.md) (built to `paper/paper.docx` and `paper/paper.html`).

## What came out

The short version: ML looks great until you test it on a weir it hasn't seen.

Scores are on discharge, out of sample (full table in `paper/tables/table2_cv_scores.csv`):

| test | model | MAPE Q | 95% interval coverage | interval width |
|---|---|---|---|---|
| random 5-fold | Kindsvater-Carter | 4.40% | - | - |
| random 5-fold | linear refit (H/P, cos θ) | 1.50% | 94.8% | 7.3% of Q |
| random 5-fold | Gaussian process | 0.53% | 93.2% | 2.7% |
| random 5-fold | boosting + CV+ | 0.67% | 96.3% | 3.9% |
| leave one configuration out | linear refit | 1.64% | 89.5% | 7.3% |
| leave one configuration out | Gaussian process | 2.45% | 67.7% | 9.9% |
| leave one configuration out | boosting + CV+ | 1.81% | 65.0% | 3.8% |
| train 0.3 m flume, predict 1 m flume | linear refit | 1.31% | 97.2% | 7.7% |
| train 0.3 m flume, predict 1 m flume | Gaussian process | 2.62% | 39.3% | 4.2% |
| train 0.3 m flume, predict 1 m flume | boosting + CV+ | 2.12% | 52.3% | 3.1% |

On random splits the GP is three times more accurate than the two-parameter refit, and its intervals are honest. Hold out a whole weir configuration, or switch flumes, and both ML models get worse than the refit. Worse, their "95%" intervals mostly catch only 40-70% of the runs (one case gets to 85%). The errors on a held-out configuration aren't scatter, they're a constant 1-5% offset for that whole set-up (Figure 2 in the paper). The two repeat set-ups in the data (same angle and plate, different day) disagree by about 0.01 in Cd on their own, which is the same size as the held-out error. So the limit is set-up to set-up variation, not how flexible the model is.

The refit I'd actually use for this weir design is `Cd = 0.562 + 0.113 H/P + 0.068 cos(theta)` (with the Kindsvater-Carter effective head), about 2% error on a new configuration with a ±3.6% band. Kindsvater-Carter itself overpredicts the vertical plates in this data by 2-3%.

For my thesis runs, there's no defensible Cd. With the crest height unknown, the best single fit puts the crest at 70.5 mm and Cd at 0.060, still far from the ~1 you'd expect for a curved crest. Pushing Cd towards 1 needs heads of 4-12 mm, where a 1 mm reading error swings Cd by 20-30%. The critical-depth check says the crest would have to sit at 92 mm in run 1 and 99 mm in run 10, which can't be true for one fixed weir. So either the drain-down discharge is too low, or the bed-referenced depths are off by millimetres, or both. The paper ends with the measurement list a repeat study needs.

## Data and credits

**Tilting weir data.** Pugh, J. E., Venayagamoorthy, S. K., Gates, T. K., Berni, C. and Rastello, M. (2023). *Data for: A novel and enhanced calibration of the tilting weir as a flow measurement structure.* Dryad, doi:10.5061/dryad.xksn02vn4, mirrored on Zenodo (record 10431814). CC0 1.0. The file is in `data/raw/pugh2023/` exactly as downloaded (22 kB). The experiments are written up in Pugh et al. (2024), J. Hydraulic Eng. 150(2), 04023064. All credit for the measurements goes to them. I only reanalysed the published file.

**Thesis data.** Adaramodu, R. O. (2024). *Experimental investigation of flow characteristics over semicircular broad-crested weir models.* B.Eng. thesis, Dept. of Civil Engineering, Ekiti State University (supervisor Dr. Toyin Omotoso). The runs were done in the flume at Landmark University, Omu-Aran. Tables 4.1 and 4.3 are in `data/raw/weir_runs.csv`, and `data/raw/WEIR_THESIS_DATA.txt` is my summary of what was and wasn't recorded.

Column details for both are in [`data/README.md`](data/README.md).

## Running it

Python 3.12. Everything is plain numpy / pandas / scipy / scikit-learn / matplotlib.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/prepare_data.py
.venv/bin/python src/run_all.py
.venv/bin/python src/thesis_case.py
```

`prepare_data.py` turns the raw Pugh file into `data/tilting_weir_runs.csv`. `run_all.py` does all the cross-validation and writes the tables in `paper/tables/` and figures 1-4 in `paper/figures/`. It took about 18 minutes here on a busy machine, almost all of it Gaussian process fits. `run_all.py --reuse` redraws the tables and figures from the saved predictions in a few seconds. `thesis_case.py` writes Table 3 and Figure 5. The numbers quoted in the paper and below are copied from those CSVs, nothing is typed in from elsewhere. To rebuild the paper (needs pandoc):

```
cd paper && pandoc paper.md -o paper.docx && pandoc paper.md -s --mathjax -o paper.html
```

## Layout

```
data/           raw files as downloaded / transcribed, plus the cleaned tilting weir table
src/weir.py     weir equation, Kindsvater-Carter, Reynolds number
src/models.py   linear refit, Gaussian process, boosting with CV+
src/prepare_data.py, run_all.py, thesis_case.py
notebooks/      first_look.py, the hand check of the thesis numbers I did before anything else
notes/          errors.md (dev diary of everything that broke), data_notes.md, last_run.log
paper/          paper.md, figures/, tables/
```

## Assumptions

These are mine, not the data's:

- Tilting weirs are full width (B = b). The data file has no channel width, but the paper's 0.3 m and 1 m flumes match the two crest lengths.
- Water at 20 C for both data sets. Neither recorded it. It only affects the Reynolds number input.
- Kindsvater-Carter k_h = 0.003 ft from the USBR manual, k_b = 0 (it's only given as a graph, and it's small for a full-width weir).
- The stated instrument accuracies (h +-1 mm, Q +-0.3 L/s) are read as bounds of a uniform error when I work out the noise floor.
- For the thesis: the crest height is unknown, so every Cd is conditional on an assumed P (40-95 mm range). Depth reading error of +-0.5 or +-1 mm and +-5% on Q are guesses, since the thesis records neither.

## Limitations

The tilting weir data is 15 set-ups in two flumes. Crest height is tied to angle (one plate per flume), so nothing here says much about other plate lengths. I didn't tune either ML model. Tuning might help on random splits, but it won't touch the set-up offsets that dominate the held-out error. I only ran 2 repeats of the random 5-fold, because the machine was shared and the GP fits were slow. I couldn't get the coefficients of Pugh et al.'s own head correction (paywalled), so I don't compare against it. That's the obvious next step. The thesis analysis can show the spread of possible Cd, not the true value.

## References

Full list in the paper. The ones the code depends on:

- Pugh, J. E., Venayagamoorthy, S. K., Gates, T. K., Berni, C. and Rastello, M. (2024). A novel and enhanced calibration of the tilting weir as a flow measurement structure. J. Hydraulic Eng. 150(2), 04023064. doi:10.1061/JHEND8.HYENG-13796. Data: doi:10.5061/dryad.xksn02vn4
- Kindsvater, C. E. and Carter, R. W. (1959). Discharge characteristics of rectangular thin-plate weirs. Trans. ASCE 124, 772-801. Coefficients as given in USBR (2001) *Water Measurement Manual*, 3rd ed. rev., ch. 7 (Table 7-1, k_h = 0.003 ft)
- Barber, R. F., Candès, E. J., Ramdas, A. and Tibshirani, R. J. (2021). Predictive inference with the jackknife+. Annals of Statistics 49(1), 486-507 (CV+ intervals)
- Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics 29(5), 1189-1232
- JCGM 100:2008 and JCGM 101:2008 (GUM and its Monte Carlo supplement), for the noise floor and the thesis error propagation

Every reference in the paper was checked against the publisher, DOI or catalogue record before it went in. Where I could only see the abstract, I've only cited what the abstract says.

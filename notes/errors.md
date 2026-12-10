# Errors and snags

Running log of everything that broke while building this. Newest at the bottom.

## 2026-12-09

**pip install hung for 5+ minutes.** First `uv pip install numpy pandas scipy scikit-learn matplotlib` into a fresh 3.12 venv just sat there and got killed by the shell timeout. A curl to pypi.org took 30 s to pull about 1.2 MB, so the connection was crawling, not blocked. Tried `--offline` to install only from the uv cache: numpy/scipy/sklearn/matplotlib were cached for cp312 but pandas 3.1.2 wasn't, so offline resolution failed. Also tried 3.11, 3.13 and 3.14 venvs offline, worse (resolver found only ancient wheels). Fix: went back to 3.12 and ran a normal online install with `UV_HTTP_TIMEOUT=600` in the background so it only had to download what the cache was missing.

**No LaTeX on this machine.** `pdflatex` and `tectonic` aren't installed, only pandoc. Open: either write the paper in markdown and build the PDF with pandoc + a PDF engine, or install tectonic later. Not blocking the analysis.

**The thesis data doesn't fit the pipeline I wrote.** I'd written `src/` for the usual case: sharp-crested weir, several geometries, head measured above the crest, inputs H/P and b/B. The real data is 10 runs over one semicircular broad-crested model, with y0 read from the channel bed and no crest height, radius or crest length recorded. So there is no H, no H/P, and b/B = 1 in every run. A Cd model with H/P inputs and leave-one-weir-out CV can't be built from it. Open, the project needs rescoping (see `notes/data_notes.md`).

**Thesis Cd values look wrong by a factor of 30-50.** Mean Cd 0.023 against ~1 for curved crests in the literature. First-look check in `notebooks/first_look.py`:
- Critical depth from the measured q is 2.7-3.6 mm, so if Qa is right the head over a broad crest should only be about 1.5 yc = 4-5 mm.
- Fitting Q = Cd 1.705 b (y0 - P)^1.5 with P free gives P = 70 mm and a flat Cd of about 0.06. Best fit, but still nowhere near 1.
- Forcing Cd near 1 needs P around 92 mm, and then Cd swings from 1.0 to 0.28 across the runs, because the head is only 4-12 mm and a 1 mm error in reading y0 is 10-25% of it.
So the rating-curve shape and the absolute level can't both be right with one P and one sensible Cd. The two suspects are the drain-down discharge method (Qa too low) and the bed-referenced depth. Still open, it's a data limitation, not something code can fix.

## 2026-12-10

**Rescoped.** Told the thesis data can't carry the ML part, I decided to bring in a published dataset and keep the thesis runs as a separate case study. Looked at VAMONOS (Zenodo 5062766, 2.4 GB, mostly free-surface grids, not rating data), the Mendeley sediment-weir set (no file list readable, no paper yet) and the Pugh et al. tilting weir data (Zenodo 10431814 / Dryad, CC0, 440 head-discharge runs, 15 set-ups, two flumes). Went with Pugh: small, clean, documented accuracies, and a published JHE paper to compare against.

**Install finally went through** with the online install in the background (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, scipy 1.18.1, matplotlib 3.11.2). Session restarted halfway, so the first background install never reported back and I had to run it again.

**Rehbock coefficients unverified, dropped.** I'd put `0.611 + 0.08 H/P` in `weir.py` from memory and couldn't find a source I could actually read that confirms it. Swapped to Kindsvater-Carter, which I could check: USBR Water Measurement Manual ch. 7 gives Ce = 3.220 + 0.4000 h1/p (ft^0.5/s) for L/B = 1 and kh = 0.003 ft. Divided by 2/3 sqrt(2g) in ft units that's 0.602 + 0.075 h/p. kb for L/B = 1 is on a figure I couldn't read, so I left it out. On a 0.3 m crest it's a fraction of a percent anyway, noted as an assumption.

**Kindsvater-Carter year mix-up.** Different sources cite 1957 (J. Hydraulics Div.) and 1959 (Trans. ASCE 124, 772-801). The USBR manual cites 1959 and the Trans. ASCE DOI resolves, so I cite that one.

**Flume width not in the dataset.** The CSV gives crest length b but not channel width. The paper abstract says a 0.3 m and a 1 m flume, which match the two b values, so I've set B = b (full-width weirs). Assumption.

**5 exact duplicate rows** in the tilting weir file (same experiment, h and Q). Probably repeat readings at the same valve setting. Kept them, they're real observations, but they make random K-fold slightly optimistic since a duplicate can sit on both sides of a split. The leave-one-configuration-out test doesn't have that problem.

**Crest height and angle are tied together.** Each flume used one plate, so P = plate length x sin(theta) (0.15 m at EFML, 0.126 m at HHLab). H/P and theta aren't independent in this data, so the models can't fully separate the two effects. Not a bug, but it limits what the GP curves mean outside the tested combinations.

**CV run crawled.** First full run (5x5 repeated K-fold, GP with 3 restarts) did about 4 CPU-minutes in 17 minutes of wall time. The machine's load average was ~117 on 10 cores because of the other project sessions running at the same time, and output was stuck behind `| tail` so I couldn't see progress. Killed it, cut to 5x2 repeats and 2 GP restarts, capped BLAS threads at 2, and ran with `python -u` logging to `notes/last_run.log`.

**GP length scale hit its upper bound.** sklearn ConvergenceWarning in one CV fold: the H/P length scale went to the 1000 bound, so in that fold the GP decided H/P didn't matter. That's the H/P vs angle confounding again (within a flume, angle almost fixes P). Left the bound where it is. The fit on all data has sensible length scales (2.48, 0.25, 1.77 for H/P, theta, log Re), so it's a symptom of the data, not something to tune away.

**Results not what I expected.** I assumed the GP would win everywhere. It does on random K-fold (0.53% MAPE), but on held-out configurations it drops to 2.45% and its 95% intervals cover 68%, and in the flume-to-flume test 39%. Checked it wasn't a bug: the per-configuration errors are constant offsets per set-up (Figure 2), the repeat set-ups D/E differ by about 0.01 in Cd on their own, and the linear refit's OLS interval covers fine because its residual variance pools those offsets. So it's a real result, and it became the main point of the paper.

**Parity plot was useless.** Everything sat on the 1:1 line because Q spans 1-84 L/s. Swapped Figure 2 for % error in Q vs head, which shows the per-configuration bands. Added `--reuse` to `run_all.py` so I could redraw without rerunning the 18-minute CV.

**Caught a few of my own wrong numbers in the draft.** Had written that the ML intervals cover "39-68%" on unseen data, but the GP gets 85% going HHLab -> EFML. Also "9 distinct angles" (that's only the EFML flume, there are 12 overall), "set-up offset 1-3%" (Figure 2 shows up to ~5%) and "differ by up to 0.010" (the E vs D direction gives 0.011). Fixed all of them against the CSVs.

**No LaTeX still.** Paper is markdown with pandoc math, built to `paper.docx` and `paper.html` with pandoc 3.9. No PDF engine on this machine. Open if a PDF is needed: install tectonic, or open the docx and export.

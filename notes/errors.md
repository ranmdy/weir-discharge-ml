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

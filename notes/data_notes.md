# Data notes

Source: my B.Eng. thesis (Adaramodu 2024, Ekiti State University), Tables 4.1-4.4. Raw copy in `data/raw/` with my own summary `WEIR_THESIS_DATA.txt`.

What there is: 10 free-flow runs over one semicircular broad-crested model spanning the full 0.300 m flume (b = B). Per run, upstream depth y0 and downstream depth yd, both from the channel bed, and a volumetric discharge Qa from the hydraulic bench drain-down. Qa is only 0.13-0.20 L/s in a flume rated for 30 L/s.

What there isn't: crest height P, crest radius R, crest length, head over the crest, bed slope, instrument type and reading accuracy, water temperature.

What that means: Cd can't be computed from measured quantities without assuming P. First look (`notebooks/first_look.py`) says the best-fit P is about 70 mm but gives Cd about 0.06, and the P needed for Cd near 1 (about 92 mm) leaves heads of 4-12 mm, where a 1 mm depth reading error is 10-25% of the head. Any P I use has to be labelled as assumed and run as a sensitivity range, never a single value.

Tilting weir data (the ML part) is described in `data/README.md`. The one thing worth repeating here: P and the plate angle move together in that data (one plate per flume, P = plate length x sin theta), so "effect of H/P" and "effect of angle" are partly the same thing as far as any model fitted to it can tell.

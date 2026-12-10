# Data

Two separate data sets live here. They are different weirs and are never mixed in one model.

## Tilting weir runs (Pugh et al.), used for the ML part

`raw/pugh2023/jhe_pugh_etal_2023_data.csv` and its `README.md` are the files exactly as downloaded on 2026-12-09 from Zenodo record 10431814 (mirror of Dryad, doi:10.5061/dryad.xksn02vn4). Licence CC0 1.0. MD5 of the CSV is 29b11a4a70358d6085e36857a62bc274.

440 head-discharge readings over sharp-crested weir plates tilted at 25.7 to 90 degrees, 11 set-ups in a 0.3 m flume at the Environmental Fluid Mechanics Lab, Colorado State University (EFML) and 4 in a 1 m flume at INRAE Lyon (HHLab). Per the authors' README, h is measured 0.8 m upstream relative to the crest, accuracy +-0.001 m, and Q has an accuracy of +-0.0003 m3/s.

Credit: Pugh, J. E., Venayagamoorthy, S. K., Gates, T. K., Berni, C. and Rastello, M. The paper is in J. Hydraulic Eng. 150(2), 04023064 (2024).

`tilting_weir_runs.csv` is made from the raw file by `src/prepare_data.py`. It's the same rows plus the derived columns: Cd (Kindsvater-Carter effective head), H/P, cos(theta), a head-based Reynolds number at an assumed 20 C, and a `config` label (facility + angle) used to group repeat set-ups in cross-validation. I set channel width B = b because the paper describes a 0.3 m and a 1 m flume, which match the two crest lengths.

## My thesis runs, used for the case study

`raw/weir_runs.csv` is Tables 4.1 and 4.3 of my B.Eng. thesis (Adaramodu 2024, Ekiti State University): 10 free-flow runs over one semicircular broad-crested model across the full 0.300 m flume at Landmark University. `raw/WEIR_THESIS_DATA.txt` is my own summary of what the thesis does and doesn't record.

Columns: y0 and yd are upstream and downstream depths measured from the channel bed (m), Qa is the volumetric discharge from the bench drain-down (m3/s), V the approach velocity, Cd_thesis the coefficient as reported, then q, velocity head, Fr0, yc and Frd as in Table 4.3. The P, hu and temp_C columns are empty on purpose. Crest height, head over the crest and water temperature were never recorded, and I'm not filling them in.

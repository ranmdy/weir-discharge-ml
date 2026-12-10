# Data

`weir_runs.csv` is the cleaned lab data from my thesis, one row per run. The original sheets go in `raw/` untouched; whatever converts them into `weir_runs.csv` lives in `src/` so it can be re-run.

Columns (SI units, the loader refuses obvious mm or L/s):

| column | meaning |
|---|---|
| run_id | run label from the lab sheet |
| weir_id | which weir set-up (plate, crest height). Optional, built from b and P if missing |
| H_m | head above the crest, measured upstream of the drawdown, m |
| Q_m3s | measured discharge, m3/s |
| b_m | crest / notch width, m |
| B_m | channel width, m |
| P_m | crest height above the channel bed, m |
| water_temp_C | water temperature, C. Optional, 20 C assumed if missing |

Anything else (where H was read, how Q was measured, the error of each instrument) is written up in `../notes/data_notes.md` because the uncertainty analysis depends on it.

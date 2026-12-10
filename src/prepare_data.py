# Turns the Pugh et al. (2023) Dryad/Zenodo file into data/tilting_weir_runs.csv
#   .venv/bin/python src/prepare_data.py
from pathlib import Path

import numpy as np
import pandas as pd

from weir import KH, cd_from_q, head_reynolds

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pugh2023" / "jhe_pugh_etal_2023_data.csv"
OUT = ROOT / "data" / "tilting_weir_runs.csv"


def load_raw(path=RAW):
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "experiment": raw["Experiment"],
        "facility": raw["location"],
        "date": raw["date"],
        "theta_deg": raw["theta (degrees)"],
        "P_m": raw["p (m)"],
        "b_m": raw["b (m)"],
        "H_m": raw["h (m)"],
        "Q_m3s": raw["Q (m^3/s)"],
    })
    bad = df.isna().any(axis=1) | (df["H_m"] <= 0) | (df["Q_m3s"] <= 0)
    if bad.any():
        print(f"dropping {bad.sum()} rows with missing or non-positive values")
        df = df[~bad]
    return df.reset_index(drop=True)


def add_features(df, temp_c=20.0):
    df = df.copy()
    # the paper's abstract gives a 0.3 m and a 1 m flume, which match the two crest lengths,
    # so I'm treating every weir as full width (b = B). Assumption, noted in the README.
    df["B_m"] = df["b_m"]
    # temperature isn't in the dataset, 20 C assumed. Only shifts log_Re by a constant.
    df["water_temp_C"] = temp_c
    df["He_m"] = df["H_m"] + KH
    df["Cd"] = cd_from_q(df["Q_m3s"], df["b_m"], df["He_m"])
    df["H_over_P"] = df["H_m"] / df["P_m"]
    df["cos_theta"] = np.cos(np.radians(df["theta_deg"]))
    df["log_Re"] = np.log10(head_reynolds(df["H_m"], df["water_temp_C"]))
    # set-ups that share facility and angle (D/E and F/G) are repeats, so they go in one CV group
    df["config"] = df["facility"] + "_" + df["theta_deg"].map("{:.1f}".format)
    return df


if __name__ == "__main__":
    df = add_features(load_raw())
    df.to_csv(OUT, index=False, float_format="%.6g")
    print(f"wrote {len(df)} runs, {df['config'].nunique()} configurations -> {OUT.relative_to(ROOT)}")
    print(df.groupby("facility")[["Cd", "H_m", "Q_m3s"]].describe().T.round(4))

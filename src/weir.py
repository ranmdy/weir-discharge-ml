import numpy as np
import pandas as pd

G = 9.81

REQUIRED = ["H_m", "Q_m3s", "b_m", "B_m", "P_m"]


def load_runs(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    # a thesis table in mm or L/s would silently give Cd around 0.02 or 30, so check scale
    if df["H_m"].max() > 2.0 or df["P_m"].max() > 5.0:
        raise ValueError("H_m / P_m look like they are not in metres")
    if df["Q_m3s"].max() > 5.0:
        raise ValueError("Q_m3s looks like it is not in m3/s")

    if "weir_id" not in df.columns:
        df["weir_id"] = (df["b_m"].round(4).astype(str) + "_" + df["P_m"].round(4).astype(str))
    if "water_temp_C" not in df.columns:
        # assumption, see README
        df["water_temp_C"] = 20.0

    df["Cd"] = measured_cd(df)
    return add_features(df)


def measured_cd(df):
    # Q = Cd * 2/3 * sqrt(2g) * b * H^1.5, the plain rectangular weir equation
    return df["Q_m3s"] / (2 / 3 * np.sqrt(2 * G) * df["b_m"] * df["H_m"] ** 1.5)


def water_viscosity(temp_c):
    # kinematic viscosity of water, m2/s. Fit to standard table values, good to ~1% for 0-40 C
    return 1.792e-6 / (1 + 0.0337 * temp_c + 0.000221 * temp_c**2)


def add_features(df):
    df = df.copy()
    df["H_over_P"] = df["H_m"] / df["P_m"]
    df["b_over_B"] = df["b_m"] / df["B_m"]
    df["H_over_b"] = df["H_m"] / df["b_m"]
    # head-based Reynolds number, only matters at low heads where viscosity and surface tension bite
    nu = water_viscosity(df["water_temp_C"])
    df["log_Re"] = np.log10(np.sqrt(G * df["H_m"]) * df["H_m"] / nu)
    return df


def discharge_from_cd(cd, df):
    return cd * 2 / 3 * np.sqrt(2 * G) * df["b_m"].to_numpy() * df["H_m"].to_numpy() ** 1.5


def rehbock_cd(h_over_p):
    # textbook Rehbock form for a suppressed sharp-crested weir
    # TODO: check the coefficients against the original/Bos (1989) before quoting them in the paper
    return 0.611 + 0.08 * h_over_p

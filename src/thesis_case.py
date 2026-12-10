# What my B.Eng. thesis runs (semicircular broad-crested weir, 10 runs) can and can't say about Cd.
# Crest height P was never recorded, so every Cd here is conditional on an assumed P.
#   .venv/bin/python src/thesis_case.py
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from weir import G

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "weir_runs.csv"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"

B = 0.300
# Qt = 1.705 b H^1.5 as in the thesis, i.e. critical flow over a broad crest with Cd = 1
BROAD_CREST = (2 / 3) ** 1.5 * np.sqrt(G)

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def load():
    raw = pd.read_csv(RAW)
    return pd.DataFrame({"run": raw["run"], "y0": raw["y0_m"], "yd": raw["yd_m"],
                         "Q": raw["Qa_m3s"], "Cd_thesis": raw["Cd_thesis"]})


def cd_for(df, p):
    head = df["y0"] - p
    return df["Q"] / (BROAD_CREST * B * head**1.5)


def best_p(df, grid):
    # one constant Cd for all runs, P picked to give the least squared error in Q
    sse = []
    for p in grid:
        x = BROAD_CREST * B * (df["y0"] - p) ** 1.5
        c = (x * df["Q"]).sum() / (x * x).sum()
        sse.append(((df["Q"] - c * x) ** 2).sum())
    sse = np.array(sse)
    return grid[np.argmin(sse)], sse


def monte_carlo(df, p, depth_err, q_rel_err, n=20000, seed=0):
    # uniform reading error on y0 and relative error on Q, both assumed (thesis gives neither)
    rng = np.random.default_rng(seed)
    y0 = df["y0"].to_numpy()[None, :] + rng.uniform(-depth_err, depth_err, (n, len(df)))
    q = df["Q"].to_numpy()[None, :] * (1 + rng.uniform(-q_rel_err, q_rel_err, (n, len(df))))
    head = np.clip(y0 - p, 1e-4, None)
    cd = q / (BROAD_CREST * B * head**1.5)
    return np.median(cd, axis=0), np.percentile(cd, 2.5, axis=0), np.percentile(cd, 97.5, axis=0)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    df = load()

    q_unit = df["Q"] / B
    df["yc_mm"] = 1000 * (q_unit**2 / G) ** (1 / 3)
    df["implied_head_mm"] = 1.5 * df["yc_mm"]

    grid = np.arange(0.040, 0.0955, 0.0005)
    p_fit, sse = best_p(df, grid)
    cd_fit = cd_for(df, p_fit)
    print(f"best single P = {1000 * p_fit:.1f} mm, Cd there {cd_fit.mean():.3f} (CV {100 * cd_fit.std() / cd_fit.mean():.1f}%)")

    rows = []
    for p in [0.050, 0.070, 0.080, 0.085, 0.090, 0.092]:
        cd = cd_for(df, p)
        heads = 1000 * (df["y0"] - p)
        for depth_err in [0.0005, 0.001]:
            med, lo, hi = monte_carlo(df, p, depth_err, 0.05)
            rows.append({
                "assumed_P_mm": 1000 * p, "head_range_mm": f"{heads.min():.0f}-{heads.max():.0f}",
                "Cd_mean": cd.mean(), "Cd_min": cd.min(), "Cd_max": cd.max(),
                "depth_err_mm": 1000 * depth_err,
                "median_95pct_band_width_pct": 100 * np.median((hi - lo) / med),
            })
    sens = pd.DataFrame(rows)
    print(sens.round(3).to_string(index=False))
    sens.round(4).to_csv(TAB / "table3_thesis_sensitivity.csv", index=False)

    df["Cd_at_best_P"] = cd_fit
    df.round(5).to_csv(TAB / "thesis_runs_derived.csv", index=False)
    df["Q_Ls"] = 1000 * df["Q"]
    print(df[["run", "y0", "Q_Ls", "yc_mm", "implied_head_mm", "Cd_thesis", "Cd_at_best_P"]].round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for p, colour in zip([0.070, 0.085, 0.090], ["C0", "C1", "C3"]):
        med, lo, hi = monte_carlo(df, p, 0.001, 0.05)
        ax.errorbar(1000 * df["Q"], med, yerr=[med - lo, hi - med], fmt="o", ms=3, color=colour,
                    capsize=1.5, lw=0.8, label=f"P = {1000 * p:.0f} mm")
    ax.plot(1000 * df["Q"], df["Cd_thesis"], "kx", ms=4, label="thesis $C_d$")
    ax.set_yscale("log")
    ax.set_xlabel("measured Q (L/s)")
    ax.set_ylabel("$C_d$ (log scale)")
    ax.legend(frameon=False, fontsize=6.5)

    ax = axes[1]
    ax.plot(1000 * grid, sse / sse.min(), "k-", lw=1)
    ax.axvline(1000 * p_fit, color="C0", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("assumed crest height P (mm)")
    ax.set_ylabel("SSE / min SSE, one constant $C_d$")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_thesis_sensitivity.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "fig5_thesis_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

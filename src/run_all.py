# Every table and figure for the tilting weir part of the paper.
#   .venv/bin/python src/prepare_data.py
#   .venv/bin/python src/run_all.py            (add --reuse to skip the CV and redraw from saved predictions)
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, RepeatedKFold

from models import BoostingCd, GaussianProcessCd, LinearCd
from weir import KH, head_reynolds, kindsvater_carter_cd, q_from_cd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tilting_weir_runs.csv"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"

FEATURES = ["H_over_P", "theta_deg", "log_Re"]

# instrument accuracy from the dataset README, read as +- bounds of a uniform error
Q_ACC = 0.0003
H_ACC = 0.001

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def make_models():
    return {
        "Kindsvater-Carter": None,
        "Linear refit": LinearCd(["H_over_P", "cos_theta"]),
        "Gaussian process": GaussianProcessCd(FEATURES),
        "Boosting + CV+": BoostingCd(FEATURES),
    }


def out_of_fold(df, splits, scheme):
    rows = []
    for split_no, (tr, te) in enumerate(splits):
        train, test = df.iloc[tr], df.iloc[te]
        for name, model in make_models().items():
            if model is None:
                mean = kindsvater_carter_cd(test["H_over_P"].to_numpy())
                lo = hi = np.full(len(test), np.nan)
            else:
                model.fit(train, train["Cd"].to_numpy())
                mean, lo, hi = model.predict(test)
            b, he = test["b_m"].to_numpy(), test["He_m"].to_numpy()
            rows.append(pd.DataFrame({
                "scheme": scheme, "split": split_no, "model": name, "row": test.index,
                "config": test["config"].to_numpy(), "facility": test["facility"].to_numpy(),
                "Cd_true": test["Cd"].to_numpy(), "Cd_pred": mean, "Cd_lo": lo, "Cd_hi": hi,
                "Q_true": test["Q_m3s"].to_numpy(), "Q_pred": q_from_cd(mean, b, he),
                "Q_lo": q_from_cd(lo, b, he), "Q_hi": q_from_cd(hi, b, he),
            }))
        print(f"  {scheme}: split {split_no + 1}/{len(splits)}", flush=True)
    return pd.concat(rows, ignore_index=True)


def scores(g):
    err = g["Q_pred"] - g["Q_true"]
    has_pi = g["Cd_lo"].notna().all()
    inside = (g["Q_true"] >= g["Q_lo"]) & (g["Q_true"] <= g["Q_hi"])
    return pd.Series({
        "RMSE Cd": np.sqrt(np.mean((g["Cd_pred"] - g["Cd_true"]) ** 2)),
        "RMSE Q (L/s)": 1000 * np.sqrt(np.mean(err**2)),
        "MAPE Q (%)": 100 * np.mean(np.abs(err) / g["Q_true"]),
        "Bias Q (%)": 100 * np.mean(err / g["Q_true"]),
        "PI coverage (%)": 100 * inside.mean() if has_pi else np.nan,
        "PI width (% of Q)": 100 * np.mean((g["Q_hi"] - g["Q_lo"]) / g["Q_true"]) if has_pi else np.nan,
    })


def score_table(oof):
    return oof.groupby(["scheme", "model"], sort=False).apply(scores, include_groups=False)


def noise_floor(df):
    # what scatter in Cd the stated instrument accuracy alone would give
    q_sd = Q_ACC / np.sqrt(3)
    h_sd = H_ACC / np.sqrt(3)
    rel = np.sqrt((q_sd / df["Q_m3s"]) ** 2 + (1.5 * h_sd / df["He_m"]) ** 2)
    out = pd.DataFrame({
        "facility": df["facility"],
        "Cd_sd_from_instruments": rel * df["Cd"],
        "rel_pct": 100 * rel,
    })
    return out.groupby("facility").agg(
        median_Cd_sd=("Cd_sd_from_instruments", "median"),
        median_rel_pct=("rel_pct", "median"),
        max_rel_pct=("rel_pct", "max"),
    )


def repeat_check(df, a, b):
    # D/E and F/G are the same angle and crest height run on different days
    fit = np.polyfit(df.loc[df["experiment"] == a, "H_over_P"], df.loc[df["experiment"] == a, "Cd"], 2)
    other = df[df["experiment"] == b]
    resid = other["Cd"] - np.polyval(fit, other["H_over_P"])
    return pd.Series({"pair": f"{a} vs {b}", "mean_offset_Cd": resid.mean(), "rmse_Cd": np.sqrt((resid**2).mean())})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_overview(df):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for fac, marker in [("EFML", "o"), ("HHLab", "^")]:
        g = df[df["facility"] == fac]
        sc = ax.scatter(g["H_over_P"], g["Cd"], c=g["theta_deg"], cmap="viridis", vmin=25, vmax=90,
                        s=9, marker=marker, lw=0, label=f"{fac} ({'0.3' if fac == 'EFML' else '1.0'} m)")
    x = np.linspace(0.1, 1.1, 50)
    ax.plot(x, kindsvater_carter_cd(x), "k--", lw=1, label="Kindsvater-Carter (vertical)")
    fig.colorbar(sc, ax=ax, label="plate angle θ (deg)")
    ax.set_xlabel("H/P")
    ax.set_ylabel("$C_d$")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "fig1_data_overview")


def plot_error_vs_head(oof, df, scheme, name):
    g = oof[oof["scheme"] == scheme].copy()
    g["H_mm"] = 1000 * df.loc[g["row"], "H_m"].to_numpy()
    g["err_pct"] = 100 * (g["Q_pred"] - g["Q_true"]) / g["Q_true"]
    models = g["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(7.2, 2.2), sharex=True, sharey=True)
    for ax, m in zip(axes, models):
        s = g[g["model"] == m]
        ax.axhline(0, color="k", lw=0.5)
        for fac, marker in [("EFML", "o"), ("HHLab", "^")]:
            f = s[s["facility"] == fac]
            ax.plot(f["H_mm"], f["err_pct"], marker, ms=2, alpha=0.6, lw=0, label=fac)
        ax.set_title(m, fontsize=8)
        ax.set_xlabel("head H (mm)")
    axes[0].set_ylabel("error in Q (%)")
    axes[0].legend(frameon=False, fontsize=6.5)
    save(fig, name)


def plot_gp_curves(df):
    gp = GaussianProcessCd(FEATURES, restarts=5).fit(df, df["Cd"].to_numpy())
    plate = 0.15  # EFML plate length, P = 0.15 sin(theta) for every EFML set-up
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for theta, colour in zip([25.7, 45.0, 64.0, 90.0], plt.cm.viridis(np.linspace(0, 0.9, 4))):
        p = plate * np.sin(np.radians(theta))
        hp = np.linspace(0.15, 0.95, 60)
        grid = pd.DataFrame({"H_over_P": hp, "theta_deg": theta})
        h = hp * p
        grid["log_Re"] = np.log10(head_reynolds(h))
        mean, lo, hi = gp.predict(grid)
        ax.fill_between(hp, lo, hi, color=colour, alpha=0.15, lw=0)
        ax.plot(hp, mean, color=colour, lw=1.2, label=f"θ = {theta:g}°")
        obs = df[(df["facility"] == "EFML") & (np.isclose(df["theta_deg"], theta))]
        ax.plot(obs["H_over_P"], obs["Cd"], ".", color=colour, ms=3)
    ax.set_xlabel("H/P")
    ax.set_ylabel("$C_d$")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig3_gp_curves")
    return gp.gp.kernel_


def plot_coverage_by_config(oof):
    g = oof[(oof["scheme"] == "leave-config-out") & oof["Cd_lo"].notna()]
    per = g.groupby(["model", "config"]).apply(scores, include_groups=False).reset_index()
    configs = sorted(per["config"].unique(), key=lambda c: (c.split("_")[0], float(c.split("_")[1])))
    x = np.arange(len(configs))
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)
    for k, m in enumerate(per["model"].unique()):
        s = per[per["model"] == m].set_index("config").loc[configs]
        axes[0].plot(x + 0.15 * (k - 1), s["PI coverage (%)"], "o", ms=3.5, label=m)
        axes[1].plot(x + 0.15 * (k - 1), s["MAPE Q (%)"], "o", ms=3.5)
    axes[0].axhline(95, color="k", lw=0.5, ls="--")
    axes[0].set_ylabel("95% PI coverage (%)")
    axes[1].set_ylabel("MAPE Q (%)")
    axes[1].set_xticks(x, [c.replace("_", "\n") for c in configs], fontsize=6.5)
    axes[0].legend(frameon=False, fontsize=7, ncol=3)
    save(fig, "fig4_coverage_by_config")
    return per


def main(reuse=False):
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    print(f"{len(df)} runs, {df['config'].nunique()} configurations, features {FEATURES}")

    random_splits = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=1).split(df))
    config_splits = list(LeaveOneGroupOut().split(df, groups=df["config"]))
    efml = np.flatnonzero(df["facility"] == "EFML")
    hhlab = np.flatnonzero(df["facility"] == "HHLab")

    saved = TAB / "out_of_fold_predictions.csv"
    if reuse and saved.exists():
        # the CV is the slow bit, so allow redoing tables and figures from the last run
        oof = pd.read_csv(saved)
    else:
        oof = pd.concat([
            out_of_fold(df, random_splits, "random 5-fold x2"),
            out_of_fold(df, config_splits, "leave-config-out"),
            out_of_fold(df, [(efml, hhlab)], "EFML -> HHLab"),
            out_of_fold(df, [(hhlab, efml)], "HHLab -> EFML"),
        ], ignore_index=True)
        oof.to_csv(saved, index=False, float_format="%.6g")

    table = score_table(oof)
    pd.set_option("display.width", 140)
    print(table.round(3))
    table.round(4).to_csv(TAB / "table2_cv_scores.csv")

    vertical = df[df["theta_deg"] == 90.0]
    kc = kindsvater_carter_cd(vertical["H_over_P"])
    kc_q = q_from_cd(kc, vertical["b_m"], vertical["He_m"])
    kc_vert = pd.DataFrame({
        "facility": vertical["facility"],
        "err_pct": 100 * (kc_q - vertical["Q_m3s"]) / vertical["Q_m3s"],
    }).groupby("facility")["err_pct"].agg(["count", "mean", lambda e: np.mean(np.abs(e))])
    kc_vert.columns = ["n", "bias Q (%)", "MAPE Q (%)"]
    print("\nKindsvater-Carter on the vertical plates only\n", kc_vert.round(2))
    kc_vert.round(3).to_csv(TAB / "kc_vertical_only.csv")

    floor = noise_floor(df)
    print("\nCd scatter expected from instrument accuracy alone\n", floor.round(4))
    floor.round(4).to_csv(TAB / "noise_floor.csv")

    repeats = pd.DataFrame([repeat_check(df, "D", "E"), repeat_check(df, "E", "D"),
                            repeat_check(df, "F", "G"), repeat_check(df, "G", "F")])
    print("\nrepeat set-ups\n", repeats.round(4))
    repeats.to_csv(TAB / "repeat_check.csv", index=False, float_format="%.4f")

    lin = LinearCd(["H_over_P", "cos_theta"]).fit(df, df["Cd"].to_numpy())
    print("\nlinear refit on all data: Cd = {:.4f} + {:.4f} H/P + {:.4f} cos(theta), s = {:.4f}".format(*lin.coef, lin.s))
    pd.Series({"a": lin.coef[0], "c_HP": lin.coef[1], "d_cos": lin.coef[2], "s": lin.s, "kh_m": KH}).round(5).to_csv(TAB / "linear_refit.csv")

    plot_overview(df)
    plot_error_vs_head(oof, df, "leave-config-out", "fig2_error_vs_head")
    kernel = plot_gp_curves(df)
    print("\nGP kernel fitted on all data:", kernel)
    with open(TAB / "gp_kernel.txt", "w") as f:
        f.write(str(kernel) + "\n")
    per = plot_coverage_by_config(oof)
    per.round(3).to_csv(TAB / "per_config_scores.csv", index=False)


if __name__ == "__main__":
    main(reuse="--reuse" in sys.argv)

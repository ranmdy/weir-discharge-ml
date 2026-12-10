# Reproduces every table and figure in paper/ from data/weir_runs.csv.
#   .venv/bin/python src/run_all.py
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RepeatedKFold

from models import BoostingCd, GaussianProcessCd, LinearCd
from weir import discharge_from_cd, load_runs, rehbock_cd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "weir_runs.csv"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"

CANDIDATE_FEATURES = ["H_over_P", "b_over_B", "H_over_b", "log_Re"]


def pick_features(df):
    # in most flume series b/B or P never changes, and a constant column just confuses the GP
    return [c for c in CANDIDATE_FEATURES if df[c].std() > 1e-9]


def make_models(features):
    return {
        "Rehbock (published)": None,
        "Linear H/P (refit)": LinearCd(),
        "Gaussian process": GaussianProcessCd(features),
        "Gradient boosting + CV+": BoostingCd(features),
    }


def out_of_fold(df, features, splits):
    rows = []
    for split_no, (tr, te) in enumerate(splits):
        train, test = df.iloc[tr], df.iloc[te]
        for name, model in make_models(features).items():
            if model is None:
                mean = rehbock_cd(test["H_over_P"].to_numpy())
                lo = hi = np.full(len(test), np.nan)
            else:
                model.fit(train, train["Cd"].to_numpy())
                mean, lo, hi = model.predict(test)
            rows.append(pd.DataFrame({
                "split": split_no, "model": name, "row": test.index,
                "Cd_true": test["Cd"].to_numpy(), "Cd_pred": mean, "Cd_lo": lo, "Cd_hi": hi,
                "Q_true": test["Q_m3s"].to_numpy(),
                "Q_pred": discharge_from_cd(mean, test),
                "Q_lo": discharge_from_cd(lo, test), "Q_hi": discharge_from_cd(hi, test),
            }))
    return pd.concat(rows, ignore_index=True)


def score(oof):
    def one(g):
        err = g["Q_pred"] - g["Q_true"]
        has_pi = g["Cd_lo"].notna().all()
        inside = (g["Q_true"] >= g["Q_lo"]) & (g["Q_true"] <= g["Q_hi"])
        return pd.Series({
            "RMSE Cd": np.sqrt(np.mean((g["Cd_pred"] - g["Cd_true"]) ** 2)),
            "RMSE Q (L/s)": 1000 * np.sqrt(np.mean(err**2)),
            "MAPE Q (%)": 100 * np.mean(np.abs(err) / g["Q_true"]),
            "95% PI coverage (%)": 100 * inside.mean() if has_pi else np.nan,
            "Mean PI width (% of Q)": 100 * np.mean((g["Q_hi"] - g["Q_lo"]) / g["Q_true"]) if has_pi else np.nan,
        })
    return oof.groupby("model", sort=False).apply(one, include_groups=False)


def plot_cd_vs_hp(df):
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for wid, g in df.groupby("weir_id"):
        ax.plot(g["H_over_P"], g["Cd"], "o", ms=4, label=str(wid))
    x = np.linspace(0, df["H_over_P"].max() * 1.05, 100)
    ax.plot(x, rehbock_cd(x), "k--", lw=1, label="Rehbock")
    lin = LinearCd().fit(df, df["Cd"].to_numpy())
    ax.plot(x, lin.model.intercept_ + lin.model.coef_[0] * x, "k-", lw=1, label="Refit")
    ax.set_xlabel("H/P")
    ax.set_ylabel("$C_d$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "cd_vs_hp.pdf")
    plt.close(fig)


def plot_parity(oof):
    names = oof["model"].unique()
    fig, axes = plt.subplots(1, len(names), figsize=(2.2 * len(names), 2.4), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        g = oof[oof["model"] == name].groupby("row").mean(numeric_only=True)
        ax.plot(1000 * g["Q_true"], 1000 * g["Q_pred"], ".", ms=4)
        lim = [0, 1000 * g["Q_true"].max() * 1.05]
        ax.plot(lim, lim, "k-", lw=0.6)
        ax.set_title(name, fontsize=7)
        ax.set_xlabel("measured Q (L/s)", fontsize=7)
    axes[0].set_ylabel("predicted Q (L/s)", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "parity_q.pdf")
    plt.close(fig)


def plot_gp_band(df, features):
    gp = GaussianProcessCd(features).fit(df, df["Cd"].to_numpy())
    mean, lo, hi = gp.predict(df)
    order = np.argsort(df["H_over_P"].to_numpy())
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.fill_between(df["H_over_P"].to_numpy()[order], lo[order], hi[order], alpha=0.25, lw=0, label="GP 95% band")
    ax.plot(df["H_over_P"], df["Cd"], "k.", ms=4, label="measured")
    ax.set_xlabel("H/P")
    ax.set_ylabel("$C_d$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "gp_band.pdf")
    plt.close(fig)
    return gp.gp.kernel_


def main(data_path=DATA):
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    df = load_runs(data_path)
    features = pick_features(df)
    print(f"{len(df)} runs, {df['weir_id'].nunique()} weir set-ups, features: {features}")

    random_splits = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=1).split(df))
    oof = out_of_fold(df, features, random_splits)
    table = score(oof)
    print("\nrepeated 5-fold CV\n", table.round(4))
    table.round(4).to_csv(TAB / "cv_random.csv")
    table.to_latex(TAB / "cv_random.tex", float_format="%.3f", na_rep="--")

    # the harder test: hold out a whole weir geometry at a time
    n_weirs = df["weir_id"].nunique()
    if n_weirs >= 3:
        group_splits = list(GroupKFold(n_splits=n_weirs).split(df, groups=df["weir_id"]))
        oof_g = out_of_fold(df, features, group_splits)
        table_g = score(oof_g)
        print("\nleave-one-weir-out\n", table_g.round(4))
        table_g.round(4).to_csv(TAB / "cv_leave_weir_out.csv")
        table_g.to_latex(TAB / "cv_leave_weir_out.tex", float_format="%.3f", na_rep="--")

    plot_cd_vs_hp(df)
    plot_parity(oof)
    kernel = plot_gp_band(df, features)
    print("\nGP kernel on all data:", kernel)
    oof.to_csv(TAB / "out_of_fold_predictions.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)

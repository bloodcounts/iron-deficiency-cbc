import argparse
import importlib
import pickle

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pygam import LinearGAM, s

from irondeficiency.config import get_params
from irondeficiency.io import read_crypt

# sns.set_theme(context="talk", style="white", palette="colorblind")  # , font_scale=1.2)
# sns.set(rc={"figure.dpi": 150})
# sns.set_style("whitegrid", {"legend.frameon": True, "grid.linestyle": "--"})

from irondeficiency.paper_style import apply_paper_style
from irondeficiency.plotting_utils import format_with_unit

apply_paper_style()

# This script lays out each figure manually with tight_layout() and explicit
# plt.text() placement, which conflicts with constrained_layout. Disable it
# here so the bespoke layouts behave as before while still picking up the
# paper fonts, colours, and editable SVG text.
plt.rcParams["figure.constrained_layout.use"] = False

SEABORN_PALETTE = "colorblind"
seaborn_colors = sns.color_palette(SEABORN_PALETTE)

fig_path = "outs/figures/results_figures_final/"


def numerical_derivative(XX, y_gam):
    x = np.asarray(XX).reshape(-1)
    y = np.asarray(y_gam).reshape(-1)
    if x.shape[0] != y.shape[0]:
        raise ValueError("XX and y_gam must have the same length")

    y_prime = np.zeros_like(y, dtype=float)  ## Y prime
    for i in range(1, len(y_prime) - 1):
        y_prime[i] = (y[i + 1] - y[i - 1]) / (x[i + 1] - x[i - 1])
    # compute central difference on XX[i]
    # now fix up Yp1[0] and Yp1[end]
    # Yp1[0] = Yp1[1] # just substitution
    y_prime[0] = (y[1] - y[0]) / (x[1] - x[0])  # forward difference
    # Yp1[len(Yp1)-1] = Yp1[len(Yp1) - 2] # just substitution
    last = len(y_prime) - 1
    y_prime[last] = (y[last] - y[last - 1]) / (
        x[last] - x[last - 1]
    )  # backward diff
    return x, y_prime


if __name__ == "__main__":
    out_dir = get_params().out_dir

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--type", help="Whether decrypted or export INTERVAL", default="decrypted"
    )
    args = parser.parse_args()

    assert args.type in ["decrypted", "export"], "Invalid type argument"

    feature_lists = importlib.import_module(
        f"irondeficiency._feature_lists_{args.type}"
    )
    baseline_blood_feats = getattr(feature_lists, "baseline_blood_feats")

    df = read_crypt(f"{out_dir}/data/INTERVAL_preprocessed_{args.type}.crypt")

    plt.clf()
    fig, ax = plt.subplots(figsize=(2.2, 1.65))

    INPLOT_TEXT_FONTSIZE = 14

    ### All baseline data

    df_fit = df[
        ["HGB_g_L_bl", "FERR_bl", "CRP_bl", "subject_gender", "WBC_10_9_L_bl"]
    ].copy()
    df_fit = df_fit[df_fit["FERR_bl"] < 120]
    df_fit = df_fit[df_fit["CRP_bl"] < 5]
    df_fit = df_fit[df_fit["WBC_10_9_L_bl"] < 10]
    df_fit = df_fit[df_fit["subject_gender"] == "M"]
    df_fit.dropna(inplace=True)
    y = df_fit["HGB_g_L_bl"]
    x = df_fit["FERR_bl"]
    gam = LinearGAM(s(0, n_splines=10)).fit(x, y)
    # save model with pickle
    with open("outs/models/gam_model_M.pkl", "wb") as f:
        pickle.dump(gam, f)
    med_fbc = df_fit["HGB_g_L_bl"][df_fit["FERR_bl"] > 80].median()
    XX = gam.generate_X_grid(term=0, n=500)
    ax.plot(XX, gam.predict(XX), label="Spline fit", color="white", linestyle="--")
    # sns.relplot(
    #     x=custom_round(x, 5),
    #     y=y,
    #     kind="line",
    #     estimator="median",
    #     ci=None,
    #     color="white",
    #     linestyle="--",
    # )
    with plt.style.context(["science", "nature", "scatter", "no-latex"]):
        ax.scatter(
            x,
            y,
            s=5,
            color="black",
            alpha=0.2,
            edgecolors="none",
        )
    df_24m = df[
        (df["FERR_24m"] < 150) & (df["CRP_24m"] < 5) & (df["WBC_10_9_L_24m"] < 10)
    ]

    df_stats = df[
        (df["subject_gender"] == "M")
        & (df["CRP_bl"] < 5)
        & (df["WBC_10_9_L_bl"] < 10)
        & (~df["HGB_g_L_bl"].isna())
        & (~df["FERR_bl"].isna())
    ]
    n_total = len(df_stats)
    high_hb = df_stats["HGB_g_L_bl"] >= 130
    low_hb = df_stats["HGB_g_L_bl"] < 130
    low_ferr = df_stats["FERR_bl"] < 15
    low_stores = (df_stats["FERR_bl"] >= 15) & (df_stats["FERR_bl"] <= 30)
    high_ferr = df_stats["FERR_bl"] > 30
    n_lowhb_lowferr = sum(low_hb & low_ferr)
    n_lowhb_lowstores = sum(low_hb & low_stores)
    n_lowhb_highferr = sum(low_hb & high_ferr)
    n_highhb_lowferr = sum(high_hb & low_ferr)
    n_highhb_lowstores = sum(high_hb & low_stores)
    n_highhb_highferr = sum(high_hb & high_ferr)

    ymin = 100
    ymax = 190
    xmin = 0
    xmax = 120

    ax.hlines(
        y=130,
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="red",
        # label="Anaemia threshold",
    )

    background_alpha = 0.6
    ax.fill_between(
        range(16), ymin, ymax, alpha=background_alpha, color="salmon", zorder=0
    )
    ax.fill_between(
        range(15, 31), ymin, ymax, alpha=background_alpha, color="bisque", zorder=0
    )
    ax.fill_between(
        range(30, 121), ymin, ymax, alpha=background_alpha, color="lightblue", zorder=0
    )

    # plt.text(
    #     1,
    #     ymin + 1,
    #     f"{100*n_lowhb_lowferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     1,
    #     ymax - 5,
    #     f"{100*n_highhb_lowferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     16,
    #     ymin + 1,
    #     f"{100*n_lowhb_lowstores/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     16,
    #     ymax - 5,
    #     f"{100*n_highhb_lowstores/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     31,
    #     ymin + 1,
    #     f"{100*n_lowhb_highferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     31,
    #     ymax - 5,
    #     f"{100*n_highhb_highferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(75, 125, "Anaemia threshold", color="red", fontsize=INPLOT_TEXT_FONTSIZE)

    # annotate male/female
    ax.annotate(
        "Males",
        xy=(0.95, 0.95),
        xycoords="axes fraction",
        # fontsize=14,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
    )

    # plt.legend(fontsize=14, loc="upper right", facecolor="grey", labelcolor="white")
    ax.set_xlabel(format_with_unit("Ferritin", "ug/L"))  # , fontsize=14)
    ax.set_ylabel("Haemoglobin (g/L)")  # , fontsize=14)
    ax.set_xticks(ticks=np.arange(0, 120, step=15))
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(xmin, xmax)
    fig.tight_layout()
    fig.savefig(fig_path + "spline_male_HbFerr_lowinflammation.png", dpi=350)
    fig.savefig(fig_path + "spline_male_HbFerr_lowinflammation.pdf")
    fig.savefig(fig_path + "spline_male_HbFerr_lowinflammation.svg")

    # save as pickle for later rendering
    with open(fig_path + "pickle/spline_male_HbFerr_lowinflammation.pickle", "wb") as f:
        pickle.dump((fig, ax), f)

    plt.clf()
    fig, ax = plt.subplots(figsize=(2.2, 1.65))

    df_fit = df[
        ["HGB_g_L_bl", "FERR_bl", "CRP_bl", "subject_gender", "WBC_10_9_L_bl"]
    ].copy()
    df_fit = df_fit[df_fit["FERR_bl"] < 120]
    df_fit = df_fit[df_fit["CRP_bl"] < 5]
    df_fit = df_fit[df_fit["WBC_10_9_L_bl"] < 10]
    df_fit = df_fit[df_fit["subject_gender"] == "F"]
    df_fit.dropna(inplace=True)
    y = df_fit["HGB_g_L_bl"]
    x = df_fit["FERR_bl"]
    gam = LinearGAM(s(0, n_splines=10)).fit(x, y)
    # save model with pickle
    with open("outs/models/gam_model_F.pkl", "wb") as f:
        pickle.dump(gam, f)
    med_fbc = df_fit["HGB_g_L_bl"][df_fit["FERR_bl"] > 80].median()
    XX = gam.generate_X_grid(term=0, n=500)
    ax.plot(
        XX,
        gam.predict(XX),
        label="Spline fit",
        color="white",
        linestyle="--",
        # linewidth=0.1,
    )
    with plt.style.context(["science", "nature", "scatter", "no-latex"]):
        ax.scatter(x, y, s=5, color="black", alpha=0.2, edgecolors="none")

    df_24m = df[
        (df["FERR_24m"] < 150) & (df["CRP_24m"] < 5) & (df["WBC_10_9_L_24m"] < 10)
    ]

    df_stats = df[
        (df["subject_gender"] == "F")
        & (df["CRP_bl"] < 5)
        & (df["WBC_10_9_L_bl"] < 10)
        & (~df["HGB_g_L_bl"].isna())
        & (~df["FERR_bl"].isna())
    ]
    n_total = len(df_stats)
    high_hb = df_stats["HGB_g_L_bl"] >= 120
    low_hb = df_stats["HGB_g_L_bl"] < 120
    low_ferr = df_stats["FERR_bl"] < 15
    low_stores = (df_stats["FERR_bl"] >= 15) & (df_stats["FERR_bl"] <= 30)
    high_ferr = df_stats["FERR_bl"] > 30
    n_lowhb_lowferr = sum(low_hb & low_ferr)
    n_lowhb_lowstores = sum(low_hb & low_stores)
    n_lowhb_highferr = sum(low_hb & high_ferr)
    n_highhb_lowferr = sum(high_hb & low_ferr)
    n_highhb_lowstores = sum(high_hb & low_stores)
    n_highhb_highferr = sum(high_hb & high_ferr)

    ymin = 90
    ymax = 180
    xmin = 0
    xmax = 120

    ax.hlines(
        y=120,
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="red",
        # label="Anaemia threshold",
    )

    background_alpha = 0.6
    ax.fill_between(
        range(16), ymin, ymax, alpha=background_alpha, color="salmon", zorder=0
    )
    ax.fill_between(
        range(15, 31), ymin, ymax, alpha=background_alpha, color="bisque", zorder=0
    )
    ax.fill_between(
        range(30, 121), ymin, ymax, alpha=background_alpha, color="lightblue", zorder=0
    )

    # plt.text(
    #     1,
    #     ymin + 1,
    #     f"{100*n_lowhb_lowferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     1,
    #     ymax - 5,
    #     f"{100*n_highhb_lowferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     16,
    #     ymin + 1,
    #     f"{100*n_lowhb_lowstores/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     16,
    #     ymax - 5,
    #     f"{100*n_highhb_lowstores/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     31,
    #     ymin + 1,
    #     f"{100*n_lowhb_highferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     31,
    #     ymax - 5,
    #     f"{100*n_highhb_highferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(75, 115, "Anaemia threshold", color="red", fontsize=INPLOT_TEXT_FONTSIZE)

    # annotate male/female
    ax.annotate(
        "Females",
        xy=(0.95, 0.95),
        xycoords="axes fraction",
        # fontsize=14,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
    )

    # plt.legend(fontsize=14, loc="upper right", facecolor="grey", labelcolor="white")
    ax.set_xlabel(format_with_unit("Ferritin", "ug/L"))  # , fontsize=14)
    ax.set_ylabel("Haemoglobin (g/L)")  # , fontsize=14)
    ax.set_xticks(ticks=np.arange(0, 120, step=15))
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(xmin, xmax)
    fig.tight_layout()
    fig.savefig(fig_path + "spline_female_HbFerr_lowinflammation.png", dpi=350)
    fig.savefig(fig_path + "spline_female_HbFerr_lowinflammation.pdf")
    fig.savefig(fig_path + "spline_female_HbFerr_lowinflammation.svg")

    # save as pickle for later rendering
    with open(
        fig_path + "pickle/spline_female_HbFerr_lowinflammation.pickle", "wb"
    ) as f:
        pickle.dump((fig, ax), f)

    ## GAM DERIVATIVE AND PLATEAU POINT
    plt.close("all")
    # Deriv, GAM (by numerical difference method)
    XX = gam.generate_X_grid(term=0, n=200)
    y_gam = gam.predict(XX)  # fitted Y on XX

    XX, y_prime = numerical_derivative(XX, y_gam)
    XX, y_prime_prime = numerical_derivative(XX, y_prime)

    ci = gam.confidence_intervals(XX, width=0.95)
    plt.fill_between(XX.flatten(), ci[:, 0], ci[:, 1], color="blue", alpha=0.3)
    plt.plot(XX, y_gam, "-b", label="GAM")

    # Find where derivative approaches zero
    # We'll consider it "plateaued" at the minima of the second derivative
    threshold = 0.001  # might need to adjust
    plateau_point = XX[np.where(np.abs(y_prime_prime) < threshold)[0][0]]

    plt.axvline(
        x=plateau_point,
        color="grey",
        linestyle="--",
        label=f"Plateau point approx {plateau_point:.1f} µg/L",
    )

    plt.xlabel(r"Ferritin ($\mathrm{\mu}$g/L)")
    plt.ylabel("Haemoglobin (g/L)")
    plt.xticks(ticks=np.arange(0, 120, step=15))
    plt.tight_layout()
    # plt.savefig(fig_path + "spline_female_HbFerr_lowinflammation_plateaupoint.pdf") # commented out for now as there is now a fuller plot in a separate script

    print(
        f"The relationship appears to plateau around {plateau_point:.1f} µg/L ferritin"
    )

    # Let's also look at the rate of change at different ferritin levels
    key_points = [15, 30, 45, 60, plateau_point]
    for point in key_points:
        idx = np.abs(XX - point).argmin()
        print(f"Rate of Hb change at {point:.1f} µg/L ferritin: {y_prime[idx]:.3f}")

    ### New donors only
    plt.clf()
    fig, ax = plt.subplots()
    df = df[df["subject_newDonor"]]

    df_fit = df[
        ["HGB_g_L_bl", "FERR_bl", "CRP_bl", "subject_gender", "WBC_10_9_L_bl"]
    ].copy()
    df_fit = df_fit[df_fit["FERR_bl"] < 120]
    df_fit = df_fit[df_fit["CRP_bl"] < 5]
    df_fit = df_fit[df_fit["WBC_10_9_L_bl"] < 10]
    df_fit = df_fit[df_fit["subject_gender"] == "M"]
    df_fit.dropna(inplace=True)
    y = df_fit["HGB_g_L_bl"]
    x = df_fit["FERR_bl"]
    gam = LinearGAM(s(0, n_splines=10)).fit(x, y)
    med_fbc = df_fit["HGB_g_L_bl"][df_fit["FERR_bl"] > 80].median()
    XX = gam.generate_X_grid(term=0, n=500)
    plt.plot(XX, gam.predict(XX), label="Spline fit", color="white", linestyle="--")
    plt.scatter(
        x,
        y,
        s=5,
        color="black",
        alpha=0.2,
        edgecolors="none",
    )
    df_24m = df[
        (df["FERR_24m"] < 150) & (df["CRP_24m"] < 5) & (df["WBC_10_9_L_24m"] < 10)
    ]

    df_stats = df[
        (df["subject_gender"] == "M")
        & (df["CRP_bl"] < 5)
        & (df["WBC_10_9_L_bl"] < 10)
        & (~df["HGB_g_L_bl"].isna())
        & (~df["FERR_bl"].isna())
    ]
    n_total = len(df_stats)
    high_hb = df_stats["HGB_g_L_bl"] >= 130
    low_hb = df_stats["HGB_g_L_bl"] < 130
    low_ferr = df_stats["FERR_bl"] < 15
    low_stores = (df_stats["FERR_bl"] >= 15) & (df_stats["FERR_bl"] <= 30)
    high_ferr = df_stats["FERR_bl"] > 30
    n_lowhb_lowferr = sum(low_hb & low_ferr)
    n_lowhb_lowstores = sum(low_hb & low_stores)
    n_lowhb_highferr = sum(low_hb & high_ferr)
    n_highhb_lowferr = sum(high_hb & low_ferr)
    n_highhb_lowstores = sum(high_hb & low_stores)
    n_highhb_highferr = sum(high_hb & high_ferr)

    ymin = 100
    ymax = 190
    xmin = 0
    xmax = 120

    plt.hlines(
        y=130,
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="red",
        # label="Anaemia threshold",
    )

    background_alpha = 0.6
    plt.fill_between(
        range(16), ymin, ymax, alpha=background_alpha, color="salmon", zorder=0
    )
    plt.fill_between(
        range(15, 31), ymin, ymax, alpha=background_alpha, color="bisque", zorder=0
    )
    plt.fill_between(
        range(30, 121), ymin, ymax, alpha=background_alpha, color="lightblue", zorder=0
    )

    # plt.text(
    #     1,
    #     ymin + 1,
    #     f"{100*n_lowhb_lowferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     1,
    #     ymax - 5,
    #     f"{100*n_highhb_lowferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     16,
    #     ymin + 1,
    #     f"{100*n_lowhb_lowstores/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     16,
    #     ymax - 5,
    #     f"{100*n_highhb_lowstores/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     31,
    #     ymin + 1,
    #     f"{100*n_lowhb_highferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(
    #     31,
    #     ymax - 5,
    #     f"{100*n_highhb_highferr/n_total:.1f}%",
    #     fontsize=INPLOT_TEXT_FONTSIZE,
    # )
    # plt.text(75, 125, "Anaemia threshold", color="red", fontsize=INPLOT_TEXT_FONTSIZE)

    # plt.legend(fontsize=14, loc="upper right", facecolor="grey", labelcolor="white")
    plt.xlabel(r"Ferritin ($\mathrm{\mu}$g/L)")  # , fontsize=14)
    plt.ylabel("Haemoglobin (g/L)")  # , fontsize=14)
    plt.xticks(ticks=np.arange(0, 120, step=15))
    plt.ylim(ymin, ymax)
    plt.xlim(xmin, xmax)
    plt.tight_layout()
    plt.savefig(fig_path + "spline_male_newdonors_HbFerr_lowinflammation.png", dpi=300)

    plt.clf()
    fig, ax = plt.subplots()

    df_fit = df[
        ["HGB_g_L_bl", "FERR_bl", "CRP_bl", "subject_gender", "WBC_10_9_L_bl"]
    ].copy()
    df_fit = df_fit[df_fit["FERR_bl"] < 120]
    df_fit = df_fit[df_fit["CRP_bl"] < 5]
    df_fit = df_fit[df_fit["WBC_10_9_L_bl"] < 10]
    df_fit = df_fit[df_fit["subject_gender"] == "F"]
    df_fit.dropna(inplace=True)
    y = df_fit["HGB_g_L_bl"]
    x = df_fit["FERR_bl"]
    gam = LinearGAM(s(0, n_splines=10)).fit(x, y)
    med_fbc = df_fit["HGB_g_L_bl"][df_fit["FERR_bl"] > 80].median()
    XX = gam.generate_X_grid(term=0, n=500)
    plt.plot(XX, gam.predict(XX), label="Spline fit", color="white", linestyle="--")
    plt.scatter(
        x,
        y,
        s=5,
        color="black",
        alpha=0.2,
        edgecolors="none",
    )
    df_24m = df[
        (df["FERR_24m"] < 150) & (df["CRP_24m"] < 5) & (df["WBC_10_9_L_24m"] < 10)
    ]

    df_stats = df[
        (df["subject_gender"] == "F")
        & (df["CRP_bl"] < 5)
        & (df["WBC_10_9_L_bl"] < 10)
        & (~df["HGB_g_L_bl"].isna())
        & (~df["FERR_bl"].isna())
    ]
    n_total = len(df_stats)
    high_hb = df_stats["HGB_g_L_bl"] >= 120
    low_hb = df_stats["HGB_g_L_bl"] < 120
    low_ferr = df_stats["FERR_bl"] < 15
    low_stores = (df_stats["FERR_bl"] >= 15) & (df_stats["FERR_bl"] <= 30)
    high_ferr = df_stats["FERR_bl"] > 30
    n_lowhb_lowferr = sum(low_hb & low_ferr)
    n_lowhb_lowstores = sum(low_hb & low_stores)
    n_lowhb_highferr = sum(low_hb & high_ferr)
    n_highhb_lowferr = sum(high_hb & low_ferr)
    n_highhb_lowstores = sum(high_hb & low_stores)
    n_highhb_highferr = sum(high_hb & high_ferr)

    ymin = 90
    ymax = 180
    xmin = 0
    xmax = 120

    plt.hlines(
        y=120,
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="red",
        # label="Anaemia threshold",
    )

    background_alpha = 0.6
    plt.fill_between(
        range(16), ymin, ymax, alpha=background_alpha, color="salmon", zorder=0
    )
    plt.fill_between(
        range(15, 31), ymin, ymax, alpha=background_alpha, color="bisque", zorder=0
    )
    plt.fill_between(
        range(30, 121), ymin, ymax, alpha=background_alpha, color="lightblue", zorder=0
    )

    plt.text(
        1,
        ymin + 1,
        f"{100*n_lowhb_lowferr/n_total:.1f}%",
        fontsize=INPLOT_TEXT_FONTSIZE,
    )
    plt.text(
        1,
        ymax - 5,
        f"{100*n_highhb_lowferr/n_total:.1f}%",
        fontsize=INPLOT_TEXT_FONTSIZE,
    )
    plt.text(
        16,
        ymin + 1,
        f"{100*n_lowhb_lowstores/n_total:.1f}%",
        fontsize=INPLOT_TEXT_FONTSIZE,
    )
    plt.text(
        16,
        ymax - 5,
        f"{100*n_highhb_lowstores/n_total:.1f}%",
        fontsize=INPLOT_TEXT_FONTSIZE,
    )
    plt.text(
        31,
        ymin + 1,
        f"{100*n_lowhb_highferr/n_total:.1f}%",
        fontsize=INPLOT_TEXT_FONTSIZE,
    )
    plt.text(
        31,
        ymax - 5,
        f"{100*n_highhb_highferr/n_total:.1f}%",
        fontsize=INPLOT_TEXT_FONTSIZE,
    )
    # plt.text(75, 115, "Anaemia threshold", color="red", fontsize=INPLOT_TEXT_FONTSIZE)

    # plt.legend(fontsize=14, loc="upper right", facecolor="grey", labelcolor="white")
    plt.xlabel(r"Ferritin ($\mathrm{\mu}$g/L)")  # , fontsize=14)
    plt.ylabel("Haemoglobin (g/L)")  # , fontsize=14)
    plt.xticks(ticks=np.arange(0, 120, step=15))
    plt.ylim(ymin, ymax)
    plt.xlim(xmin, xmax)
    plt.tight_layout()
    plt.savefig(
        fig_path + "spline_female_newdonors_HbFerr_lowinflammation.png", dpi=300
    )

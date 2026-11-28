import argparse
import importlib
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pygam import LinearGAM, s

from irondeficiency._feature_lists_decrypted import pretty_name_translation_dict
from irondeficiency.config import get_params
from irondeficiency.io import read_crypt

# sns.set_theme(context="talk", style="white", palette="colorblind")  # , font_scale=1.2)
# sns.set(rc={"figure.dpi": 150})
# sns.set_style("whitegrid", {"legend.frameon": True, "grid.linestyle": "--"})
# SEABORN_PALETTE = "colorblind"
# seaborn_colors = sns.color_palette(SEABORN_PALETTE)

markers = [
    "o",
    "s",
    "D",
    "^",
    "v",
    "p",
    "P",
    "*",
    "X",
    "d",
    "<",
    ">",
    "h",
    "H",
    "+",
    "x",
    "|",
    "_",
]

PLOT_LABEL_FONTSIZE = 14
PLOT_TICKS_FONTSIZE = 14
LEGEND_FONTSIZE = 14
INPLOT_TEXT_FONTSIZE = 14
RANDOM_SEED = 7

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

from irondeficiency.paper_style import apply_paper_style
from irondeficiency.plotting_utils import format_with_unit

apply_paper_style()

SEABORN_PALETTE = "colorblind"
seaborn_colors = sns.color_palette(SEABORN_PALETTE)

fig_path = "outs/figures/results_figures_final/"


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

    fit_params = [
        "HGB_g_L_bl",
        "HCT_PCT_bl",
        "MCV_fL_bl",
        "MCH_pg_bl",
        "RDW_CV_PCT_bl",
        "PLT_10_9_L_bl",
        # "MCHC_g_dL_bl",
        # "TSAT_bl",
        # "RBC_10_12_L_bl",
        # "HYPO_He_PCT_bl",
        # "RET_He_pg_bl",
        # "RET_10_6_uL_bl",
        #     "MPV_fL_bl",
    ]

    plt.clf()
    fig, ax = plt.subplots(figsize=(2.2, 1.65))

    for i, param in enumerate(fit_params):
        df_fit = df[
            [param, "FERR_bl", "CRP_bl", "subject_gender", "WBC_10_9_L_bl"]
        ].copy()
        df_fit = df_fit[df_fit["FERR_bl"] < 120]
        df_fit = df_fit[df_fit["CRP_bl"] < 5]
        df_fit = df_fit[df_fit["WBC_10_9_L_bl"] < 10]
        df_fit = df_fit[df_fit["subject_gender"] == "F"]
        df_fit.dropna(inplace=True)
        y = df_fit[param]
        x = df_fit["FERR_bl"]
        gam = LinearGAM(s(0, n_splines=10)).fit(x, y)
        med_fbc = df_fit[param][df_fit["FERR_bl"] > 50].median()
        XX = gam.generate_X_grid(term=0, n=500)
        ax.plot(
            XX,
            100 * gam.predict(XX) / med_fbc,
            label=pretty_name_translation_dict[param[:-3]],
            color=seaborn_colors[i],
            linestyle="--",
        )

    ymin = 80
    ymax = 120
    xmin = 0
    xmax = 120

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

    # plt.legend(fontsize=14, loc="upper right", facecolor="grey", labelcolor="white")
    ax.set_xlabel(format_with_unit("Ferritin", "ug/L"))  # , fontsize=14)
    ax.set_ylabel("CBC parameter (relative units)")  # , fontsize=14)
    ax.legend(loc="lower right", ncol=2, fontsize=6)  # Changed to 2 columns
    ax.set_xticks(ticks=np.arange(0, 120, step=15))  # fontsize=14, )
    # plt.yticks(fontsize=14)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(xmin, xmax)
    # No fig.tight_layout(): apply_paper_style() enables constrained_layout,
    # which manages spacing within the fixed canvas and conflicts with tight_layout.

    fig.savefig(fig_path + "multi_spline_FBC_ferritin.pdf")
    fig.savefig(fig_path + "multi_spline_FBC_ferritin.svg")

    # save as pickle for later rendering
    with open(fig_path + "pickle/multi_spline_FBC_ferritin.pickle", "wb") as f:
        pickle.dump((fig, ax), f)

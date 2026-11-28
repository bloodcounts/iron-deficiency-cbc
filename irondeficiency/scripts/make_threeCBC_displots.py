import argparse
import importlib
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Patch

from irondeficiency.config import get_params
from irondeficiency.io import read_crypt

# sns.set_theme(context="talk", style="white", palette="colorblind")  # , font_scale=1.2)
# sns.set(rc={"figure.dpi": 150})
# sns.set_style("whitegrid", {"legend.frameon": True, "grid.linestyle": "--"})
SEABORN_PALETTE = "colorblind"
seaborn_colors = sns.color_palette(SEABORN_PALETTE)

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

fig_path = "outs/figures/results_figures_final/"

from irondeficiency.paper_style import apply_paper_style

apply_paper_style()

# This figure manages its own layout (subplots_adjust + tight_layout + a
# manually placed bottom legend), which conflicts with constrained_layout.
# Disable constrained_layout here so the bespoke layout behaves as before
# while still benefiting from the paper fonts, colours, and editable SVG text.
plt.rcParams["figure.constrained_layout.use"] = False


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

    df_plot = df[
        (df["CRP_bl"] < 5)
        & (df["WBC_10_9_L_bl"] < 10)
        & ((df["FERR_bl"] > 30) | (df["FERR_bl"] < 15))
    ]

    three_iron_dicts = [
        {
            "feature_name": "HGB_g_L_bl",
            "feature_label": "Haemoglobin (g/L)",
            "male_female_split": True,
            "male_low": 130,
            "male high": 180,
            "female_low": 120,
            "female_high": 165,
        },
        {
            "feature_name": "MCV_fL_bl",
            "feature_label": "MCV (fL)",
            "male_female_split": False,
            "low": 80,
            "high": 100,
        },
        {
            "feature_name": "MCH_pg_bl",
            "feature_label": "MCH (pg)",
            "male_female_split": False,
            "low": 27,
            "high": 32,
        },
    ]

    fig, axes = plt.subplots(1, 4, figsize=(6.6, 1.65))
    plt.subplots_adjust(wspace=0.3)  # Add some space between subplots

    cv = lambda x: np.std(x, ddof=1) / np.mean(x) * 100

    def make_lowhigh_refdisplot(
        feature_name, feature_label, df, ax, low, high, title=None
    ):
        cv_feature = cv(df.loc[df["ferrlow_bl"] == 0, feature_name].values)
        # First plot the non-ferrlow group (lightblue)
        g1 = sns.histplot(
            data=df[df["ferrlow_bl"] == 0],
            x=feature_name,
            ax=ax,
            color="lightblue",
            # label="Normal ferritin",
            legend=False,
            edgecolor="none",
        )

        # Get the binwidth from the first histogram
        binwidth = g1.patches[0].get_width() if len(g1.patches) > 0 else None

        # Then plot the ferrlow group (salmon) on top with the same binwidth
        sns.histplot(
            data=df[df["ferrlow_bl"] == 1],
            x=feature_name,
            ax=ax,
            color="salmon",
            # label="Low ferritin",
            binwidth=binwidth,
            legend=False,
            edgecolor="none",
        )

        ax.axvline(low, color="grey", linestyle="--")
        ax.axvline(high, color="grey", linestyle="--")
        ax.annotate(
            f"{low}",
            (low, 0),
            xytext=(-8, 50),
            textcoords="offset points",
            rotation=90,
            color="grey",
        )
        ax.annotate(
            f"{high}",
            (high, 0),
            xytext=(3, 50),
            textcoords="offset points",
            rotation=90,
            color="grey",
        )
        # ax.annotate(
        #     f"CV: {cv_feature:.1f}%",
        #     # (df[feature_name].median(), 0),
        #     (low + (high - low) / 2, 0),
        #     xytext=(0, 30),
        #     textcoords="offset points",
        #     ha="center",
        #     va="top",
        #     color="black",
        # )
        ax.set_xlabel(feature_label)
        if title:
            # optional annotation in top left of the plot
            ax.annotate(
                title,
                xy=(0.05, 0.95),
                xycoords="axes fraction",
                # fontsize=14,
                ha="left",
                va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
            )
        # set x-lim
        std = df[feature_name].std()
        # low = df[feature_name].min()
        # high = df[feature_name].max()
        ax.set_xlim(low - 1 * std, high + 1 * std)

    current_ax = 0
    for feature in three_iron_dicts:
        if feature["male_female_split"]:
            males = df_plot[df_plot["subject_gender"] == "M"]
            females = df_plot[df_plot["subject_gender"] == "F"]
            make_lowhigh_refdisplot(
                feature_name=feature["feature_name"],
                feature_label=feature["feature_label"],
                df=males,
                ax=axes[current_ax],
                low=feature["male_low"],
                high=feature["male high"],
                title="Males",
            )
            current_ax += 1
            make_lowhigh_refdisplot(
                feature_name=feature["feature_name"],
                feature_label=feature["feature_label"],
                df=females,
                ax=axes[current_ax],
                low=feature["female_low"],
                high=feature["female_high"],
                title="Females",
            )
            current_ax += 1
        else:
            make_lowhigh_refdisplot(
                feature_name=feature["feature_name"],
                feature_label=feature["feature_label"],
                df=df_plot,
                ax=axes[current_ax],
                low=feature["low"],
                high=feature["high"],
            )
            current_ax += 1

    fig.tight_layout()

    # Create legend elements
    legend_elements = [
        Patch(
            facecolor="lightblue",
            edgecolor="none",
            label=r"Ferritin $>30$ $\mathrm{\mu}$g/L",
        ),
        Patch(
            facecolor="salmon",
            edgecolor="none",
            label=r"Ferritin $<15$ $\mathrm{\mu}$g/L",
        ),
        # Patch(facecolor='bisque', edgecolor='none', label='Ferritin 15-30 µg/L')
    ]

    # Add legend at the bottom of the plot
    fig.legend(
        handles=legend_elements,
        loc="center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=2,
        frameon=True,
        facecolor="white",
    )

    # Adjust the bottom margin to make room for the legend
    plt.subplots_adjust(bottom=0.2)

    plt.savefig(f"{fig_path}/three_iron_features_plots.pdf", bbox_inches="tight")
    plt.savefig(f"{fig_path}/three_iron_features_plots.svg", bbox_inches="tight")

    # save as pickle for later rendering
    with open(f"{fig_path}/pickle/three_iron_features_plots.pickle", "wb") as f:
        pickle.dump((fig, axes), f)

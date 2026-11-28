import argparse
import csv
import importlib
import pickle

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from irondeficiency.config import get_params
from irondeficiency.io import read_crypt
from irondeficiency.metrics import (
    negative_predictive_value,
    positive_predictive_value,
    sensitivity,
    specificity,
)

sns.set_theme()
sns.set(rc={"figure.dpi": 150})
sns.set_style("whitegrid", {"legend.frameon": True, "grid.linestyle": "--"})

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

    # define our own normal ranges based on new donor population
    # (as they will be the general public we expect to want to screen)
    normal_ranges_newdonors = {}
    df_newdonor_male = df[df["subject_newDonor"] & (df["subject_gender"] == "M")]
    df_newdonor_female = df[df["subject_newDonor"] & (df["subject_gender"] == "F")]
    for i, blood_feature in enumerate(baseline_blood_feats):
        #     normal_ranges[rich_with_units[i]] = {
        normal_ranges_newdonors[blood_feature] = {
            "Male": {
                "Median": df_newdonor_male[blood_feature].median(),
                "P2.5": df_newdonor_male[blood_feature].quantile(0.025),
                "P97.5": df_newdonor_male[blood_feature].quantile(0.975),
            },
            "Female": {
                "Median": df_newdonor_female[blood_feature].median(),
                "P2.5": df_newdonor_female[blood_feature].quantile(0.025),
                "P97.5": df_newdonor_female[blood_feature].quantile(0.975),
            },
        }

    # normally MCV and MCH reference ranges are not reported by sex, so can do average here
    mcv_low = np.mean(
        [
            normal_ranges_newdonors["MCV_fL_bl"]["Male"]["P2.5"],
            normal_ranges_newdonors["MCV_fL_bl"]["Female"]["P2.5"],
        ]
    )
    mch_low = np.mean(
        [
            normal_ranges_newdonors["MCH_pg_bl"]["Male"]["P2.5"],
            normal_ranges_newdonors["MCH_pg_bl"]["Female"]["P2.5"],
        ]
    )

    # get sens/spec metrics
    #! doing strict iron class at the moment as TRANSF is maybe not correct in INTERVAL
    sensspec = {}
    sensspec["MCV_bl"] = {
        "Sensitivity": sensitivity(
            y_pred=df["MCV_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
        "Specificity": specificity(
            y_pred=df["MCV_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
    }
    sensspec["MCH_bl"] = {
        "Sensitivity": sensitivity(
            y_pred=df["MCH_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
        "Specificity": specificity(
            y_pred=df["MCH_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
    }
    sensspec["HGB_bl"] = {
        "Sensitivity": sensitivity(
            y_pred=df["HGB_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
        "Specificity": specificity(
            y_pred=df["HGB_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
    }
    sensspec["currentscreening_bl"] = {
        "Sensitivity": sensitivity(
            y_pred=df["currentscreening_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
        "Specificity": specificity(
            y_pred=df["currentscreening_pred_bl"].values, y_true=df["ferrlow_bl"].values
        ),
    }
    df_24m = df[~df["hgb_drop_24m"].isna()]
    sensspec["MCV_24m_ferr"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["MCV_pred_24m"].values, y_true=df_24m["ferrlow_24m"].values
        ),
        "Specificity": specificity(
            y_pred=df_24m["MCV_pred_24m"].values, y_true=df_24m["ferrlow_24m"].values
        ),
    }
    sensspec["MCH_24m_ferr"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["MCH_pred_24m"].values, y_true=df_24m["ferrlow_24m"].values
        ),
        "Specificity": specificity(
            y_pred=df_24m["MCH_pred_24m"].values, y_true=df_24m["ferrlow_24m"].values
        ),
    }
    sensspec["HGB_24m_ferr"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["HGB_pred_24m"].values, y_true=df_24m["ferrlow_24m"].values
        ),
        "Specificity": specificity(
            y_pred=df_24m["HGB_pred_24m"].values, y_true=df_24m["ferrlow_24m"].values
        ),
    }
    sensspec["currentscreening_24m_ferr"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["currentscreening_pred_24m"].values,
            y_true=df_24m["ferrlow_24m"].values,
        ),
        "Specificity": specificity(
            y_pred=df_24m["currentscreening_pred_24m"].values,
            y_true=df_24m["ferrlow_24m"].values,
        ),
    }
    sensspec["MCV_24m"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["MCV_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
        "Specificity": specificity(
            y_pred=df_24m["MCV_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
    }
    sensspec["MCH_24m"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["MCH_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
        "Specificity": specificity(
            y_pred=df_24m["MCH_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
    }
    sensspec["HGB_24m"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["HGB_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
        "Specificity": specificity(
            y_pred=df_24m["HGB_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
    }
    sensspec["currentscreening_24m"] = {
        "Sensitivity": sensitivity(
            y_pred=df_24m["currentscreening_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
        "Specificity": specificity(
            y_pred=df_24m["currentscreening_pred_24m"].values,
            y_true=df_24m["hgb_drop_24m"].values,
        ),
    }

    # save metrics to file using pickle
    with open("outs/experimental_outputs/sensspec.pkl", "wb") as f:
        pickle.dump(sensspec, f)

    # save as CSV
    # Extract column headers (keys of the inner dictionaries)
    columns = set()
    for inner_dict in sensspec.values():
        columns.update(inner_dict.keys())
    columns = sorted(columns)

    # Write the dictionary to a CSV file
    with open("outs/csv_outs/sensspec.csv", "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["Metric"] + columns)

        # Write the header
        writer.writeheader()

        # Write the rows
        for key, inner_dict in sensspec.items():
            row = {"Metric": key}
            row.update(inner_dict)
            writer.writerow(row)

    # save metrics to text file
    with open("outs/experimental_outputs/sensspec.txt", "w") as f:
        f.write("Metrics based on INTERVAL baseline FBC:\n")
        f.write("-------\n")
        f.write("MCV\n")
        f.write("Sensitivity: " + str(sensspec["MCV_bl"]["Sensitivity"]) + "\n")
        f.write("Specificity: " + str(sensspec["MCV_bl"]["Specificity"]) + "\n")
        f.write(
            "PPV: "
            + str(
                positive_predictive_value(
                    y_pred=df["MCV_pred_bl"].values, y_true=df["ferrlow_bl"].values
                )
            )
            + "\n"
        )
        f.write(
            "NPV: "
            + str(
                negative_predictive_value(
                    y_pred=df["MCV_pred_bl"].values, y_true=df["ferrlow_bl"].values
                )
            )
            + "\n"
        )
        f.write("MCV for anaemic:\n")
        f.write(
            "Sensitivity: "
            + str(
                sensitivity(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCV_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write(
            "Specificity: "
            + str(
                specificity(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCV_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write(
            "PPV: "
            + str(
                positive_predictive_value(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCV_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write(
            "NPV: "
            + str(
                negative_predictive_value(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCV_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write("-------\n")

        f.write("MCH\n")
        f.write("Sensitivity: " + str(sensspec["MCH_bl"]["Sensitivity"]) + "\n")
        f.write("Specificity: " + str(sensspec["MCH_bl"]["Specificity"]) + "\n")
        f.write(
            "PPV: "
            + str(
                positive_predictive_value(
                    y_pred=df["MCH_pred_bl"].values, y_true=df["ferrlow_bl"].values
                )
            )
            + "\n"
        )
        f.write(
            "NPV: "
            + str(
                negative_predictive_value(
                    y_pred=df["MCH_pred_bl"].values, y_true=df["ferrlow_bl"].values
                )
            )
            + "\n"
        )
        f.write("MCH for anaemic:\n")
        f.write(
            "Sensitivity: "
            + str(
                sensitivity(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCH_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write(
            "Specificity: "
            + str(
                specificity(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCH_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write(
            "PPV: "
            + str(
                positive_predictive_value(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCH_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write(
            "NPV: "
            + str(
                negative_predictive_value(
                    y_pred=df[df["HGB_pred_bl"] == 1.0]["MCH_pred_aneamic_bl"].values,
                    y_true=df[df["HGB_pred_bl"] == 1.0]["ferrlow_bl"].values,
                )
            )
            + "\n"
        )
        f.write("-------\n")

        f.write("HGB\n")
        f.write("Sensitivity: " + str(sensspec["HGB_bl"]["Sensitivity"]) + "\n")
        f.write("Specificity: " + str(sensspec["HGB_bl"]["Specificity"]) + "\n")
        f.write(
            "PPV: "
            + str(
                positive_predictive_value(
                    y_pred=df["HGB_pred_bl"].values, y_true=df["ferrlow_bl"].values
                )
            )
            + "\n"
        )
        f.write(
            "NPV: "
            + str(
                negative_predictive_value(
                    y_pred=df["HGB_pred_bl"].values, y_true=df["ferrlow_bl"].values
                )
            )
            + "\n"
        )
        f.write("-------\n")

    #############################################################################################
    # PLOTS
    #############################################################################################

    # HGB
    df_low_ferr = df[df["ferrlow_bl"] == 1.0]

    #! hard-coding reference lows instead of using 2.5th percentile based on new donors -> these are the national references
    mcv_low = 83
    mch_low = 25
    normal_ranges_newdonors["HGB_g_L_bl"]["Male"]["P2.5"] = 130
    normal_ranges_newdonors["HGB_g_L_bl"]["Female"]["P2.5"] = 120

    male_low = normal_ranges_newdonors["HGB_g_L_bl"]["Male"]["P2.5"]
    female_low = normal_ranges_newdonors["HGB_g_L_bl"]["Female"]["P2.5"]
    hgb_missed = sum(df_low_ferr["HGB_pred_bl"] == 0.0) / len(df_low_ferr)
    print("Number of donors with ferritin < 15µg/L:", len(df_low_ferr))
    print(
        "Number of donors with ferritin < 15µg/L unidentified by HGB:",
        sum(df_low_ferr["HGB_pred_bl"] == 0.0),
    )

    fig, ax = plt.subplots(figsize=(15, 10))
    sns.violinplot(
        data=df_low_ferr, x="HGB_g_L_bl", y="subject_gender", ax=ax, order=["F", "M"]
    )
    plt.vlines(
        x=female_low,
        ymin=-0.5,
        ymax=0.5,
        color="red",
        linestyle="--",
        label="Reference low",
        linewidth=10,
    )
    plt.vlines(
        x=male_low, ymin=0.5, ymax=1.5, color="red", linestyle="--", linewidth=10
    )
    plt.xlabel("Haemoglobin concentration (g/L)", fontsize=30)
    plt.ylabel("Donor gender", fontsize=30)
    plt.yticks(labels=["Female", "Male"], ticks=[0, 1], fontsize=30)
    plt.xticks(fontsize=30)
    # plt.legend(fontsize=15)

    # Add shaded rectangle
    ax = plt.gca()
    rect = patches.Rectangle(
        (female_low, -0.45),
        height=0.9,
        width=194 - female_low,
        linewidth=1,
        edgecolor="none",
        facecolor="red",
        alpha=0.1,
        zorder=-1,
    )
    ax.add_patch(rect)
    rect = patches.Rectangle(
        (male_low, 0.55),
        height=0.9,
        width=194 - male_low,
        linewidth=1,
        edgecolor="none",
        facecolor="red",
        alpha=0.1,
        zorder=-1,
    )
    ax.add_patch(rect)

    # Add text
    text_y = 0.56
    text_x = 134
    ax.text(
        text_x, text_y, f"{100*hgb_missed:.1f}% unidentified", color="red", fontsize=45
    )

    plt.tight_layout()
    plt.savefig("outs/figures/HGB_ferrlessthan15_violin.pdf")
    plt.close()

    # MCV
    mcv_missed = sum(df_low_ferr["MCV_pred_bl"] == 0.0) / len(df_low_ferr)
    print(
        "Number of donors with ferritin < 15µg/L unidentified by MCV:",
        sum(df_low_ferr["MCV_pred_bl"] == 0.0),
    )

    # setting the dimensions of the plot
    fig, ax = plt.subplots(figsize=(15, 5))

    sns.violinplot(data=df_low_ferr, x="MCV_fL_bl", color="tab:green", ax=ax)
    plt.vlines(
        x=mcv_low,
        ymin=-0.5,
        ymax=0.5,
        color="red",
        linestyle="--",
        label="Reference low",
        linewidth=10,
    )
    # plt.xlabel("Mean corpuscular haemoglobin (pg)", fontsize=25)
    plt.xlabel("MCV (fL)", fontsize=30)
    plt.xticks(fontsize=30)
    # plt.legend(fontsize=15)

    # Add shaded rectangle
    ax = plt.gca()
    rect = patches.Rectangle(
        (mcv_low, -0.45),
        height=0.9,
        width=110.5 - mcv_low,
        linewidth=1,
        edgecolor="none",
        facecolor="red",
        alpha=0.1,
        zorder=-1,
    )
    ax.add_patch(rect)

    # Add text
    text_y = -0.2
    text_x = 87
    ax.text(
        text_x, text_y, f"{100*mcv_missed:.1f}% unidentified", color="red", fontsize=45
    )

    plt.tight_layout()
    plt.savefig("outs/figures/MCV_ferrlessthan15_violin.pdf")
    plt.close()

    # MCH
    mch_missed = sum(df_low_ferr["MCH_pred_bl"] == 0.0) / len(df_low_ferr)
    print(
        "Number of donors with ferritin < 15µg/L unidentified by MCH:",
        sum(df_low_ferr["MCH_pred_bl"] == 0.0),
    )

    # setting the dimensions of the plot
    fig, ax = plt.subplots(figsize=(15, 5))

    sns.violinplot(data=df_low_ferr, x="MCH_pg_bl", color="tab:green", ax=ax)
    plt.vlines(
        x=mch_low,
        ymin=-0.5,
        ymax=0.5,
        color="red",
        linestyle="--",
        label="Reference low",
        linewidth=10,
    )
    # plt.xlabel("Mean corpuscular haemoglobin (pg)", fontsize=25)
    plt.xlabel("MCH (pg)", fontsize=30)
    plt.xticks(fontsize=30)
    # plt.legend(fontsize=15)

    # Add shaded rectangle
    ax = plt.gca()
    rect = patches.Rectangle(
        (mch_low, -0.45),
        height=0.9,
        width=36.3 - mch_low,
        linewidth=1,
        edgecolor="none",
        facecolor="red",
        alpha=0.1,
        zorder=-1,
    )
    ax.add_patch(rect)

    # Add text
    text_y = -0.2
    text_x = 26.5
    ax.text(
        text_x, text_y, f"{100*mch_missed:.1f}% unidentified", color="red", fontsize=45
    )

    plt.tight_layout()
    plt.savefig("outs/figures/MCH_ferrlessthan15_violin.pdf")
    plt.close()

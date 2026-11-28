import argparse

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from irondeficiency.config import get_params
from irondeficiency.io import read_crypt
from irondeficiency.metrics import sensitivity, specificity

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

    df = read_crypt(f"{out_dir}/data/INTERVAL_preprocessed_{args.type}.crypt")

    # print some basic stats per BMI bracket
    for bmi_bracket in ["<18.5", "18.5-25", "25-30", "30-40", ">40"]:
        relevant_df = df[df["subject_bmi_bracket_bl"] == bmi_bracket].dropna(
            subset=["FERR_bl", "CRP_bl", "TSAT_bl", "RET_He_pg_bl", "HYPO_He_PCT_bl"]
        )
        print(f"BMI bracket: {bmi_bracket}")
        print("Mean ferritin:", relevant_df["FERR_bl"].mean())
        print("Mean CRP:", relevant_df["CRP_bl"].mean())
        print("Mean TSAT:", relevant_df["TSAT_bl"].mean())
        print("Mean RET-He:", relevant_df["RET_He_pg_bl"].mean())
        print("Mean Hypo-He:", relevant_df["HYPO_He_PCT_bl"].mean())
        print("")
        print(
            f"Ferritin <15µg/L: {sum(relevant_df['FERR_bl']<15)}/{len(relevant_df)} ({100*sum(relevant_df['FERR_bl']<15)/len(relevant_df):.2f} %)"
        )
        print(
            f"Transferrin saturation <20%: {sum(relevant_df['TSAT_bl']<20)}/{len(relevant_df)} ({100*sum(relevant_df['TSAT_bl']<20)/len(relevant_df):.2f} %)"
        )
        print(
            f"RET-He <29.3pg: {sum(relevant_df['RET_He_pg_bl']<29.3)}/{len(relevant_df)} ({100*sum(relevant_df['RET_He_pg_bl']<29.3)/len(relevant_df):.2f} %)"
        )

        print("")
        print("")

    # make plots for people who drop at least 10 g/L in HGB over 2 years
    hgb_drops = df[(df["hgb_drop_24m"] == 1.0) & (df["CRP_24m"] < 5)]
    bls = hgb_drops[
        [
            "FERR_bl",
            "MCV_fL_bl",
            "MCH_pg_bl",
            "RET_He_pg_bl",
            "HYPO_He_PCT_bl",
            "subject_bmi_bracket_bl",
            "FBC_subject_age_bracket_bl",
        ]
    ]
    bls.rename(
        columns={
            "FERR_bl": "Ferritin",
            "MCV_fL_bl": "MCV",
            "MCH_pg_bl": "MCH",
            "RET_He_pg_bl": "RET-He",
            "HYPO_He_PCT_bl": "HYPO-He",
            "subject_bmi_bracket_bl": "BMI bracket",
            "FBC_subject_age_bracket_bl": "Age bracket",
        },
        inplace=True,
    )
    bls["timepoint"] = "BL"
    twoyears = hgb_drops[
        [
            "FERR_24m",
            "MCV_fL_24m",
            "MCH_pg_24m",
            "RET_He_pg_24m",
            "HYPO_He_PCT_24m",
            "subject_bmi_bracket_bl",
            "FBC_subject_age_bracket_24m",
        ]
    ]
    twoyears.rename(
        columns={
            "FERR_24m": "Ferritin",
            "MCV_fL_24m": "MCV",
            "MCH_pg_24m": "MCH",
            "RET_He_pg_24m": "RET-He",
            "HYPO_He_PCT_24m": "HYPO-He",
            "subject_bmi_bracket_bl": "BMI bracket",
            "FBC_subject_age_bracket_24m": "Age bracket",
        },
        inplace=True,
    )
    twoyears["timepoint"] = "24M"

    hgb_drops_plot = pd.concat([bls, twoyears])

    # BMI bracket vs ferritin boxplot
    sns.boxplot(
        data=hgb_drops_plot[hgb_drops_plot["timepoint"] == "24M"],
        x="timepoint",
        y="Ferritin",
        hue="BMI bracket",
        showfliers=False,
        hue_order=["<18.5", "18.5-25", "25-30", "30-40"],  # , ">40"],
    )
    plt.xticks(labels=[], ticks=[0.0])
    plt.xlabel("")
    plt.ylabel("Ferritin (µg/L)", fontsize=20)
    plt.yticks(fontsize=18)
    plt.legend(title="BMI", fontsize=20, title_fontsize=20, loc="upper left")
    plt.hlines(
        y=15, xmin=-0.5, xmax=0.5, color="red", linestyle="--", linewidth=5, zorder=10
    )
    plt.xlim(-0.6, 0.6)
    plt.tight_layout()
    plt.savefig("outs/figures/ferritin_bmi_hgbdrops_24M.pdf")
    plt.clf()

    # Age bracket vs ferritin boxplot
    sns.boxplot(
        data=hgb_drops_plot[hgb_drops_plot["timepoint"] == "24M"],
        x="timepoint",
        y="Ferritin",
        hue="Age bracket",
        showfliers=False,
        hue_order=["18-30", "30-50", ">50"],
    )
    plt.xticks(labels=[], ticks=[0.0])
    plt.xlabel("")
    plt.ylabel("Ferritin (µg/L)", fontsize=20)
    plt.yticks(fontsize=18)
    plt.legend(title="Age (years)", fontsize=20, title_fontsize=20, loc="upper left")
    plt.hlines(
        y=15, xmin=-0.5, xmax=0.5, color="red", linestyle="--", linewidth=5, zorder=10
    )
    plt.xlim(-0.6, 0.6)
    plt.tight_layout()
    plt.savefig("outs/figures/ferritin_age_hgbdrops_24M.pdf")
    plt.clf()

    # print sensitivity and specificity for ferritin <15µg/L per BMI bracket for df
    for bmi_bracket in ["<18.5", "18.5-25", "25-30", "30-40", ">40"]:
        relevant_df = df[df["subject_bmi_bracket_bl"] == bmi_bracket]
        relevant_df = relevant_df.dropna(subset=["ferrlow_24m", "hgb_drop_24m"])
        print(f"BMI bracket: {bmi_bracket}")
        print(
            f"Ferritin <15µg/L: {sum(relevant_df['ferrlow_24m'])}/{len(relevant_df)} ({100*sum(relevant_df['ferrlow_24m'])/len(relevant_df):.2f} %)"
        )
        print(
            "Sensitivity of ferritin <15µg/L:",
            sensitivity(
                y_pred=relevant_df["ferrlow_24m"].astype(int).values,
                y_true=relevant_df["hgb_drop_24m"].astype(int).values,
            ),
        )
        print(
            "Specificity of ferritin <15µg/L:",
            specificity(
                y_pred=relevant_df["ferrlow_24m"].astype(int).values,
                y_true=relevant_df["hgb_drop_24m"].astype(int).values,
            ),
        )

import argparse
import importlib

import pandas as pd
import seaborn as sns

from irondeficiency.config import get_params
from irondeficiency.io import read_crypt

sns.set_theme()
sns.set(rc={"figure.dpi": 150})
sns.set_style("whitegrid", {"legend.frameon": True, "grid.linestyle": "--"})

import matplotlib

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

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

    df = df.dropna(subset=["FERR_bl", "HGB_g_L_bl"])

    import plotly.graph_objects as go

    # have tried to select only who doesn't have reportedly taken iron, but made almost no difference and the reporting is so
    # vague anyway that it's probably cleaner to just leave them in
    harshest_trialarm = df["subject_trial_arm_severity"] == 3.0
    males = (df["subject_gender"] == "M") & harshest_trialarm
    # & (~(df["subject_ironSupp_otc_24m"]==1)) & (~(df["subject_ironSupp_gp_24m"]==1))
    females = (df["subject_gender"] == "F") & harshest_trialarm
    # & (~(df["subject_ironSupp_otc_24m"]==1)) & (~(df["subject_ironSupp_gp_24m"]==1))
    ferrlow_bl = df["FERR_bl"] < 15
    ferrlow_24m = df["FERR_24m"] < 15
    lowstores_bl = (df["FERR_bl"] >= 15) & (df["FERR_bl"] <= 30)
    lowstores_24m = (df["FERR_24m"] >= 15) & (df["FERR_24m"] <= 30)
    replete_bl = df["FERR_bl"] > 30
    replete_24m = df["FERR_24m"] > 30
    # since everything above is based on whether ferritin measurement exists or not we will keep this convention
    dropout_overall = (df["FERR_24m"].isna()) & (df["FERR_bl"].notna())
    dropout_hb = (df["subject_lowHb_deferrals_24m"] > 0) & dropout_overall
    # since dropout is not to be trusted anymore, we will use low Hb deferrals instead
    was_deferred = df["subject_lowHb_deferrals_24m"] > 0
    # let's redefine the 24m numbers to not include deferred donors
    ferrlow_24m = ferrlow_24m & ~was_deferred
    lowstores_24m = lowstores_24m & ~was_deferred
    replete_24m = replete_24m & ~was_deferred

    new_donor = df["subject_newDonor"].astype(bool)
    menopause = df["menopause_bl"] == "yes"
    not_menopause = df["menopause_bl"] == "no"

    y_ir_m_bl = 0.1
    y_ls_m_bl = 0.23
    y_id_m_bl = 0.3
    y_ir_f_bl = 0.55
    y_ls_f_bl = 0.66
    y_id_f_bl = 0.75
    y_ir_m_24m = y_ir_m_bl - 0.03
    y_ls_m_24m = y_ls_m_bl - 0.0
    y_id_m_24m = y_id_m_bl - 0.0
    y_ir_f_24m = y_ir_f_bl - 0.01
    y_ls_f_24m = y_ls_f_bl
    y_id_f_24m = y_id_f_bl
    y_ld_m_24m = y_id_m_24m + 0.07
    y_ld_f_24m = y_id_f_24m + 0.09

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="fixed",
                node=dict(
                    pad=50,
                    thickness=10,
                    line=dict(color="black", width=0.5),
                    label=[
                        "Iron replete",  # BL
                        "Low iron stores",  # BL
                        "Iron deficient",  # BL
                        "Iron replete",  # BL
                        "Low iron stores",  # BL
                        "Iron deficient",  # BL
                        "Iron replete",  # 24m
                        "Low iron stores",  # 24m
                        "Iron deficient",  # 24m
                        "Iron replete",  # 24m
                        "Low iron stores",  # 24m
                        "Iron deficient",  # 24m
                        # "Hb deferral dropout",  # 24m
                        # "Hb deferral dropout",  # 24m
                        "Deferral",  # 24m
                        "Deferral",  # 24m
                    ],
                    x=[
                        0.01,
                        0.01,
                        0.01,
                        0.01,
                        0.01,
                        0.01,
                        0.99,
                        0.99,
                        0.99,
                        0.99,
                        0.99,
                        0.99,
                        0.99,
                        0.99,
                    ],
                    y=[
                        y_ir_m_bl,
                        y_ls_m_bl,
                        y_id_m_bl,
                        y_ir_f_bl,
                        y_ls_f_bl,
                        y_id_f_bl,
                        y_ir_m_24m,
                        y_ls_m_24m,
                        y_id_m_24m,
                        y_ir_f_24m,
                        y_ls_f_24m,
                        y_id_f_24m,
                        y_ld_m_24m,
                        y_ld_f_24m,
                    ],
                    color=[
                        "blue",
                        "orange",
                        "red",
                        "blue",
                        "orange",
                        "red",
                        "blue",
                        "orange",
                        "red",
                        "blue",
                        "orange",
                        "red",
                        "grey",
                        "grey",
                    ],
                    # font = dict(size=12),
                ),
                link=dict(
                    # arrowlen=15,
                    source=[
                        0,
                        0,
                        0,
                        0,
                        1,
                        1,
                        1,
                        1,
                        2,
                        2,
                        2,
                        2,
                        3,
                        3,
                        3,
                        3,
                        4,
                        4,
                        4,
                        4,
                        5,
                        5,
                        5,
                        5,
                    ],  # indices correspond to labels, eg A1, A2, A1, B1, ...
                    target=[
                        6,
                        7,
                        8,
                        12,
                        6,
                        7,
                        8,
                        12,
                        6,
                        7,
                        8,
                        12,
                        9,
                        10,
                        11,
                        13,
                        9,
                        10,
                        11,
                        13,
                        9,
                        10,
                        11,
                        13,
                    ],
                    value=[
                        sum(males & replete_bl & replete_24m),
                        sum(males & replete_bl & lowstores_24m),
                        sum(males & replete_bl & ferrlow_24m),
                        sum(males & replete_bl & was_deferred),
                        sum(males & lowstores_bl & replete_24m),
                        sum(males & lowstores_bl & lowstores_24m),
                        sum(males & lowstores_bl & ferrlow_24m),
                        sum(males & lowstores_bl & was_deferred),
                        sum(males & ferrlow_bl & replete_24m),
                        sum(males & ferrlow_bl & lowstores_24m),
                        sum(males & ferrlow_bl & ferrlow_24m),
                        sum(males & ferrlow_bl & was_deferred),
                        sum(females & replete_bl & replete_24m),
                        sum(females & replete_bl & lowstores_24m),
                        sum(females & replete_bl & ferrlow_24m),
                        sum(females & replete_bl & was_deferred),
                        sum(females & lowstores_bl & replete_24m),
                        sum(females & lowstores_bl & lowstores_24m),
                        sum(females & lowstores_bl & ferrlow_24m),
                        sum(females & lowstores_bl & was_deferred),
                        sum(females & ferrlow_bl & replete_24m),
                        sum(females & ferrlow_bl & lowstores_24m),
                        sum(females & ferrlow_bl & ferrlow_24m),
                        sum(females & ferrlow_bl & was_deferred),
                    ],
                    color=[  # colour based on where you started
                        "lightblue",
                        "lightblue",
                        "lightblue",
                        "lightblue",
                        "bisque",
                        "bisque",
                        "bisque",
                        "bisque",
                        "salmon",
                        "salmon",
                        "salmon",
                        "salmon",
                        "lightblue",
                        "lightblue",
                        "lightblue",
                        "lightblue",
                        "bisque",
                        "bisque",
                        "bisque",
                        "bisque",
                        "salmon",
                        "salmon",
                        "salmon",
                        "salmon",
                    ],
                ),
            )
        ]
    )

    vals = fig.data[0]["link"]["value"]
    node_coordinates_male = [
        (-0.08, 1.02 - y_ir_m_bl),
        (-0.08, 1.02 - y_ls_m_bl),
        (-0.08, 1.02 - y_id_m_bl),
        (1.08, 1.02 - y_ir_m_24m),
        (1.08, 1.02 - y_ls_m_24m),
        (1.08, 1.02 - y_id_m_24m),
        (1.08, 1.0 - y_ld_m_24m),
    ]
    node_coordinates_female = [
        (-0.08, 1.0 - y_ir_f_bl),
        (-0.08, 1.0 - y_ls_f_bl),
        (-0.08, 0.98 - y_id_f_bl),
        (1.08, 1.0 - y_ir_f_24m),
        (1.08, 0.98 - y_ls_f_24m),
        (1.08, 0.98 - y_id_f_24m),
        (1.08, 0.98 - y_ld_f_24m),
    ]
    node_numbers_male = [
        vals[0] + vals[1] + vals[2] + vals[3],
        vals[4] + vals[5] + vals[6] + vals[7],
        vals[8] + vals[9] + vals[10] + vals[11],
        vals[0] + vals[4] + vals[8],
        vals[1] + vals[5] + vals[9],
        vals[2] + vals[6] + vals[10],
        vals[3] + vals[7] + vals[11],
    ]
    node_numbers_female = [
        vals[12] + vals[13] + vals[14] + vals[15],
        vals[16] + vals[17] + vals[18] + vals[19],
        vals[20] + vals[21] + vals[22] + vals[23],
        vals[12] + vals[16] + vals[20],
        vals[13] + vals[17] + vals[21],
        vals[14] + vals[18] + vals[22],
        vals[15] + vals[19] + vals[23],
    ]
    num_males = sum(node_numbers_male[0:3])
    num_females = sum(node_numbers_female[0:3])

    for i, number in enumerate(node_numbers_male):
        fig.add_annotation(
            x=node_coordinates_male[i][0],
            y=node_coordinates_male[i][1],
            xref="paper",
            yref="paper",
            text=f"{100*number/num_males:.0f}%",
            showarrow=False,
            font=dict(
                # family="Courier New, monospace",
                size=16,
                color="black",
            ),
            # align="center",
        )

    for i, number in enumerate(node_numbers_female):
        fig.add_annotation(
            x=node_coordinates_female[i][0],
            y=node_coordinates_female[i][1],
            xref="paper",
            yref="paper",
            text=f"{100*number/num_females:.0f}%",
            showarrow=False,
            font=dict(
                # family="Courier New, monospace",
                size=16,
                color="black",
            ),
            # align="center",
        )

    fig.add_annotation(
        x=0,
        y=1.02,
        xref="paper",
        yref="paper",
        text="Males",
        showarrow=False,
        font=dict(
            # family="Courier New, monospace",
            size=20,
            color="black",
        ),
        # align="center",
    )

    fig.add_annotation(
        x=0,
        y=0.52,
        xref="paper",
        yref="paper",
        text="Females",
        showarrow=False,
        font=dict(
            # family="Courier New, monospace",
            size=20,
            color="black",
        ),
        # align="center",
    )

    fig.add_annotation(
        x=0,
        y=0.07,
        xref="paper",
        yref="paper",
        text="Baseline",
        showarrow=False,
        font=dict(
            # family="Courier New, monospace",
            size=20,
            color="black",
        ),
        # align="center",
    )

    fig.add_annotation(
        x=1,
        y=0.07,
        xref="paper",
        yref="paper",
        text="24 months",
        showarrow=False,
        font=dict(
            # family="Courier New, monospace",
            size=20,
            color="black",
        ),
        # align="center",
    )

    fig.update_layout(
        # title_text="Baseline to 24M",
        font=dict(size=16),
        width=800,  # Adjust width here
        height=800,  # Adjust height here
        xaxis={
            "showgrid": False,  # thin lines in the background
            "zeroline": False,  # thick line at x=0
            "visible": False,  # numbers below
        },
        yaxis={
            "showgrid": False,  # thin lines in the background
            "zeroline": False,  # thick line at x=0
            "visible": False,  # numbers below
        },
        plot_bgcolor="rgba(0,0,0,0)",
    )

    fig.write_image("outs/figures/sankey_bl_24m.pdf")

    # MAKE TABLES
    # Table 1 - Baseline characteristics
    num_males_bl = (
        sum(males & replete_bl) + sum(males & lowstores_bl) + sum(males & ferrlow_bl)
    )
    num_females_bl = (
        sum(females & replete_bl)
        + sum(females & lowstores_bl)
        + sum(females & ferrlow_bl)
    )
    num_pre_menopause_bl = (
        sum(not_menopause & replete_bl)
        + sum(not_menopause & lowstores_bl)
        + sum(not_menopause & ferrlow_bl)
    )
    num_post_menopause_bl = (
        sum(menopause & replete_bl)
        + sum(menopause & lowstores_bl)
        + sum(menopause & ferrlow_bl)
    )
    num_newdonor_males_bl = (
        sum(males & replete_bl & new_donor)
        + sum(males & lowstores_bl & new_donor)
        + sum(males & ferrlow_bl & new_donor)
    )
    num_newdonor_females_bl = (
        sum(females & replete_bl & new_donor)
        + sum(females & lowstores_bl & new_donor)
        + sum(females & ferrlow_bl & new_donor)
    )
    table1 = {
        "Group": [
            "Number of donors",
            "Percentage iron replete",
            "Percentage low stores",
            "Percentage iron deficient",
        ],
        "Males": [
            num_males_bl,
            100 * sum(males & replete_bl) / num_males_bl,
            100 * sum(males & lowstores_bl) / num_males_bl,
            100 * sum(males & ferrlow_bl) / num_males_bl,
        ],
        "Females": [
            num_females_bl,
            100 * sum(females & replete_bl) / num_females_bl,
            100 * sum(females & lowstores_bl) / num_females_bl,
            100 * sum(females & ferrlow_bl) / num_females_bl,
        ],
        "Pre-menopause": [
            num_pre_menopause_bl,
            100 * sum(not_menopause & replete_bl) / num_pre_menopause_bl,
            100 * sum(not_menopause & lowstores_bl) / num_pre_menopause_bl,
            100 * sum(not_menopause & ferrlow_bl) / num_pre_menopause_bl,
        ],
        "Post-menopause": [
            num_post_menopause_bl,
            100 * sum(menopause & replete_bl) / num_post_menopause_bl,
            100 * sum(menopause & lowstores_bl) / num_post_menopause_bl,
            100 * sum(menopause & ferrlow_bl) / num_post_menopause_bl,
        ],
        "Males - 1st time donors": [
            num_newdonor_males_bl,
            100 * sum(males & new_donor & replete_bl) / num_newdonor_males_bl,
            100 * sum(males & new_donor & lowstores_bl) / num_newdonor_males_bl,
            100 * sum(males & new_donor & ferrlow_bl) / num_newdonor_males_bl,
        ],
        "Females - 1st time donors": [
            num_newdonor_females_bl,
            100 * sum(females & new_donor & replete_bl) / num_newdonor_females_bl,
            100 * sum(females & new_donor & lowstores_bl) / num_newdonor_females_bl,
            100 * sum(females & new_donor & ferrlow_bl) / num_newdonor_females_bl,
        ],
    }
    df_table1 = pd.DataFrame(table1)
    df_table1.to_csv("outs/csv_outs/irongroups_bl.csv", index=False)

    # Table 2 - 24 months characteristics
    num_males_24m = (
        sum(males & replete_24m)
        + sum(males & lowstores_24m)
        + sum(males & ferrlow_24m)
        # + sum(males & dropout)
        # + sum(males & dropout_overall)
    )
    num_females_24m = (
        sum(females & replete_24m)
        + sum(females & lowstores_24m)
        + sum(females & ferrlow_24m)
        # + sum(females & dropout)
        # + sum(females & dropout_overall)
    )
    num_pre_menopause_24m = (
        sum(not_menopause & replete_24m)
        + sum(not_menopause & lowstores_24m)
        + sum(not_menopause & ferrlow_24m)
        # + sum(not_menopause & dropout)
        # + sum(not_menopause & dropout_overall)
    )
    num_post_menopause_24m = (
        sum(menopause & replete_24m)
        + sum(menopause & lowstores_24m)
        + sum(menopause & ferrlow_24m)
        # + sum(menopause & dropout)
        # + sum(menopause & dropout_overall)
    )
    num_newdonor_males_24m = (
        sum(males & replete_24m & new_donor)
        + sum(males & lowstores_24m & new_donor)
        + sum(males & ferrlow_24m & new_donor)
        # + sum(males & dropout & new_donor)
        # + sum(males & dropout_overall & new_donor)
    )
    num_newdonor_females_24m = (
        sum(females & replete_24m & new_donor)
        + sum(females & lowstores_24m & new_donor)
        + sum(females & ferrlow_24m & new_donor)
        # + sum(females & dropout & new_donor)
        # + sum(females & dropout_overall & new_donor)
    )
    table2 = {
        "Group": [
            "Number of donors",
            "Percentage iron replete",
            "Percentage low stores",
            "Percentage iron deficient",
            "Number Hb deferral dropout",
            "Number overall dropout",
        ],
        "Males": [
            num_males_24m,
            100 * sum(males & replete_24m) / num_males_24m,
            100 * sum(males & lowstores_24m) / num_males_24m,
            100 * sum(males & ferrlow_24m) / num_males_24m,
            sum(males & dropout_hb),
            sum(males & dropout_overall),
        ],
        "Females": [
            num_females_24m,
            100 * sum(females & replete_24m) / num_females_24m,
            100 * sum(females & lowstores_24m) / num_females_24m,
            100 * sum(females & ferrlow_24m) / num_females_24m,
            sum(females & dropout_hb),
            sum(females & dropout_overall),
        ],
        "Pre-menopause": [
            num_pre_menopause_24m,
            100 * sum(not_menopause & replete_24m) / num_pre_menopause_24m,
            100 * sum(not_menopause & lowstores_24m) / num_pre_menopause_24m,
            100 * sum(not_menopause & ferrlow_24m) / num_pre_menopause_24m,
            sum(not_menopause & dropout_hb),
            sum(not_menopause & dropout_overall),
        ],
        "Post-menopause": [
            num_post_menopause_24m,
            100 * sum(menopause & replete_24m) / num_post_menopause_24m,
            100 * sum(menopause & lowstores_24m) / num_post_menopause_24m,
            100 * sum(menopause & ferrlow_24m) / num_post_menopause_24m,
            sum(menopause & dropout_hb),
            sum(menopause & dropout_overall),
        ],
        "Males - 1st time donors": [
            num_newdonor_males_24m,
            100 * sum(males & new_donor & replete_24m) / num_newdonor_males_24m,
            100 * sum(males & new_donor & lowstores_24m) / num_newdonor_males_24m,
            100 * sum(males & new_donor & ferrlow_24m) / num_newdonor_males_24m,
            sum(males & new_donor & dropout_hb),
            sum(males & new_donor & dropout_overall),
        ],
        "Females - 1st time donors": [
            num_newdonor_females_24m,
            100 * sum(females & new_donor & replete_24m) / num_newdonor_females_24m,
            100 * sum(females & new_donor & lowstores_24m) / num_newdonor_females_24m,
            100 * sum(females & new_donor & ferrlow_24m) / num_newdonor_females_24m,
            sum(females & new_donor & dropout_hb),
            sum(females & new_donor & dropout_overall),
        ],
    }
    df_table2 = pd.DataFrame(table2)
    df_table2.to_csv("outs/csv_outs/irongroups_24m.csv", index=False)

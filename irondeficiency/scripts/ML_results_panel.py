import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    f1_score,
    balanced_accuracy_score,
)

from irondeficiency.metrics import sensitivity, specificity
from irondeficiency.ml_model_evaluation import find_thresholds
from irondeficiency.figures import init_paper_figures
from irondeficiency.io import read_crypt
from irondeficiency.paper_style import WONG_COLORS
from irondeficiency.plotting_utils import format_with_unit
from irondeficiency.results_panel.classification import iron_class
from irondeficiency.results_panel.curves import plot_curves_by_trial_arm
from irondeficiency.results_panel.boxplots import make_boxplot_df
from irondeficiency.results_panel.calibration import sigmoid_calibration
from irondeficiency.results_panel.confusion import save_severity_confusion
from irondeficiency.results_panel.sens_by_hb import HB_LABELS, compute_sens_by_hb
from irondeficiency.results_panel.decision_boundary import (
    draw_svm_contour,
    fit_svm_decision_grid,
    fit_svm_line_diagnostic,
)

import os
import argparse

# --- Imports hoisted from former module-level body (now main()) ---
# These were originally module-level re-imports; kept at module scope
# so they don't shadow earlier uses as function locals.
from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
    )
from irondeficiency.ml_model_evaluation import (
        find_best_sensspec_threshold,
    )
from sklearn.metrics import recall_score, precision_score
import pickle
import shap
from irondeficiency.ml_model_evaluation import (
        plot_confusion_matrix_with_severity_single_run,
        plot_confusion_matrix_with_severity_heatmap,
    )
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.gridspec as gridspec
import glob
from scipy import stats
from scipy.stats import mannwhitneyu



def main(args):

    # sns.set_theme(
    #     context="talk", style="whitegrid", palette="colorblind"
    # )  # , font_scale=1.2)
    # sns.set(rc={"figure.dpi": 150})
    # sns.set_style("whitegrid", {"legend.frameon": True, "grid.linestyle": "--"})
    SEABORN_PALETTE = "colorblind"
    seaborn_colors = []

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
    RANDOM_SEED = 7

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    fig_path = "outs/figures/results_figures_final/"
    csv_path = "outs/csv_outs/results_final/"


    init_paper_figures(use_tight_layout=True)

    # # Add siunitx to LaTeX preamble
    # plt.rcParams["text.latex.preamble"] = (
    #     r"\usepackage{amsmath} \usepackage{amssymb} \usepackage{sfmath} \usepackage{siunitx} \sisetup{per-mode=symbol}"
    # )


    # from matplotlib import rc

    # rc("font", **{"family": "sans-serif", "sans-serif": ["Arial"]})
    # rc('font',**{'family':'serif','serif':['Times']})
    # rc('text', usetex=True)


    # import matplotlib.font_manager

    # matplotlib.font_manager.get_font_names()


    # ### Data loading


    NAID = args.naid
    SEX = args.sex
    INCLUDE_RETHE = not args.without_rethe

    if NAID:
        fig_path = "outs/figures/results_figures_final_NAID/"
        csv_path = "outs/csv_outs/results_final_NAID/"

    variant_suffix = "with_rethe" if INCLUDE_RETHE else "without_rethe"
    fig_path = os.path.join(fig_path.rstrip("/"), variant_suffix) + "/"
    csv_path = os.path.join(csv_path.rstrip("/"), variant_suffix) + "/"
    os.makedirs(fig_path, exist_ok=True)
    os.makedirs(csv_path, exist_ok=True)


    # model_names = [
    #     "Standard CBC\nRandom Forest",
    #     "HD-CBC\nRandom Forest",
    #     "Raw CBC\nNeural Network",
    # ]

    model_names = [
        "EHR-CBC\n(XGBoost)",
        "HD-CBC\n(XGBoost)",
        "R-CBC\n(DeepCBC)",
    ]
    if INCLUDE_RETHE:
        model_names.insert(1, "EHR-CBC\nw/ RET-He\n(XGBoost)")
    MODEL_COLORS = {
        "EHR-CBC\n(XGBoost)": WONG_COLORS[0],  # blue
        "EHR-CBC\nw/ RET-He\n(XGBoost)": WONG_COLORS[5],  # sky blue
        "HD-CBC\n(XGBoost)": WONG_COLORS[2],  # bluish green
        "R-CBC\n(DeepCBC)": WONG_COLORS[4],  # vermillion
    }
    seaborn_colors = [MODEL_COLORS[name] for name in model_names]

    testset_files = [
        "/path/to/repo/outs/model_predictions/ferrlessthan15_alltimepoints_predictions_xgboost_standard_FBC_alltimepoints.csv",
        "/path/to/repo/outs/model_predictions/ferrlessthan15_alltimepoints_predictions_xgboost_HD_FBC_uncorr_alltimepoints.csv",
        "/path/to/outputs/deltadahl_ferritin_results/250501_test_predictions.csv",
    ]
    if INCLUDE_RETHE:
        testset_files.append(
            "/path/to/repo/outs/model_predictions/ferrlessthan15_alltimepoints_predictions_xgboost_standard_FBC_RetHe_alltimepoints.csv"
        )

    standard_df = pd.read_csv(testset_files[0])
    hd_df = pd.read_csv(testset_files[1])
    raw_df = pd.read_csv(testset_files[2])
    rethe_df = pd.read_csv(testset_files[3]) if INCLUDE_RETHE else None
    # raw_df["y_pred"] = raw_df["y_pred_proba"].apply(lambda x: 1 if x > 0.5 else 0)

    raw_val_df = pd.read_csv(
        "/path/to/outputs/deltadahl_ferritin_results/250501_val_predictions.csv"
    )

    raw_val_df = raw_val_df.rename(
        columns={
            "Prediction Probability": "y_pred_proba",
            "True Class": "y_true",
            "Predicted Class": "y_pred",
        }
    )
    raw_df = raw_df.rename(
        columns={
            "Prediction Probability": "y_pred_proba",
            "True Class": "y_true",
            "Predicted Class": "y_pred",
        }
    )
    raw_df["ferritin"] = raw_df["FERR"]

    common_test_sample_nos = (
        set(standard_df["Sample No."].unique())
        .intersection(set(hd_df["Sample No."].unique()))
        .intersection(set(raw_df["Sample No."].unique()))
    )
    if INCLUDE_RETHE:
        common_test_sample_nos = common_test_sample_nos.intersection(
            set(rethe_df["Sample No."].unique())
        )
    print("Standard CBC test shape before filtering: ", standard_df.shape)
    standard_df = standard_df[standard_df["Sample No."].isin(common_test_sample_nos)]
    print("Standard CBC test shape after filtering: ", standard_df.shape)
    print("HD-CBC test shape before filtering: ", hd_df.shape)
    hd_df = hd_df[hd_df["Sample No."].isin(common_test_sample_nos)]
    print("HD-CBC test shape after filtering: ", hd_df.shape)
    print("R-CBC test shape before filtering: ", raw_df.shape)
    raw_df = raw_df[raw_df["Sample No."].isin(common_test_sample_nos)]
    print("R-CBC test shape after filtering: ", raw_df.shape)
    if INCLUDE_RETHE:
        print("EHR-CBC w/ RET-He test shape before filtering: ", rethe_df.shape)
        rethe_df = rethe_df[rethe_df["Sample No."].isin(common_test_sample_nos)]
        print("EHR-CBC w/ RET-He test shape after filtering: ", rethe_df.shape)


    # train_path=r"${out_dir}/data/train_test_splits/INTERVAL_decrypted_train_HD_FBC_alltimepoints_ferritin_15_pgs_False.crypt"
    #
    # val_path=r"${out_dir}/data/train_test_splits/INTERVAL_decrypted_val_HD_FBC_alltimepoints_ferritin_15_pgs_False.crypt"
    #
    # test_path=r"${out_dir}/data/train_test_splits/INTERVAL_decrypted_test_HD_FBC_alltimepoints_ferritin_15_pgs_False.crypt"


    training_data = read_crypt(
        "/path/to/outputs/data/train_test_splits/INTERVAL_decrypted_train_HD_FBC_alltimepoints_ferritin_15_pgs_False.crypt"
    )
    validation_data = read_crypt(
        "/path/to/outputs/data/train_test_splits/INTERVAL_decrypted_val_HD_FBC_alltimepoints_ferritin_15_pgs_False.crypt"
    )
    test_data = read_crypt(
        "/path/to/outputs/data/train_test_splits/INTERVAL_decrypted_test_HD_FBC_alltimepoints_ferritin_15_pgs_False.crypt"
    )


    standard_df.shape, hd_df.shape, raw_df.shape


    print(
        f"Training data shape: {training_data.shape}, Validation data shape: {validation_data.shape}, Test data shape: {test_data.shape}"
    )
    print(
        "Together: ", training_data.shape[0] + validation_data.shape[0] + test_data.shape[0]
    )
    print("Number of individuals in training data: ", training_data["subject_ID"].nunique())
    print(
        "Number of individuals in validation data: ",
        validation_data["subject_ID"].nunique(),
    )
    print("Number of individuals in test data: ", test_data["subject_ID"].nunique())


    del training_data, validation_data, test_data




    # Fit sigmoid calibration using validation data
    calib_params, calibrate_fn = sigmoid_calibration(
        raw_val_df["y_pred_proba"].values, raw_val_df["y_true"].values
    )

    print(f"Calibration parameters (a, b): {calib_params}")

    # Apply calibration to validation data for visualization
    raw_val_df["y_calibrated_proba"] = calibrate_fn(raw_val_df["y_pred_proba"].values)
    raw_df["y_pred_proba"] = calibrate_fn(raw_df["y_pred_proba"].values)



    sensspec_threshold = find_best_sensspec_threshold(
        raw_val_df["y_true"], raw_val_df["y_calibrated_proba"]
    )
    raw_df["y_pred"] = raw_df["y_pred_proba"].apply(
        lambda x: 1 if x > sensspec_threshold else 0
    )
    raw_df["used_threshold"] = sensspec_threshold

    print(sensspec_threshold)


    raw_thresholds_outputs = find_thresholds(
        [raw_val_df["y_true"].values], [raw_val_df["y_pred_proba"].values], 0.95
    )
    raw_thresholds_outputs


    sensitivity(raw_df["y_true"], raw_df["y_pred"]), specificity(
        raw_df["y_true"], raw_df["y_pred"]
    )



    df_long = read_crypt(
        "/path/to/outputs/data/INTERVAL_preprocessed_decrypted_long.crypt"
    )

    raw_df = raw_df.merge(df_long, on="Sample No.", how="left")


    df_long.shape


    df_long["subject_ID"].nunique(), df_long["Sample No."].nunique()


    if NAID:
        standard_df = standard_df[standard_df["HGB_pred"] == 0]
        hd_df = hd_df[hd_df["HGB_pred"] == 0]
        raw_df = raw_df[raw_df["HGB_pred"] == 0]
        if INCLUDE_RETHE:
            rethe_df = rethe_df[rethe_df["HGB_pred"] == 0]


    df_list = [
        standard_df,
        hd_df,
        raw_df,
    ]
    if INCLUDE_RETHE:
        df_list.insert(1, rethe_df)


    # decode subject_gender back from 0 to "F" and 1 to "M"
    standard_df["subject_gender"] = standard_df["subject_gender"].map({0: "M", 1: "F"})
    hd_df["subject_gender"] = hd_df["subject_gender"].map({0: "M", 1: "F"})
    if INCLUDE_RETHE:
        rethe_df["subject_gender"] = rethe_df["subject_gender"].map({0: "M", 1: "F"})


    df_test = read_crypt(
        "/path/to/outputs/data/train_test_splits/INTERVAL_decrypted_test_HD_FBC_uncorr_alltimepoints_ferritin_15_pgs_False.crypt"
    )

    if NAID:
        df_test = df_test[df_test["HGB_pred"] == 0]


    df_test.shape


    df_test["subject_newDonor"]


    current_screening_df = df_test[
        ["currentscreening_pred", "ferrlow", "HGB_g_L", "subject_gender"]
    ].dropna()


    current_screening_df["nhsbt_pred"] = 0
    current_screening_df.loc[
        (current_screening_df["HGB_g_L"] < 135)
        & (current_screening_df["subject_gender"] == 1),
        "nhsbt_pred",
    ] = 1
    current_screening_df.loc[
        (current_screening_df["HGB_g_L"] < 125)
        & (current_screening_df["subject_gender"] == 0),
        "nhsbt_pred",
    ] = 1



    current_sens = sensitivity(
        current_screening_df["ferrlow"], current_screening_df["currentscreening_pred"]
    )
    current_spec = specificity(
        current_screening_df["ferrlow"], current_screening_df["currentscreening_pred"]
    )
    current_prec = precision_score(
        current_screening_df["ferrlow"], current_screening_df["currentscreening_pred"]
    )
    current_recall = recall_score(
        current_screening_df["ferrlow"], current_screening_df["currentscreening_pred"]
    )
    current_f1 = f1_score(
        current_screening_df["ferrlow"], current_screening_df["currentscreening_pred"]
    )
    current_balanced_acc = balanced_accuracy_score(
        current_screening_df["ferrlow"], current_screening_df["currentscreening_pred"]
    )

    nhsbt_sens = sensitivity(
        current_screening_df["ferrlow"], current_screening_df["nhsbt_pred"]
    )
    nhsbt_spec = specificity(
        current_screening_df["ferrlow"], current_screening_df["nhsbt_pred"]
    )
    nhsbt_prec = precision_score(
        current_screening_df["ferrlow"], current_screening_df["nhsbt_pred"]
    )
    nhsbt_recall = recall_score(
        current_screening_df["ferrlow"], current_screening_df["nhsbt_pred"]
    )

    print("NAID only: ", NAID)
    print(f"\nCurrent screening sensitivity: {current_sens:.3f}")
    print(f"Current screening specificity: {current_spec:.3f}")
    print(f"Current screening precision: {current_prec:.3f}")
    print(f"Current screening recall: {current_recall:.3f}")
    print(f"Current screening F1: {current_f1:.3f}")
    print(f"Current screening balanced accuracy: {current_balanced_acc:.3f}")

    print(f"\nNHSBT screening sensitivity: {nhsbt_sens:.3f}")
    print(f"NHSBT screening specificity: {nhsbt_spec:.3f}")
    print(f"NHSBT screening precision: {nhsbt_prec:.3f}")
    print(f"NHSBT screening recall: {nhsbt_recall:.3f}")


    # open shap explanations with pickle

    with open(
        "/path/to/repo/outs/explanations/ferrlessthan15_alltimepoints_explanation_xgboost_standard_FBC_alltimepoints.pkl",
        "rb",
    ) as f:
        explanation_standard = pickle.load(f)

    with open(
        "/path/to/repo/outs/explanations/ferrlessthan15_alltimepoints_explanation_xgboost_HD_FBC_uncorr_alltimepoints.pkl",
        "rb",
    ) as f:
        explanation_hd = pickle.load(f)


    # ### Curves


    plt.close("all")


    hd_df["y_pred_proba"]


    # Plot the ROC curves without the legend
    fig_roc, ax_roc = plt.subplots(figsize=(2.2, 2.2))

    for model_name, df in [
        (name, frame) for name, frame in zip(model_names, df_list) if name == "R-CBC\n(DeepCBC)"
    ]:
        y_true = df["y_true"].values
        y_pred_proba = df["y_pred_proba"].values
        RocCurveDisplay.from_predictions(
            y_true,
            y_pred_proba,
            ax=ax_roc,
            name=model_name,
            curve_kwargs={"color": MODEL_COLORS[model_name]},
        )

    ax_roc.set_xlabel("1 - Specificity")  # , fontsize=PLOT_LABEL_FONTSIZE)
    ax_roc.set_ylabel("Sensitivity")  # , fontsize=PLOT_LABEL_FONTSIZE)
    # ax_pr.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
    # ax_pr.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)

    ax_roc.scatter(
        1 - current_spec,
        current_sens,
        # nhsbt_spec,
        # nhsbt_sens,
        marker="*",
        color="black",
        s=100,
        zorder=100,
        # label="conventional screening",
    )


    ax_roc.annotate(
        "Conventional\nscreening",
        xy=(1 - current_spec + 0.05, current_sens - 0.05),
        # xycoords="axes fraction",
        # fontsize=10,
        color="black",
    )

    ax_roc.legend().remove()

    # Save the main plot without the legend
    fig_roc.tight_layout()
    fig_roc.savefig(fig_path + "test_roc_rCBConly.svg")


    # Plot the ROC curves without the legend
    fig_roc, ax_roc = plt.subplots(figsize=(2.2, 2.2))
    aucs = []


    for i, (model_name, df) in enumerate(zip(model_names, df_list)):
        y_true = df["y_true"].values
        y_pred_proba = df["y_pred_proba"].values
        aucs.append(roc_auc_score(y_true, y_pred_proba))
        # annotate plot with AUC in bottom right with current colour
        # ax_roc.annotate(
        #     f"{auc:.2f}",
        #     xy=(0.7, 0.28 - i * 0.12),
        #     xycoords="axes fraction",
        #     # fontsize=10,
        #     color=seaborn_colors[i],
        # )
        RocCurveDisplay.from_predictions(
            y_true,
            y_pred_proba,
            ax=ax_roc,
            name=model_name,
            curve_kwargs={"color": seaborn_colors[i]},
        )

    ax_roc.scatter(
        1 - current_spec,
        current_sens,
        # nhsbt_spec,
        # nhsbt_sens,
        marker="*",
        color="black",
        s=100,
        zorder=100,
        # label="conventional screening",
    )

    if not NAID:
        ax_roc.annotate(
            "Conventional\nscreening",
            xy=(1 - current_spec + 0.05, current_sens - 0.05),
            # xycoords="axes fraction",
            # fontsize=10,
            color="black",
        )

    # these are matplotlib.patch.Patch properties
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)

    # place a text box in upper left in axes coords
    # ax_roc.text(
    #     0.43,
    #     0.85,
    #     "Non-anaemic\nonly",
    #     transform=ax_roc.transAxes,
    #      fontsize=14,
    #     verticalalignment="top",
    #     bbox=props,
    # )

    ax_roc.set_xlabel("1 - Specificity")  # , fontsize=PLOT_LABEL_FONTSIZE)
    ax_roc.set_ylabel("Sensitivity")  # , fontsize=PLOT_LABEL_FONTSIZE)
    # ax_pr.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
    # ax_pr.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)

    ax_roc.legend(title="AUC", labels=[f"{auc:.2f}" for auc in aucs])  # , fontsize=13)

    # Save the main plot without the legend
    fig_roc.tight_layout()
    fig_roc.savefig(fig_path + "test_roc.pdf")
    fig_roc.savefig(fig_path + "test_roc.svg")


    # Create a 2x3 subplot array
    plot_curves_by_trial_arm(
        model_names,
        df_list,
        seaborn_colors,
        markers,
        curve_type="roc",
        xlabel="1 - Specificity",
        ylabel="Sensitivity",
        savename="test_roc_by_trial_arm.svg",
        fig_path=fig_path,
    )


    # Plot the PR curves without the legend
    fig_pr, ax_pr = plt.subplots(figsize=(2.2, 2.2))
    prs = []

    for i, (model_name, df) in enumerate(zip(model_names, df_list)):
        y_true = df["y_true"].values
        y_pred_proba = df["y_pred_proba"].values
        prs.append(average_precision_score(y_true, y_pred_proba))
        PrecisionRecallDisplay.from_predictions(
            y_true, y_pred_proba, ax=ax_pr, name=model_name, color=seaborn_colors[i]
        )

    ax_pr.scatter(
        current_recall,
        current_prec,
        # nhsbt_recall,
        # nhsbt_prec,
        marker="*",
        color="black",
        s=100,
        zorder=100,
        # label="conventional screening",
    )

    # these are matplotlib.patch.Patch properties
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)

    # place a text box in upper left in axes coords
    # ax_pr.text(
    #     0.43,
    #     0.85,
    #     "Non-anaemic\nonly",
    #     transform=ax_pr.transAxes,
    #      fontsize=14,
    #     verticalalignment="top",
    #     bbox=props,
    # )

    ax_pr.set_xlabel("Sensitivity")  # , fontsize=PLOT_LABEL_FONTSIZE)
    ax_pr.set_ylabel("PPV")  # , fontsize=PLOT_LABEL_FONTSIZE)
    # ax_pr.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
    # ax_pr.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)

    ax_pr.legend(title="AP", labels=[f"{ap:.2f}" for ap in prs])  # , fontsize=13)

    # Save the main plot without the legend
    fig_pr.tight_layout()
    fig_pr.savefig(fig_path + "test_pr.pdf")
    fig_pr.savefig(fig_path + "test_pr.svg")


    # Create a 2x3 subplot array
    plot_curves_by_trial_arm(
        model_names,
        df_list,
        seaborn_colors,
        markers,
        curve_type="pr",
        xlabel="Sensitivity",
        ylabel="PPV",
        savename="test_pr_by_trial_arm.svg",
        fig_path=fig_path,
    )


    # Plot the calibration curves without the legend
    fig_cal, ax_cal = plt.subplots(figsize=(2.2, 2.2))


    for i, (model_name, df) in enumerate(zip(model_names, df_list)):
        y_true = df["y_true"].values
        y_pred_proba = df["y_pred_proba"].values
        CalibrationDisplay.from_predictions(
            y_true,
            y_pred_proba,
            name=model_name,
            ax=ax_cal,
            color=seaborn_colors[i],
            # marker=markers[i], # nowhere else uses separate markers, so not using here
            strategy="uniform",
            n_bins=10,
        )

    ax_cal.set_xlabel("Predicted probability")  # , fontsize=PLOT_LABEL_FONTSIZE)
    ax_cal.set_ylabel("Observed frequency")  # , fontsize=PLOT_LABEL_FONTSIZE)
    # ax_cal.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
    # ax_cal.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)

    ax_cal.legend().remove()

    # Save the main plot without the legend
    fig_cal.tight_layout()
    fig_cal.savefig(fig_path + "test_cal.pdf")
    fig_cal.savefig(fig_path + "test_cal.svg")


    # Create a 2x3 subplot array
    plot_curves_by_trial_arm(
        model_names,
        df_list,
        seaborn_colors,
        markers,
        curve_type="calibration",
        xlabel="Predicted probability",
        ylabel="Observed frequency",
        savename="test_cal_by_trial_arm.svg",
        fig_path=fig_path,
    )


    fig_sens, ax_sens = plt.subplots(figsize=(2.2, 2.2))

    # Haemoglobin bin labels reused for the line ordering below.
    hb_labels = HB_LABELS

    # Per-model, per-haemoglobin-bin discrimination metrics.
    results_df = compute_sens_by_hb(model_names, df_list, SEX, seaborn_colors)

    print("Haemoglobin sensitivity results:")
    print(results_df[["haemoglobin Group", "Model", "Sensitivity", "Sample Size"]])

    # For each model, plot a connected line
    for model_name, color in zip(model_names, seaborn_colors):
        model_data = results_df[results_df["Model"] == model_name]

        if not model_data.empty:
            # Sort by haemoglobin group to ensure correct line connections
            hb_order = {hb: i for i, hb in enumerate(hb_labels)}
            model_data = model_data.sort_values(
                by="haemoglobin Group", key=lambda x: x.map(hb_order)
            )

            ax_sens.plot(
                model_data["haemoglobin Group"],
                model_data["Sensitivity"],
                "o-",
                color=color,
                label=model_name,
                linewidth=2,
            )

    # Add sample size annotations (once per haemoglobin group)
    # Add sample size annotations (once per haemoglobin group)
    annotated_groups = set()
    for hb_group in results_df["haemoglobin Group"].unique():
        if hb_group not in annotated_groups:
            group_data = results_df[results_df["haemoglobin Group"] == hb_group]
            if not group_data.empty:
                sample_size = group_data["Sample Size"].iloc[0]
                iron_deficient_count = group_data["Iron Deficient Count"].iloc[0]

                # Position annotation above or below based on highest sensitivity point for this group
                max_sensitivity = group_data["Sensitivity"].max()

                # If max sensitivity is above 0.9, position annotation below; otherwise above
                if max_sensitivity > 0.9:
                    y_offset = -0.05
                    va = "top"
                else:
                    y_offset = 0.05
                    va = "bottom"

                # ax_sens.annotate(
                #     f"{iron_deficient_count}/{sample_size}",
                #     xy=(hb_group, max_sensitivity + y_offset),
                #     ha="center",
                #     va=va,
                #     fontsize=6,
                #     color="black",
                # )

                annotated_groups.add(hb_group)

    ax_sens.set_xlabel("Haemoglobin (g/L)")

    ax_sens.set_ylabel("Sensitivity")

    plt.setp(ax_sens.get_xticklabels(), rotation=45)

    ax_sens.legend().remove()

    ax_sens.annotate(
        "Males" if SEX == "M" else "Females",
        xy=(0.05, 0.2),
        xycoords="axes fraction",
        # fontsize=14,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
    )

    ax_sens.set_ylim(-0.1, 1.1)

    # Save the main plot without the legend
    fig_sens.tight_layout()
    fig_sens.savefig(fig_path + f"test_sens_by_hb_{SEX}.pdf")
    fig_sens.savefig(fig_path + f"test_sens_by_hb_{SEX}.svg")

    # Create a new figure for the custom legend
    fig_legend, ax_legend = plt.subplots(figsize=(2.2, 2.2))  # Adjust figsize as needed

    # Create custom legend entries
    legend_elements = []
    for i, model_name in enumerate(model_names):
        color = seaborn_colors[i]
        legend_elements.append(
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                label=model_name,
                markerfacecolor=color,
                markersize=15,
            )
        )

    # Add the legend to the figure
    legend = ax_legend.legend(
        handles=legend_elements,
        loc="center",
        frameon=True,
        framealpha=1,
        facecolor="white",
        # fontsize=LEGEND_FONTSIZE,
    )

    # Remove axes and ticks
    ax_legend.axis("off")

    # Save the legend as an SVG file
    fig_legend.savefig(fig_path + "legend.pdf", bbox_inches="tight")
    fig_legend.savefig(fig_path + "legend.svg", bbox_inches="tight")

    # Create a new figure for the custom legend for the triple model plots and the Hb vs Ferr scatter later
    fig_legend, ax_legend = plt.subplots(figsize=(2.2, 2.2))  # Adjust figsize as needed

    # Create custom legend entries
    legend_elements = []
    names = model_names + ["Predicted not-ID\n(DeepCBC)", "Predicted ID\n(DeepCBC)"]
    colors = seaborn_colors[: len(model_names)] + ["grey", "darkred"]
    for i, model_name in enumerate(names):
        color = colors[i]
        legend_elements.append(
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                label=model_name,
                markerfacecolor=color,
                markersize=15,
            )
        )

    # Add the legend to the figure
    legend = ax_legend.legend(
        handles=legend_elements,
        loc="center",
        frameon=True,
        framealpha=1,
        facecolor="white",
        # fontsize=LEGEND_FONTSIZE,
    )

    # Remove axes and ticks
    ax_legend.axis("off")

    # Save the legend as an SVG file
    fig_legend.savefig(fig_path + "legend_multi.pdf", bbox_inches="tight")


    # ### Boxplot


    plt.close("all")


    boxplot_df = pd.concat(
        [make_boxplot_df(df, model_name) for df, model_name in zip(df_list, model_names)]
    )


    fig_box, ax_box = plt.subplots(figsize=(2.2, 2.2))

    sns.boxplot(
        x="error_type",
        y="ferritin",
        hue="model_name",
        data=boxplot_df,
        palette=seaborn_colors,
        showfliers=False,
        legend=False,
        # cut=0,
        ax=ax_box,
    )
    plt.yticks([0, 15, 30, 60, 90, 120])
    plt.axhline(15, color="black", linestyle="--")
    plt.xlabel("")  # , fontsize=PLOT_LABEL_FONTSIZE)
    plt.ylabel(format_with_unit("Ferritin", "ug/L"))  # , fontsize=PLOT_LABEL_FONTSIZE)

    # add background colours for the ferritin areas
    background_alpha = 0.4
    ax_box.add_patch(Rectangle((-0.5, 0), 3, 15, color="salmon", alpha=background_alpha))
    ax_box.add_patch(Rectangle((-0.5, 15), 3, 15, color="bisque", alpha=background_alpha))
    ax_box.add_patch(
        Rectangle((-0.5, 30), 3, 120, color="lightblue", alpha=background_alpha)
    )

    # ax_box.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
    # ax_box.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)

    ax_box.set_xticks(
        ticks=[0, 1, 2], labels=["Correct\nnot-ID", "Incorrect", "Correct\nID"], rotation=45
    )

    # Remove all tick marks (major and minor)
    ax_box.tick_params(
        left=True,
        bottom=False,
        top=False,
        right=True,
        #    labelleft=False, labelbottom=False, labeltop=False, labelright=False,
        which="both",
    )

    # plt.ylim(0, 100)

    # Save the main plot without the legend
    fig_box.tight_layout()
    fig_box.savefig(fig_path + "boxplot.pdf")
    fig_box.savefig(fig_path + "boxplot.svg")

    # plt.ylim(0, 100)


    misclass = boxplot_df[boxplot_df["error_type"] == "Incorrect"]
    # group by model_name and show number of entries with ferritin in 15-30 range
    misclass_15_30 = misclass[(misclass["ferritin"] >= 15) & (misclass["ferritin"] < 30)]
    misclass_15_30_counts = (
        misclass_15_30.groupby("model_name").size().reset_index(name="count")
    )
    misclass_15_30_counts["percentage"] = (
        misclass_15_30_counts["count"]
        / misclass.groupby("model_name").size().reset_index(name="total")["total"]
    ) * 100


    misclass_15_30_counts


    misclass.groupby("model_name").size().reset_index(name="total")


    # ### Confusion Matrix


    plt.close("all")




    scale_factor = 1.0
    fig, ax = plt.subplots(
        1, len(df_list)
    )  # , figsize=(scale_factor * len(df_list), scale_factor * 2))

    for i, df in enumerate(df_list):
        plot_confusion_matrix_with_severity_single_run(
            df["y_true"],
            df["y_pred"],
            df["ferritin"],
            ax=ax[i],
            # title=model_names[i],
            title="",
        )
        # draw box around the confusion matrix
        ax[i].add_patch(
            Rectangle(
                xy=(0, 0),
                width=2,
                height=3,
                color=seaborn_colors[i],
                fill=False,
                linewidth=20,
                # linestyle="--",
                zorder=100,
            )
        )

    fig.text(
        0.5, 0.0, format_with_unit("Predicted ferritin", "ug/L"), ha="center"
    )  # , fontsize=30)
    fig.text(
        0.04,
        0.5,
        format_with_unit("True ferritin", "ug/L"),
        va="center",
        rotation="vertical",
    )  # , fontsize=30

    ax[0].set_yticks(
        ticks=[0.5, 1.5, 2.5],
        labels=[
            "$<$ 15",
            "15-30",
            "$>$ 30",
        ],
        rotation="vertical",
        va="center",
    )
    # fig.tight_layout()
    fig.savefig(fig_path + "confusion_matrices.svg", bbox_inches="tight")


    fig_confusion, ax_confusion = plt.subplots(figsize=(2.2, 2.2))
    plot_confusion_matrix_with_severity_heatmap(
        raw_df["y_true"],
        raw_df["y_pred"],
        raw_df["ferritin"],
        ax=ax_confusion,
        # title=model_names[i],
        # title="",
    )
    fig_confusion.tight_layout()
    # fig_confusion.savefig(fig_path + "confusion_raw_heatmap.pdf")


    save_severity_confusion(raw_df, "confusion_raw_heatmap", fig_path)
    save_severity_confusion(hd_df, "confusion_hd_heatmap", fig_path)
    save_severity_confusion(standard_df, "confusion_ehr_heatmap", fig_path)


    # ### HGBvsFerr Scatter with model predictions



    svm_kernel = "linear"
    # svm_gamma = 0.01
    svm_gamma = "scale"


    # sns.set_style("white")
    # plt.style.use(["science", "nature"])
    fig_scatter, ax_scatter = plt.subplots()  # figsize=(6, 4))
    x = "ferritin"
    y = "HGB_g_L"
    df_fit = raw_df.dropna(subset=[x, y, "y_pred"])
    df_fit = df_fit[(df_fit["subject_gender"] == SEX)]
    x_dots = df_fit[[x, y]].values
    y_dots = df_fit["y_pred"].values

    # Filter data for plotting
    filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]
    filtered_df = filtered_df.dropna(subset=[x, y])

    # gam = LinearGAM(s(0, n_splines=10)).fit(filtered_df[x].values, filtered_df[y].values)
    # XX = gam.generate_X_grid(term=0, n=500)
    # ax_scatter.plot(XX, gam.predict(XX), label="Spline fit", color="grey", linestyle="--")
    # Plot the scatter plot first
    palette = {
        0: (0.5, 0.5, 0.5, 0.3),  # grey with low alpha
        #    1: (1.0, 0.0, 0.0, 1.0)}    # red with high alpha
        1: "darkred",
    }

    sns.scatterplot(
        data=filtered_df,
        x=x,
        y=y,
        hue="y_pred",
        # palette=["#000000", "#ff8c00"],
        palette=["grey", "darkred"],
        # palette=palette,
        s=2,
        alpha=0.8,
        legend=False,
        ax=ax_scatter,
        edgecolors="none",
    )

    slope, intercept, angle_lower_corner = fit_svm_line_diagnostic(
        x_dots, y_dots, svm_kernel, svm_gamma
    )

    ax_scatter.axvline(
        15,
        color="black",
        linestyle="-",
        # lw=1,
    )  # , label="Ferritin threshold")
    # ax_scatter.axvline(30, color="grey", linestyle="-", zorder=0, lw=1)
    ax_scatter.set_xlabel(format_with_unit("Ferritin", "ug/L"))
    ax_scatter.set_ylabel("Haemoglobin (g/L)")
    ax_scatter.set_xticks(ticks=np.arange(0, 120, step=15))
    ymin = 100 if SEX == "M" else 90
    ymax = 190 if SEX == "M" else 180
    xmin = 0
    xmax = 120
    background_alpha = 0.6
    # ax_scatter.fill_between(
    #     range(16), ymin, 120, alpha=background_alpha, color="salmon", zorder=0
    # )
    # ax_scatter.fill_between(
    #     range(16), 120, ymax, alpha=background_alpha, color="#FF9999", zorder=0
    # )
    # ax_scatter.fill_between(
    #     range(15, 31), ymin, ymax, alpha=background_alpha, color="bisque", zorder=0
    # )
    # ax_scatter.fill_between(
    #     range(30, 121), ymin, ymax, alpha=background_alpha, color="lightblue", zorder=0
    # )

    # ax_scatter.legend()

    # ax_scatter.annotate(
    #     "Ferritin threshold\nused for model training",
    #     xy=(16, ymin+2),
    #     # xytext=(0, 20),
    #     # arrowprops=dict(arrowstyle="->", color="black"),
    #     fontsize=13,
    #     ha="left",
    # )
    # ax_scatter.annotate(
    #     "Learned model decision boundary",
    #     xy=(46, 121),
    #     # xytext=(0, 20),
    #     # arrowprops=dict(arrowstyle="->", color="black"),
    #     fontsize=13,
    #     ha="left",
    #     # color="gray"
    # )

    ax_scatter.annotate(
        "DeepCBC",
        xy=(0.95, 0.95),
        xycoords="axes fraction",
        # fontsize=14,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
    )
    ax_scatter.text(
        2,
        184 if SEX == "M" else 174,
        "NAID",
        # fontsize=13,
        color="black",
    )
    ax_scatter.text(
        2,
        102 if SEX == "M" else 92,
        "IDA",
        # fontsize=13,
        color="black",
    )
    plt.hlines(
        y=130 if SEX == "M" else 120,
        xmin=xmin,
        xmax=xmax,
        linestyle="-",
        color="black",
        # lw=1
        # label="Anaemia threshold",
    )

    # draw a box around the NAID area
    ax_scatter.add_patch(
        Rectangle(
            xy=(0.2, 130 if SEX == "M" else 120),
            width=15,
            height=ymax - 130.5 if SEX == "M" else ymax - 120.5,
            color="black",
            fill=False,
            # alpha=background_alpha,
            zorder=100,
            linewidth=2,
        )
    )

    ax_scatter.set_ylim(ymin, ymax)
    ax_scatter.set_xlim(xmin, xmax)

    fig_scatter.savefig(fig_path + f"scatter_ferritin_hb_{SEX}.pdf", bbox_inches="tight")
    fig_scatter.savefig(fig_path + f"scatter_ferritin_hb_{SEX}.svg", bbox_inches="tight")


    fig_scatter, ax_scatter = plt.subplots()  # figsize=(6, 4))
    x = "ferritin"
    y = "HGB_g_L"
    df_fit = raw_df.dropna(subset=[x, y, "y_pred"])
    df_fit = df_fit[(df_fit["subject_gender"] == SEX)]
    x_dots = df_fit[[x, y]].values
    y_dots = df_fit["y_pred"].values

    # Filter data for plotting
    filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]
    filtered_df = filtered_df.dropna(subset=[x, y])

    # gam = LinearGAM(s(0, n_splines=10)).fit(filtered_df[x].values, filtered_df[y].values)
    # XX = gam.generate_X_grid(term=0, n=500)
    # ax_scatter.plot(XX, gam.predict(XX), label="Spline fit", color="grey", linestyle="--")
    # Plot the scatter plot first
    palette = {
        0: (0.5, 0.5, 0.5, 0.3),  # grey with low alpha
        #    1: (1.0, 0.0, 0.0, 1.0)}    # red with high alpha
        1: "darkred",
    }

    sns.scatterplot(
        data=filtered_df,
        x=x,
        y=y,
        hue="currentscreening_pred",
        # palette=["#000000", "#ff8c00"],
        palette=["grey", "darkred"],
        # palette=palette,
        s=2,
        alpha=0.8,
        legend=False,
        ax=ax_scatter,
        edgecolors="none",
    )

    slope, intercept, angle_lower_corner = fit_svm_line_diagnostic(
        x_dots, y_dots, svm_kernel, svm_gamma
    )

    ax_scatter.axvline(
        15,
        color="black",
        linestyle="-",
        # lw=1,
    )  # , label="Ferritin threshold")
    # ax_scatter.axvline(30, color="grey", linestyle="-", zorder=0, lw=1)
    ax_scatter.set_xlabel(format_with_unit("Ferritin", "ug/L"))
    ax_scatter.set_ylabel("Haemoglobin (g/L)")
    ax_scatter.set_xticks(ticks=np.arange(0, 120, step=15))
    ymin = 100 if SEX == "M" else 90
    ymax = 190 if SEX == "M" else 180
    xmin = 0
    xmax = 120
    background_alpha = 0.6
    # ax_scatter.fill_between(
    #     range(16), ymin, 120, alpha=background_alpha, color="salmon", zorder=0
    # )
    # ax_scatter.fill_between(
    #     range(16), 120, ymax, alpha=background_alpha, color="#FF9999", zorder=0
    # )
    # ax_scatter.fill_between(
    #     range(15, 31), ymin, ymax, alpha=background_alpha, color="bisque", zorder=0
    # )
    # ax_scatter.fill_between(
    #     range(30, 121), ymin, ymax, alpha=background_alpha, color="lightblue", zorder=0
    # )

    # ax_scatter.legend()

    # ax_scatter.annotate(
    #     "Ferritin threshold\nused for model training",
    #     xy=(16, ymin+2),
    #     # xytext=(0, 20),
    #     # arrowprops=dict(arrowstyle="->", color="black"),
    #     fontsize=13,
    #     ha="left",
    # )
    # ax_scatter.annotate(
    #     "Learned model decision boundary",
    #     xy=(46, 121),
    #     # xytext=(0, 20),
    #     # arrowprops=dict(arrowstyle="->", color="black"),
    #     fontsize=13,
    #     ha="left",
    #     # color="gray"
    # )

    ax_scatter.annotate(
        "Conventional\nscreening",
        xy=(0.95, 0.95),
        xycoords="axes fraction",
        # fontsize=14,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
    )
    ax_scatter.text(
        2,
        184 if SEX == "M" else 174,
        "NAID",
        # fontsize=13,
        color="black",
    )
    ax_scatter.text(
        2,
        102 if SEX == "M" else 92,
        "IDA",
        # fontsize=13,
        color="black",
    )
    plt.hlines(
        y=130 if SEX == "M" else 120,
        xmin=xmin,
        xmax=xmax,
        linestyle="-",
        color="black",
        # lw=1
        # label="Anaemia threshold",
    )

    # draw a box around the NAID area
    ax_scatter.add_patch(
        Rectangle(
            xy=(0.2, 130 if SEX == "M" else 120),
            width=15,
            height=ymax - 130.5 if SEX == "M" else ymax - 120.5,
            color="black",
            fill=False,
            # alpha=background_alpha,
            zorder=100,
            linewidth=2,
        )
    )

    ax_scatter.set_ylim(ymin, ymax)
    ax_scatter.set_xlim(xmin, xmax)

    fig_scatter.savefig(
        fig_path + f"scatter_ferritin_hb_{SEX}_currentscreening.pdf",
        bbox_inches="tight",
    )
    fig_scatter.savefig(
        fig_path + f"scatter_ferritin_hb_{SEX}_currentscreening.svg",
        bbox_inches="tight",
    )

    if not NAID:
        # save text file with sensitivities and specificities of the model and current screening in NAID and IDA
        sex_df = raw_df[raw_df["subject_gender"] == SEX]
        non_anaemic_mask = sex_df["HGB_g_L"] >= (130 if SEX == "M" else 120)
        model_sens_naid = sensitivity(
            sex_df[non_anaemic_mask]["y_true"], sex_df[non_anaemic_mask]["y_pred"]
        )
        model_spec_naid = specificity(
            sex_df[non_anaemic_mask]["y_true"], sex_df[non_anaemic_mask]["y_pred"]
        )
        currentscreening_sens_naid = sensitivity(
            sex_df[non_anaemic_mask]["y_true"],
            sex_df[non_anaemic_mask]["currentscreening_pred"],
        )
        currentscreening_spec_naid = specificity(
            sex_df[non_anaemic_mask]["y_true"],
            sex_df[non_anaemic_mask]["currentscreening_pred"],
        )

        model_sens_ida = sensitivity(
            sex_df[~non_anaemic_mask]["y_true"], sex_df[~non_anaemic_mask]["y_pred"]
        )
        model_spec_ida = specificity(
            sex_df[~non_anaemic_mask]["y_true"], sex_df[~non_anaemic_mask]["y_pred"]
        )
        currentscreening_sens_ida = sensitivity(
            sex_df[~non_anaemic_mask]["y_true"],
            np.array(
                [1] * sum(~non_anaemic_mask)
            ),  # assuming currentscreening_pred is 1 for IDA since all anaemic triggers
        )
        currentscreening_spec_ida = specificity(
            sex_df[~non_anaemic_mask]["y_true"],
            np.array([1] * sum(~non_anaemic_mask)),
        )

        with open(fig_path + f"sens_spec_{SEX}.txt", "w") as f:
            f.write(f"Model Sensitivity NAID: {model_sens_naid:.2f}\n")
            f.write(f"Model Specificity NAID: {model_spec_naid:.2f}\n")
            f.write(
                f"Current Screening Sensitivity NAID: {currentscreening_sens_naid:.2f}\n"
            )
            f.write(
                f"Current Screening Specificity NAID: {currentscreening_spec_naid:.2f}\n"
            )
            f.write("\n")
            f.write(f"Model Sensitivity IDA: {model_sens_ida:.2f}\n")
            f.write(f"Model Specificity IDA: {model_spec_ida:.2f}\n")
            f.write(f"Current Screening Sensitivity IDA: {currentscreening_sens_ida:.2f}\n")
            f.write(f"Current Screening Specificity IDA: {currentscreening_spec_ida:.2f}\n")


    fig_scatter, ax_scatter = plt.subplots(figsize=(2.2, 2.2))
    x = "TSAT"
    y = "HGB_g_L"
    df_fit = raw_df.dropna(subset=[x, y, "y_pred"])
    x_dots = df_fit[[x, y]].values
    y_dots = df_fit["y_pred"].values

    # Filter data for plotting
    filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

    # Plot the scatter plot first
    sns.scatterplot(
        data=filtered_df,
        x=x,
        y=y,
        hue="y_pred",
        s=6,
        alpha=0.8,
        legend=False,
        ax=ax_scatter,
        edgecolor="none",
    )

    # Fit the SVM decision boundary and draw its level-0 contour.
    x_mesh, y_mesh, Z = fit_svm_decision_grid(
        x_dots,
        y_dots,
        svm_kernel=svm_kernel,
        svm_gamma=svm_gamma,
        x_limits=(10, 60),
        y_limits=(120, 160),
    )
    draw_svm_contour(ax_scatter, x_mesh, y_mesh, Z)

    # ax_scatter.axvline(15, color="black", linestyle="--")
    ax_scatter.set_xlabel("Transferrin saturation (%)")
    ax_scatter.set_ylabel("Haemoglobin (g/L)")
    # ax_scatter.set_xticks(ticks=np.arange(0, 120, step=15))
    ymin = 100
    ymax = 190
    xmin = 0
    xmax = 120
    ax_scatter.set_ylim(ymin, ymax)
    # ax_scatter.set_xlim(xmin, xmax)

    fig_scatter.savefig(fig_path + f"scatter_tsat_hb_{SEX}.pdf", bbox_inches="tight")


    fig_scatter, ax_scatter = plt.subplots(figsize=(2.2, 2.2))
    x = "HEP"
    y = "HGB_g_L"
    df_fit = raw_df.dropna(subset=[x, y, "y_pred"])
    x_dots = df_fit[[x, y]].values
    y_dots = df_fit["y_pred"].values

    # Filter data for plotting
    filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

    # Plot the scatter plot first
    sns.scatterplot(
        data=filtered_df,
        x=x,
        y=y,
        hue="y_pred",
        s=6,
        alpha=0.8,
        legend=False,
        ax=ax_scatter,
        edgecolor="none",
    )

    # Fit the SVM decision boundary and draw its level-0 contour.
    x_mesh, y_mesh, Z = fit_svm_decision_grid(
        x_dots,
        y_dots,
        svm_kernel=svm_kernel,
        svm_gamma=svm_gamma,
        x_limits=(0, 15),
        y_limits=(120, 155),
    )
    draw_svm_contour(ax_scatter, x_mesh, y_mesh, Z)

    # ax_scatter.axvline(15, color="black", linestyle="--")
    ax_scatter.set_xlabel("Hepcidin (ng/mL)")
    ax_scatter.set_ylabel("Haemoglobin (g/L)")
    # ax_scatter.set_xticks(ticks=np.arange(0, 120, step=15))
    ymin = 100
    ymax = 190
    xmin = 0.1
    xmax = 50
    ax_scatter.set_xscale("log")
    ax_scatter.set_ylim(ymin, ymax)
    ax_scatter.set_xlim(xmin, xmax)

    fig_scatter.savefig(fig_path + f"scatter_hep_hb_{SEX}.pdf", bbox_inches="tight")


    fig_scatter, ax_scatter = plt.subplots(figsize=(2.2, 2.2))
    x = "TRANSFS"
    y = "HGB_g_L"
    df_fit = raw_df.dropna(subset=[x, y, "y_pred"])
    x_dots = df_fit[[x, y]].values
    y_dots = df_fit["y_pred"].values

    # Filter data for plotting
    filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

    # Plot the scatter plot first
    sns.scatterplot(
        data=filtered_df,
        x=x,
        y=y,
        hue="y_pred",
        s=6,
        alpha=0.8,
        legend=False,
        ax=ax_scatter,
        edgecolor="none",
    )

    # Fit the SVM decision boundary and draw its level-0 contour.
    x_mesh, y_mesh, Z = fit_svm_decision_grid(
        x_dots,
        y_dots,
        svm_kernel=svm_kernel,
        svm_gamma=svm_gamma,
        x_limits=(1, 7),
        y_limits=(120, 160),
    )
    draw_svm_contour(ax_scatter, x_mesh, y_mesh, Z)

    # ax_scatter.axvline(15, color="black", linestyle="--")
    ax_scatter.set_xlabel("sTFR (mg/L)")
    ax_scatter.set_ylabel("Haemoglobin (g/L)")
    # ax_scatter.set_xticks(ticks=np.arange(0, 120, step=15))
    ymin = 100
    ymax = 190
    xmin = 0
    xmax = 120
    ax_scatter.set_ylim(ymin, ymax)
    # ax_scatter.set_xlim(xmin, xmax)

    fig_scatter.savefig(fig_path + f"scatter_stfr_hb_{SEX}.pdf", bbox_inches="tight")


    raw_df["iron_ratio"] = raw_df["TRANSFS"] / np.log10(raw_df["ferritin"])

    fig_scatter, ax_scatter = plt.subplots(figsize=(2.2, 2.2))
    x = "iron_ratio"
    y = "HGB_g_L"

    raw_df["iron_ratio"] = raw_df["iron_ratio"].replace([np.inf, -np.inf], np.nan)
    df_fit = raw_df.dropna(subset=[x, y, "y_pred"])
    x_dots = df_fit[[x, y]].values
    y_dots = df_fit["y_pred"].values

    # Filter data for plotting
    filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

    # Plot the scatter plot first
    sns.scatterplot(
        data=filtered_df,
        x=x,
        y=y,
        hue="y_pred",
        s=6,
        alpha=0.8,
        legend=False,
        ax=ax_scatter,
        edgecolor="none",
    )

    # Fit the SVM decision boundary and draw its level-0 contour.
    x_mesh, y_mesh, Z = fit_svm_decision_grid(
        x_dots,
        y_dots,
        svm_kernel=svm_kernel,
        svm_gamma=svm_gamma,
        x_limits=(0, 10),
        y_limits=(120, 155),
    )
    draw_svm_contour(ax_scatter, x_mesh, y_mesh, Z)

    # ax_scatter.axvline(15, color="black", linestyle="--")
    ax_scatter.set_xlabel("sTFR / log(ferritin) ratio")
    ax_scatter.set_ylabel("Haemoglobin (g/L)")
    # ax_scatter.set_xticks(ticks=np.arange(0, 120, step=15))
    ymin = 100
    ymax = 190
    xmin = 0
    xmax = 120
    ax_scatter.set_ylim(ymin, ymax)
    # ax_scatter.set_xlim(xmin, xmax)

    fig_scatter.savefig(fig_path + f"scatter_ratio_hb_{SEX}.pdf", bbox_inches="tight")


    # Create figure with 4 subplots in a row
    fig, axes = plt.subplots(1, 4, figsize=(8, 2))

    plot_configs = [
        {
            "x": "TSAT",
            "y": "HGB_g_L",
            "xlabel": "Transferrin saturation (%)",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 10,
            "xx_max": 60,
            "yy_min": 120,
            "yy_max": 160,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 120,
            "log_scale": False,
            "filename": "scatter_tsat_hb.pdf",
        },
        {
            "x": "HEP",
            "y": "HGB_g_L",
            "xlabel": "Hepcidin (ng/mL)",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 0,
            "xx_max": 15,
            "yy_min": 120,
            "yy_max": 155,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0.1,
            "xmax": 50,
            "log_scale": True,
            "filename": "scatter_hep_hb.pdf",
        },
        {
            "x": "TRANSFS",
            "y": "HGB_g_L",
            "xlabel": "sTfR (mg/L)",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 1,
            "xx_max": 7,
            "yy_min": 120,
            "yy_max": 160,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 120,
            "log_scale": False,
            "filename": "scatter_stfr_hb.pdf",
        },
        {
            "x": "iron_ratio",
            "y": "HGB_g_L",
            "xlabel": "sTfR / log(ferritin) ratio",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 0,
            "xx_max": 10,
            "yy_min": 120,
            "yy_max": 155,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 120,
            "log_scale": False,
            "filename": "scatter_ratio_hb.pdf",
        },
    ]

    # Calculate iron ratio for the 4th plot
    raw_df["iron_ratio"] = raw_df["TRANSFS"] / np.log10(raw_df["ferritin"])
    raw_df["iron_ratio"] = raw_df["iron_ratio"].replace([np.inf, -np.inf], np.nan)

    # Create each subplot
    for i, config in enumerate(plot_configs):
        ax_scatter = axes[i]
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]
        # filtered_df = filtered_df[filtered_df["y_pred"]!=filtered_df["y_true"]]

        # Filter data
        df_fit = filtered_df.dropna(subset=[x, y, "y_pred"])
        x_dots = df_fit[[x, y]].values
        y_dots = df_fit["y_pred"].values

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="y_pred",
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_scatter,
            edgecolor="none",
        )

        # print parameter medians per y_pred
        print("Parameter medians for parameter:", x)
        print(df_fit.groupby("y_pred")[x].median())

        # do mann-whitney U test between y_pred=0 and y_pred=1

        stat, p = mannwhitneyu(
            df_fit[df_fit["y_pred"] == 0][x], df_fit[df_fit["y_pred"] == 1][x]
        )
        print(f"Mann-Whitney U test statistic: {stat}, p-value: {p}")

        # Create SVM classifier
        clf = SVC(kernel=svm_kernel, probability=False, gamma=svm_gamma)

        # Calculate class weights for balanced sample weighting
        y_unique = np.unique(y_dots)
        class_weights = compute_class_weight(
            class_weight="balanced", classes=y_unique, y=y_dots
        )
        sample_weights = np.ones(len(y_dots))
        for idx, cls in enumerate(y_unique):
            sample_weights[y_dots == cls] = class_weights[idx]

        # Fit SVM model with balanced sample weights
        clf.fit(x_dots, y_dots, sample_weight=sample_weights)

        # Create mesh grid for contour
        xx_min, xx_max = config["xx_min"], config["xx_max"]
        yy_min, yy_max = config["yy_min"], config["yy_max"]

        x_mesh, y_mesh = np.meshgrid(
            np.linspace(xx_min, xx_max, 100), np.linspace(yy_min, yy_max, 100)
        )
        xy_mesh = np.vstack([x_mesh.ravel(), y_mesh.ravel()]).T

        # Get decision function values
        Z = clf.decision_function(xy_mesh)
        Z = Z.reshape(x_mesh.shape)

        # # Plot decision boundary
        # ax_scatter.contour(
        #     x_mesh,
        #     y_mesh,
        #     Z,
        #     levels=[0],
        #     colors=["gray"],
        #     linestyles=["--"],
        #     linewidths=2,
        # )

        # Set axis labels and limits
        ax_scatter.set_xlabel(config["xlabel"])
        if i == 0:  # Only show y-label on the first subplot
            ax_scatter.set_ylabel(config["ylabel"])
        else:
            ax_scatter.set_ylabel("")

        # Set y-limits
        ax_scatter.set_ylim(config["ymin"], config["ymax"])

        if x == "iron_ratio":
            ax_scatter.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )
            ax_scatter.set_xlim(0, 10)

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_scatter.set_xscale("log")
            ax_scatter.set_xlim(config["xmin"], config["xmax"])

    # Adjust layout
    plt.tight_layout()

    # Save the combined figure
    fig.savefig(fig_path + f"scatter_multiiron_hb_{SEX}.pdf", bbox_inches="tight")


    # Create figure with 4 subplots in a row
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    plot_configs = [
        {
            "x": "TSAT",
            "y": "HGB_g_L",
            "xlabel": "Transferrin saturation (%)",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 10,
            "xx_max": 60,
            "yy_min": 120,
            "yy_max": 160,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 100,
            "log_scale": False,
            "filename": "scatter_tsat_hb.pdf",
        },
        {
            "x": "HEP",
            "y": "HGB_g_L",
            "xlabel": "Hepcidin (ng/mL)",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 0,
            "xx_max": 15,
            "yy_min": 120,
            "yy_max": 155,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0.1,
            "xmax": 50,
            "log_scale": True,
            "filename": "scatter_hep_hb.pdf",
        },
        {
            "x": "TRANSFS",
            "y": "HGB_g_L",
            "xlabel": "sTfR (mg/L)",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 1,
            "xx_max": 7,
            "yy_min": 120,
            "yy_max": 160,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
            "filename": "scatter_stfr_hb.pdf",
        },
        {
            "x": "iron_ratio",
            "y": "HGB_g_L",
            "xlabel": "sTfR / log(ferritin) ratio",
            "ylabel": "Haemoglobin (g/L)",
            "xx_min": 0,
            "xx_max": 10,
            "yy_min": 120,
            "yy_max": 155,
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
            "filename": "scatter_ratio_hb.pdf",
        },
    ]

    # Calculate iron ratio for the 4th plot
    df_long["iron_ratio"] = df_long["TRANSFS"] / np.log10(df_long["FERR"])
    df_long["iron_ratio"] = df_long["iron_ratio"].replace([np.inf, -np.inf], np.nan)




    df_long["iron_class"] = df_long.apply(iron_class, axis=1)

    # Create each subplot
    for i, config in enumerate(plot_configs):
        ax_scatter = axes[i]
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = df_long[(df_long["FERR"] < 120) & (df_long["subject_gender"] == SEX)]
        # filtered_df = filtered_df[filtered_df["y_pred"]!=filtered_df["y_true"]]

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            # hue="FERR",
            # palette="viridis", # for when wanting to plot with continuous colour scale (Joe loves this)
            hue="iron_class",
            hue_order=[0, 1, 2],
            palette=["salmon", "bisque", "lightblue"],
            # palette=["red", "orange", "blue"],
            s=6,
            # alpha=0.8,
            legend=False,
            ax=ax_scatter,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_scatter.set_xlabel(config["xlabel"])
        if i == 0:  # Only show y-label on the first subplot
            ax_scatter.set_ylabel(config["ylabel"])
        else:
            ax_scatter.set_ylabel("")

        # Set y-limits
        ax_scatter.set_ylim(config["ymin"], config["ymax"])

        if x == "iron_ratio":
            ax_scatter.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )
        ax_scatter.set_xlim(config["xmin"], config["xmax"])

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_scatter.set_xscale("log")
            ax_scatter.set_xlim(config["xmin"], config["xmax"])

    # Adjust layout
    plt.tight_layout()

    # Save the combined figure
    fig.savefig(fig_path + f"scatter_multiiron_hb_{SEX}_ytrue.pdf", bbox_inches="tight")


    # Create figure with 2x5 grid
    fig = plt.figure(figsize=(10, 4))
    gs = gridspec.GridSpec(2, 5, width_ratios=[0.6, 1, 1, 1, 1], height_ratios=[1, 1])

    temp_long = df_long.copy()

    plot_configs = [
        {
            "x": "TSAT",
            "y": "HGB_g_L",
            "xlabel": "Transferrin saturation (%)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 100,
            "log_scale": False,
        },
        {
            "x": "TRANSFS",
            "y": "HGB_g_L",
            "xlabel": "sTfR (mg/L)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
        },
        {
            "x": "iron_ratio",
            "y": "HGB_g_L",
            "xlabel": "sTfR / log(ferritin) ratio",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
        },
        {
            "x": "HEP",
            "y": "HGB_g_L",
            "xlabel": "Hepcidin (ng/mL)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0.1,
            "xmax": 50,
            "log_scale": True,
        },
    ]

    # Calculate iron ratio for both dataframes
    raw_df["iron_ratio"] = raw_df["TRANSFS"] / np.log10(raw_df["ferritin"])
    raw_df["iron_ratio"] = raw_df["iron_ratio"].replace([np.inf, -np.inf], np.nan)

    df_long["iron_ratio"] = df_long["TRANSFS"] / np.log10(df_long["FERR"])
    df_long["iron_ratio"] = df_long["iron_ratio"].replace([np.inf, -np.inf], np.nan)

    df_long = df_long[df_long["timepoint"] == "bl"]


    # Define iron class function for df_long


    df_long["iron_class"] = df_long.apply(iron_class, axis=1)

    # Create legend for top row (legend for model predictions)
    ax_legend_top = fig.add_subplot(gs[0, 0])
    for i, (label, color) in enumerate(
        zip(
            [
                r"Predicted ferritin $<$ 15 $\mathrm{\mu}$g/L",
                r"Predicted ferritin $\geq$ 15 $\mathrm{\mu}$g/L",
            ],
            [seaborn_colors[1], seaborn_colors[0]],
        )
    ):
        ax_legend_top.plot([], [], "o", label=label, color=color, markersize=8)
    # ax_legend_top.set_title('Model Predictions', fontsize=12)
    ax_legend_top.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_top.axis("off")

    # Create legend for bottom row (legend for iron status)
    ax_legend_bottom = fig.add_subplot(gs[1, 0])
    for i, (label, color) in enumerate(
        zip(
            [
                r"Ferritin $<$ 15 $\mathrm{\mu}$g/L",
                r"Ferritin 15-30 $\mathrm{\mu}$g/L",
                r"Ferritin $>$ 30 $\mathrm{\mu}$g/L",
            ],
            ["salmon", "bisque", "lightblue"],
        )
    ):
        ax_legend_bottom.plot([], [], "o", label=label, color=color, markersize=8)
    # ax_legend_bottom.set_title('Iron Status', fontsize=12)
    ax_legend_bottom.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_bottom.axis("off")

    # Create plots for top row (test set with model predictions)
    for i, config in enumerate(plot_configs):
        ax_top = fig.add_subplot(gs[0, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="y_pred",
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_top,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_top.set_xlabel(config["xlabel"])
        if i == 0:  # Only show y-label on the first subplot
            ax_top.set_ylabel(config["ylabel"])
        else:
            ax_top.set_ylabel("")

        # Set y-limits
        ax_top.set_ylim(config["ymin"], config["ymax"])
        ax_top.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_top.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_top.set_xscale("log")

        # Add subplot title
        # if i == 0:
        # ax_top.set_title("Test Set", fontsize=12)

    # Create plots for bottom row (full sample with iron status)
    for i, config in enumerate(plot_configs):
        ax_bottom = fig.add_subplot(gs[1, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = df_long[(df_long["FERR"] < 120) & (df_long["subject_gender"] == SEX)]

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="iron_class",
            hue_order=[0, 1, 2],
            palette=["salmon", "bisque", "lightblue"],
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_bottom,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_bottom.set_xlabel(config["xlabel"])
        if i == 0:  # Only show y-label on the first subplot
            ax_bottom.set_ylabel(config["ylabel"])
        else:
            ax_bottom.set_ylabel("")

        # Set y-limits
        ax_bottom.set_ylim(config["ymin"], config["ymax"])
        ax_bottom.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_bottom.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_bottom.set_xscale("log")

        # Add subplot title
        # if i == 0:
        # ax_bottom.set_title("Full Sample", fontsize=12)

    # Adjust layout
    plt.tight_layout()

    # Save the combined figure
    fig.savefig(fig_path + f"scatter_multiiron_hb_combined_{SEX}.pdf", bbox_inches="tight")
    # plt.close(fig)


    # Create figure with 2x5 grid
    fig = plt.figure(figsize=(10, 4))
    gs = gridspec.GridSpec(2, 5, width_ratios=[0.6, 1, 1, 1, 1], height_ratios=[1, 1])

    plot_configs = [
        {
            "x": "TSAT",
            "y": "HGB_g_L",
            "xlabel": "Transferrin saturation (%)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 100,
            "log_scale": False,
        },
        {
            "x": "TRANSFS",
            "y": "HGB_g_L",
            "xlabel": "sTfR (mg/L)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
        },
        {
            "x": "iron_ratio",
            "y": "HGB_g_L",
            "xlabel": "sTfR / log(ferritin) ratio",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
        },
        {
            "x": "HEP",
            "y": "HGB_g_L",
            "xlabel": "Hepcidin (ng/mL)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0.1,
            "xmax": 50,
            "log_scale": True,
        },
    ]

    # Calculate iron ratio for both dataframes
    raw_df["iron_ratio"] = raw_df["TRANSFS"] / np.log10(raw_df["ferritin"])
    raw_df["iron_ratio"] = raw_df["iron_ratio"].replace([np.inf, -np.inf], np.nan)

    df_long["iron_ratio"] = df_long["TRANSFS"] / np.log10(df_long["FERR"])
    df_long["iron_ratio"] = df_long["iron_ratio"].replace([np.inf, -np.inf], np.nan)


    # Define iron class function for df_long


    df_long["iron_class"] = df_long.apply(iron_class, axis=1)

    # Create legend for top row (legend for model predictions)
    ax_legend_top = fig.add_subplot(gs[0, 0])
    for i, label in enumerate([0, 1]):
        ax_legend_top.plot(
            [], [], "o", label=f"Predicted ID: {label}", color="C" + str(i), markersize=8
        )
    # ax_legend_top.set_title('Model Predictions', fontsize=12)
    ax_legend_top.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_top.axis("off")

    # Create legend for bottom row (legend for iron status)
    ax_legend_bottom = fig.add_subplot(gs[1, 0])
    for i, (label, color) in enumerate(
        zip(
            [
                r"Ferritin $\geq$ 15 $\mathrm{\mu}$g/L",
                r"Ferritin $<$ 15 $\mathrm{\mu}$g/L",
            ],
            [seaborn_colors[0], seaborn_colors[1]],
        )
    ):
        ax_legend_bottom.plot([], [], "o", label=label, color=color, markersize=8)
    # ax_legend_bottom.set_title('Iron Status', fontsize=12)
    ax_legend_bottom.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_bottom.axis("off")

    # Create plots for top row (test set with model predictions)
    for i, config in enumerate(plot_configs):
        ax_top = fig.add_subplot(gs[0, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="y_pred",
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_top,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_top.set_xlabel(config["xlabel"])
        if i == 0:  # Only show y-label on the first subplot
            ax_top.set_ylabel(config["ylabel"])
        else:
            ax_top.set_ylabel("")

        # Set y-limits
        ax_top.set_ylim(config["ymin"], config["ymax"])
        ax_top.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_top.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_top.set_xscale("log")

        # Add subplot title
        # if i == 0:
        # ax_top.set_title("Test Set", fontsize=12)

    # Create plots for bottom row (full sample with iron status)
    for i, config in enumerate(plot_configs):
        ax_bottom = fig.add_subplot(gs[1, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(df_long["FERR"] < 120) & (raw_df["subject_gender"] == SEX)]

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="y_true",
            hue_order=[0, 1],
            # palette=["salmon", "bisque", "lightblue"],
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_bottom,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_bottom.set_xlabel(config["xlabel"])
        if i == 0:  # Only show y-label on the first subplot
            ax_bottom.set_ylabel(config["ylabel"])
        else:
            ax_bottom.set_ylabel("")

        # Set y-limits
        ax_bottom.set_ylim(config["ymin"], config["ymax"])
        ax_bottom.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_bottom.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_bottom.set_xscale("log")

        # Add subplot title
        # if i == 0:
        # ax_bottom.set_title("Full Sample", fontsize=12)

    # Adjust layout
    plt.tight_layout()

    # Save the combined figure
    fig.savefig(fig_path + f"scatter_multiiron_hb_combined_{SEX}.pdf", bbox_inches="tight")
    # plt.close(fig)


    raw_df["classification"] = "TP"
    raw_df.loc[(raw_df["y_true"] == 1) & (raw_df["y_pred"] == 0), "classification"] = "FN"
    raw_df.loc[(raw_df["y_true"] == 0) & (raw_df["y_pred"] == 1), "classification"] = "FP"
    raw_df.loc[(raw_df["y_true"] == 0) & (raw_df["y_pred"] == 0), "classification"] = "TN"


    # Create figure with 4x5 grid
    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(4, 5, width_ratios=[0.6, 1, 1, 1, 1], height_ratios=[1, 1, 1, 1])

    plot_configs = [
        # {
        #     "x": "ferritin",
        #     "y": "HGB_g_L",
        #     "xlabel": "Ferritin",
        #     "ylabel": "Haemoglobin (g/L)",
        #     "ymin": 100,
        #     "ymax": 190,
        #     "xmin": 0,
        #     "xmax": 100,
        #     "log_scale": False,
        # },
        {
            "x": "TSAT",
            "y": "HGB_g_L",
            "xlabel": "Transferrin saturation (%)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 100,
            "log_scale": False,
        },
        {
            "x": "TRANSFS",
            "y": "HGB_g_L",
            "xlabel": "sTfR (mg/L)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
        },
        {
            "x": "iron_ratio",
            "y": "HGB_g_L",
            "xlabel": "sTfR / log(ferritin) ratio",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0,
            "xmax": 10,
            "log_scale": False,
        },
        {
            "x": "HEP",
            "y": "HGB_g_L",
            "xlabel": "Hepcidin (ng/mL)",
            "ylabel": "Haemoglobin (g/L)",
            "ymin": 100,
            "ymax": 190,
            "xmin": 0.1,
            "xmax": 50,
            "log_scale": True,
        },
    ]

    # Calculate iron ratio for both dataframes
    raw_df["iron_ratio"] = raw_df["TRANSFS"] / np.log10(raw_df["ferritin"])
    raw_df["iron_ratio"] = raw_df["iron_ratio"].replace([np.inf, -np.inf], np.nan)

    df_long["iron_ratio"] = df_long["TRANSFS"] / np.log10(df_long["FERR"])
    df_long["iron_ratio"] = df_long["iron_ratio"].replace([np.inf, -np.inf], np.nan)


    # Define iron class function for df_long


    df_long["iron_class"] = df_long.apply(iron_class, axis=1)

    # Add classification column
    raw_df["classification"] = "TP"
    raw_df.loc[(raw_df["y_true"] == 1) & (raw_df["y_pred"] == 0), "classification"] = "FN"
    raw_df.loc[(raw_df["y_true"] == 0) & (raw_df["y_pred"] == 1), "classification"] = "FP"
    raw_df.loc[(raw_df["y_true"] == 0) & (raw_df["y_pred"] == 0), "classification"] = "TN"

    # Create legend for top row (legend for model predictions)
    ax_legend_row1 = fig.add_subplot(gs[0, 0])
    for i, (label, color) in enumerate(
        zip(
            [
                r"Predicted ferritin $\geq$ 15 $\mathrm{\mu}$g/L",
                r"Predicted ferritin $<$ 15 $\mathrm{\mu}$g/L",
            ],
            [seaborn_colors[0], seaborn_colors[1]],
        )
    ):
        ax_legend_row1.plot([], [], "o", label=label, color=color, markersize=8)
    # ax_legend_top.set_title('Model Predictions', fontsize=12)
    ax_legend_row1.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_row1.axis("off")

    # Create legend for row 2 (false positives)
    ax_legend_row2 = fig.add_subplot(gs[1, 0])
    ax_legend_row2.plot([], [], "o", label="False Positive", color="red", markersize=8)
    ax_legend_row2.plot(
        [], [], "o", label="Not False Positive", color="lightgray", markersize=8
    )
    ax_legend_row2.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_row2.axis("off")

    # Create legend for row 3 (false negatives)
    ax_legend_row3 = fig.add_subplot(gs[2, 0])
    ax_legend_row3.plot([], [], "o", label="False Negative", color="blue", markersize=8)
    ax_legend_row3.plot(
        [], [], "o", label="Not False Negative", color="lightgray", markersize=8
    )
    ax_legend_row3.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_row3.axis("off")

    # Create legend for row 4 (ferritin threshold)
    ax_legend_row4 = fig.add_subplot(gs[3, 0])
    for i, (label, color) in enumerate(
        zip(
            [
                r"Ferritin $\geq$ 15 $\mathrm{\mu}$g/L",
                r"Ferritin $<$ 15 $\mathrm{\mu}$g/L",
            ],
            [seaborn_colors[0], seaborn_colors[1]],
        )
    ):
        ax_legend_row4.plot([], [], "o", label=label, color=color, markersize=8)
    ax_legend_row4.legend(loc="center", frameon=True)  # , fontsize=12)
    ax_legend_row4.axis("off")

    # Create plots for row 1 (model predictions)
    for i, config in enumerate(plot_configs):
        ax_row1 = fig.add_subplot(gs[0, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="y_pred",
            palette="colorblind",
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_row1,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_row1.set_xlabel("")  # Only show xlabel on bottom row
        if i == 0:  # Only show y-label on the first subplot
            ax_row1.set_ylabel(config["ylabel"])
        else:
            ax_row1.set_ylabel("")

        # Set y-limits
        ax_row1.set_ylim(config["ymin"], config["ymax"])
        ax_row1.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_row1.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_row1.set_xscale("log")

    # Create plots for row 2 (false positives)
    for i, config in enumerate(plot_configs):
        ax_row2 = fig.add_subplot(gs[1, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

        # Create a color column for false positives
        filtered_df["fp_color"] = "lightgray"
        filtered_df.loc[filtered_df["classification"] == "FP", "fp_color"] = "red"

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="fp_color",
            hue_order=["red", "lightgray"],
            palette=["red", "lightgray"],
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_row2,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_row2.set_xlabel("")  # Only show xlabel on bottom row
        if i == 0:  # Only show y-label on the first subplot
            ax_row2.set_ylabel(config["ylabel"])
        else:
            ax_row2.set_ylabel("")

        # Set y-limits
        ax_row2.set_ylim(config["ymin"], config["ymax"])
        ax_row2.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_row2.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_row2.set_xscale("log")

    # Create plots for row 3 (false negatives)
    for i, config in enumerate(plot_configs):
        ax_row3 = fig.add_subplot(gs[2, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

        # Create a color column for false negatives
        filtered_df["fn_color"] = "lightgray"
        filtered_df.loc[filtered_df["classification"] == "FN", "fn_color"] = "blue"

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="fn_color",
            hue_order=["blue", "lightgray"],
            palette=["blue", "lightgray"],
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_row3,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_row3.set_xlabel("")  # Only show xlabel on bottom row
        if i == 0:  # Only show y-label on the first subplot
            ax_row3.set_ylabel(config["ylabel"])
        else:
            ax_row3.set_ylabel("")

        # Set y-limits
        ax_row3.set_ylim(config["ymin"], config["ymax"])
        ax_row3.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_row3.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_row3.set_xscale("log")

    # Create plots for row 4 (ferritin threshold)
    for i, config in enumerate(plot_configs):
        ax_row4 = fig.add_subplot(gs[3, i + 1])
        x = config["x"]
        y = config["y"]

        # Filter data for plotting
        filtered_df = raw_df[(raw_df["ferritin"] < 120) & (raw_df["subject_gender"] == SEX)]

        # Plot scatter
        sns.scatterplot(
            data=filtered_df,
            x=x,
            y=y,
            hue="y_true",
            hue_order=[0, 1],
            palette="colorblind",
            s=6,
            alpha=0.8,
            legend=False,
            ax=ax_row4,
            edgecolor="none",
        )

        # Set axis labels and limits
        ax_row4.set_xlabel(config["xlabel"])  # Show xlabel on bottom row
        if i == 0:  # Only show y-label on the first subplot
            ax_row4.set_ylabel(config["ylabel"])
        else:
            ax_row4.set_ylabel("")

        # Set y-limits
        ax_row4.set_ylim(config["ymin"], config["ymax"])
        ax_row4.set_xlim(config["xmin"], config["xmax"])

        # Special handling for iron_ratio
        if x == "iron_ratio":
            ax_row4.set_xticks(
                ticks=[0, 2.5, 5, 7.5, 10],
                labels=[0, 2.5, 5, 7.5, 10],
                rotation=0,
            )

        # Set x-scale if logarithmic
        if config["log_scale"]:
            ax_row4.set_xscale("log")

    # Adjust layout
    plt.tight_layout()

    # Save the combined figure
    fig.savefig(
        fig_path + f"scatter_multiiron_hb_combined_4x4_{SEX}.pdf", bbox_inches="tight"
    )
    fig.savefig(
        fig_path + f"scatter_multiiron_hb_combined_4x4_{SEX}.svg", bbox_inches="tight"
    )


    fig_s, ax_s = plt.subplots(figsize=(6.6, 5))
    # add some jitter to the ferritin values for better visibility
    raw_df["ferritin_jittered"] = raw_df["ferritin"] + np.random.uniform(
        low=-0.5, high=0.5, size=len(raw_df)
    )
    sns.scatterplot(
        data=raw_df[raw_df["ferritin"] < 100],
        x="ferritin_jittered",
        y="y_pred_proba",
        s=3,
        alpha=1,
        color="black",
        ax=ax_s,
        edgecolor="none",
    )
    background_alpha = 0.6
    ax_s.fill_between(range(16), 0, 1, alpha=background_alpha, color="salmon", zorder=0)
    ax_s.fill_between(range(15, 31), 0, 1, alpha=background_alpha, color="bisque", zorder=0)
    ax_s.fill_between(
        range(30, 121), 0, 1, alpha=background_alpha, color="lightblue", zorder=0
    )
    ax_s.set_xticks(ticks=np.arange(0, 120, step=15))
    ax_s.axhline(
        y=sensspec_threshold,
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="green",
        # label="Anaemia threshold",
    )
    xmin = 0
    xmax = 100
    ax_s.set_ylim(0, 1)
    ax_s.set_xlim(xmin, xmax)
    ax_s.set_xlabel(format_with_unit("Ferritin", "ug/L"))
    ax_s.set_ylabel("Model output probability of ID")
    ax_s.text(99, 0.15, "Decision\nthreshold", color="green", ha="right")
    # ax_s.set_xscale("log")
    # plt.tight_layout()
    fig_s.savefig(fig_path + f"scatter_ferritin_s_rcbc.pdf", bbox_inches="tight")
    fig_s.savefig(fig_path + f"scatter_ferritin_s_rcbc.svg", bbox_inches="tight")


    sns.scatterplot(
        data=hd_df[hd_df["ferritin"] < 100],
        x="ferritin",
        y="y_pred_proba",
        s=5,
        alpha=1,
        color="black",
        edgecolor="none",
    )
    background_alpha = 0.6
    plt.fill_between(range(16), 0, 1, alpha=background_alpha, color="salmon", zorder=0)
    plt.fill_between(range(15, 31), 0, 1, alpha=background_alpha, color="bisque", zorder=0)
    plt.fill_between(
        range(30, 121), 0, 1, alpha=background_alpha, color="lightblue", zorder=0
    )
    plt.xticks(ticks=np.arange(0, 120, step=15))
    plt.axhline(
        y=hd_df["used_threshold"].values[0],
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="red",
        # label="Anaemia threshold",
    )
    xmin = 0
    xmax = 120
    plt.ylim(0, 1)
    plt.xlim(xmin, xmax)
    plt.tight_layout()


    # ### Table


    plt.close("all")


    table_df = pd.DataFrame()

    for i, (model_name, df) in enumerate(zip(model_names, df_list)):
        y_true = df["y_true"].values
        y_pred_proba = df["y_pred_proba"].values
        y_pred = df["y_pred"].values
        ferritins = df["ferritin"].values

        f1 = f1_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        pr_auc = average_precision_score(y_true, y_pred_proba)

        temp_df = pd.DataFrame(
            {
                "Model": [model_name],
                "F1": [f1],
                "Bal. accuracy": [bal_acc],
                "ROC AUC": [roc_auc],
                "PR AUC": [pr_auc],
            }
        )
        table_df = pd.concat([table_df, temp_df])


    table_df


    table_df.style.format(precision=3)


    model_names



    trial_arms = ["M08", "M10", "M12", "F12", "F14", "F16"]
    metrics = {
        "F1": f1_score,
        "Balanced Accuracy": balanced_accuracy_score,
        "ROC AUC": roc_auc_score,
        "AP": average_precision_score,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "PPV": precision_score,
    }

    # Create a dictionary to store DataFrames for each metric
    metric_tables = {}

    # Prepare current screening data for inclusion in results table only
    # Get the same test data that was used for current_screening_df
    current_screening_results_df = df_test[
        ["currentscreening_pred", "ferrlow", "subject_trial_arm"]
    ].dropna(subset=["currentscreening_pred", "ferrlow"])

    # Rename columns to match the expected format for the results table
    current_screening_results_df = current_screening_results_df.rename(
        columns={"ferrlow": "y_true", "currentscreening_pred": "y_pred"}
    )

    # Current screening metrics by trial arm
    current_screening_metrics = {}
    for metric_name, metric_func in metrics.items():
        if metric_name in ["ROC AUC", "AP"]:
            # Skip ROC AUC and AP for current screening (no probability scores)
            current_screening_metrics[metric_name] = {arm: np.nan for arm in trial_arms}
            current_screening_metrics[metric_name]["All"] = np.nan
        else:
            current_screening_metrics[metric_name] = {}

            # Calculate metric for all data combined
            y_true_all = current_screening_results_df["y_true"].values
            y_pred_all = current_screening_results_df["y_pred"].values
            current_screening_metrics[metric_name]["All"] = metric_func(
                y_true_all, y_pred_all
            )

            # Calculate metric for each trial arm
            for trial_arm in trial_arms:
                mask = current_screening_results_df["subject_trial_arm"] == trial_arm
                if mask.any():
                    y_true = current_screening_results_df[mask]["y_true"].values
                    y_pred = current_screening_results_df[mask]["y_pred"].values
                    current_screening_metrics[metric_name][trial_arm] = metric_func(
                        y_true, y_pred
                    )
                else:
                    current_screening_metrics[metric_name][trial_arm] = np.nan

    for metric_name, metric_func in metrics.items():
        # Initialize DataFrame for this metric (including Current Screening)
        extended_model_names = ["Conventional Screening"] + model_names
        metric_df = pd.DataFrame(index=extended_model_names, columns=trial_arms + ["All"])

        for model_name, df in zip(model_names, df_list):
            # Calculate metric for all data combined
            y_true_all = df["y_true"].values
            y_pred_all = (
                df["y_pred"].values
                if metric_name not in ["ROC AUC", "AP"]  # Updated condition
                else df["y_pred_proba"].values
            )
            metric_df.loc[model_name, "All"] = metric_func(y_true_all, y_pred_all)

            # Calculate metric for each trial arm
            for trial_arm in trial_arms:
                mask = df["subject_trial_arm"] == trial_arm
                if mask.any():
                    y_true = df[mask]["y_true"].values
                    y_pred = (
                        df[mask]["y_pred"].values
                        if metric_name not in ["ROC AUC", "AP"]  # Updated condition
                        else df[mask]["y_pred_proba"].values
                    )
                    metric_df.loc[model_name, trial_arm] = metric_func(y_true, y_pred)

        # Add current screening metrics to the table
        metric_df.loc["Conventional Screening", "All"] = current_screening_metrics[
            metric_name
        ]["All"]
        for trial_arm in trial_arms:
            metric_df.loc["Conventional Screening", trial_arm] = current_screening_metrics[
                metric_name
            ][trial_arm]

        # Round values
        metric_df = metric_df.round(3)
        metric_tables[metric_name] = metric_df

    # Save tables
    for metric_name, table in metric_tables.items():
        # Save to CSV
        table.to_csv(csv_path + f"{metric_name.lower().replace(' ', '_')}_by_trial_arm.csv")

        # Print LaTeX format
        print(f"\n{metric_name} Table:")
        print(table.to_latex())



    # Get list of all CSV files in the directory
    csv_files = glob.glob(csv_path + "*_by_trial_arm.csv")

    # Start LaTeX table string
    latex_str = """\\begin{table}[htbp]
    \\centering
    \\caption{Model performance metrics by trial arm ([Sex][Donation interval in weeks])}
    \\label{tab:ml_donor_subgroups}
    \\small
    \\begin{tabular}{l|ccccccc}
    \\toprule
    & \\multicolumn{7}{c}{Trial Arm} \\\\
    \\cmidrule{2-8}
    Model & M08 & M10 & M12 & F12 & F14 & F16 & All \\\\
    \\midrule
    """

    # Order to display metrics
    metric_order = [
        "roc_auc",
        "ap",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "ppv",
        "f1",
    ]

    # Pretty names for metrics
    metric_names = {
        "roc_auc": "ROC AUC",
        "ap": "AP",
        "balanced_accuracy": "Balanced Accuracy",
        "sensitivity": "Sensitivity",
        "specificity": "Specificity",
        "ppv": "PPV",
        "f1": "F1",
    }

    for metric_file in sorted(
        csv_files,
        key=lambda x: metric_order.index(os.path.basename(x).split("_by_trial")[0]),
    ):
        # Get metric name from filename
        metric = os.path.basename(metric_file).split("_by_trial")[0]

        # Read CSV
        df = pd.read_csv(metric_file, index_col=0)

        # Add metric section header
        latex_str += f"\\midrule\n\\multicolumn{{8}}{{l}}{{\\textbf{{{metric_names[metric]}}}}}\\\\\n\\midrule\n"

        # Add rows for this metric
        for model in df.index:
            row = [model] + [f"{x:.3f}" if not pd.isna(x) else "-" for x in df.loc[model]]
            latex_str += " & ".join(row) + " \\\\\n"

    # End LaTeX table
    latex_str += """\\bottomrule
    \\end{tabular}
    \\end{table}
    """

    # Save to file
    with open(os.path.join(csv_path, "combined_metrics_table.tex"), "w") as f:
        f.write(latex_str)

    print("LaTeX table saved to combined_metrics_table.tex")


    # ### SHAP Waterfall plots


    plt.close("all")


    standard_threshold = standard_df["used_threshold"].values[0]
    hd_threshold = hd_df["used_threshold"].values[0]


    standard_threshold



    standard_df_expl = standard_df.copy()
    hd_df_expl = hd_df.copy()

    standard_df_expl["distance_to_threshold"] = abs(
        standard_df_expl["y_pred_proba"] - standard_threshold
    )
    high_idx = standard_df_expl.sort_values("y_pred_proba", ascending=False).head(10).index
    low_idx = standard_df_expl.sort_values("y_pred_proba", ascending=True).head(10).index
    close_idx = (
        standard_df_expl.sort_values("distance_to_threshold", ascending=True).head(10).index
    )

    # find indices where standard is wrongly saying negative but HD is correctly saying positive
    standard_wrong_idx = standard_df_expl[
        (standard_df_expl["y_true"] != standard_df_expl["y_pred"])
        & (standard_df_expl["y_true"] == 1)
    ].index
    hd_correct_idx = hd_df_expl[
        (hd_df_expl["y_true"] == hd_df_expl["y_pred"]) & (hd_df_expl["y_true"] == 1)
    ].index
    standard_wrong_hd_correct_idx = standard_wrong_idx.intersection(hd_correct_idx)

    # Calculate probability difference and sort
    prob_diff = abs(
        hd_df_expl.loc[standard_wrong_hd_correct_idx, "y_pred_proba"]
        - standard_df_expl.loc[standard_wrong_hd_correct_idx, "y_pred_proba"]
    )
    sorted_indices = standard_wrong_hd_correct_idx[prob_diff.argsort()[::-1]]
    # go through sorted_indices and only keep ones where explanation_standard[index] exists (doesn't throw error)
    sorted_indices = [i for i in sorted_indices if i < explanation_standard.data.shape[0]]


    # plt.style.use(["science", "nature"])

    for i in sorted_indices[:3]:
        plt.clf()
        print("----------------------------------------")
        print("Ferritin:", standard_df_expl.loc[i, "ferritin"], " index:", i)
        print("STANDARD, y_pred_proba:", standard_df_expl.loc[i, "y_pred_proba"])
        # custom_waterfall_plot(explanation_standard[i], standard_threshold, max_display=10)
        shap.plots.force(explanation_standard[i], matplotlib=True)
        plt.show()
        plt.clf()
        print("")
        print("HD, y_pred_proba:", hd_df_expl.loc[i, "y_pred_proba"])
        # custom_waterfall_plot(explanation_hd[i], hd_threshold, max_display=10)
        shap.plots.force(explanation_hd[i], matplotlib=True)
        plt.show()
        # shap.plots.waterfall(explanation_standard[i], max_display=10)


    def plot_fbc_parameter_distributions(df, model_name, save_path=None):
        """
        Plot distributions of key FBC parameters split by classification outcome

        Parameters:
        df: DataFrame containing predictions and true labels
        model_name: str, name of the model for plot titles
        """
        # Create classification outcome column
        df["classification"] = "TP"
        df.loc[(df["y_true"] == 1) & (df["y_pred"] == 0), "classification"] = "FN"
        df.loc[(df["y_true"] == 0) & (df["y_pred"] == 1), "classification"] = "FP"
        df.loc[(df["y_true"] == 0) & (df["y_pred"] == 0), "classification"] = "TN"

        # sort dataframe by classification column
        df["sort_order"] = df["classification"].map({"TP": 0, "FN": 1, "TN": 2, "FP": 3})
        df = df.sort_values("sort_order")
        df = df.drop("sort_order", axis=1)

        # Parameters to analyze
        fbc_params = {
            "HGB_g_L": "Haemoglobin (g/L)",
            "MCV_fL": "MCV (fL)",
            "MCH_pg": "MCH (pg)",
            "RDW_SD_fL": "RDW (fL)",
            # "ferritin": format_with_unit("Ferritin", "ug/L"),
            # "HEP": "Hepcidin (ng/mL)",
            # "TSAT": "TSAT (\%)",
            # "IRON": r"Serum iron ($\mu$mol/L)",
            # "TRANSFS": "sTFR (mg/L)",
        }

        # Create subplot for each parameter plus the countplot
        fig, axes = plt.subplots(1, 5, figsize=(6.6, 1.32))
        axes = axes.ravel()

        # Create countplot in the first subplot
        sns.countplot(
            data=df,
            x="classification",
            hue="y_true",
            palette=["lightblue", "salmon"],
            ax=axes[0],
            legend=False,
        )
        axes[0].set_xlabel("")
        axes[0].set_ylabel("Count")
        # Remove all tick marks (major and minor)
        axes[0].tick_params(
            left=True,
            bottom=False,
            top=False,
            right=True,
            #    labelleft=False, labelbottom=False, labeltop=False, labelright=False,
            which="both",
        )
        # axes[0].set_title("Sample Counts by Classification")
        # axes[0].legend(["Negative", "Positive"], title="True Label")

        for idx, (param, label) in enumerate(fbc_params.items()):
            # Create boxplot in the next subplots (axes[1] through axes[4])
            sns.boxplot(
                data=df,
                x="classification",
                y=param,
                ax=axes[idx + 1],
                showfliers=False,
                hue="y_true",
                palette=["lightblue", "salmon"],
                legend=False,
            )

            # print medians per "classification"
            print(
                f"Median {label} for each classification:\n{df.groupby('classification')[param].median()}"
            )

            # Customize plot
            axes[idx + 1].set_xlabel("")
            axes[idx + 1].set_ylabel(label)
            axes[idx + 1].tick_params(axis="x")
            # Remove all tick marks (major and minor)
            axes[idx + 1].tick_params(
                left=True,
                bottom=False,
                top=False,
                right=True,
                #    labelleft=False, labelbottom=False, labeltop=False, labelright=False,
                which="both",
            )
            axes[idx + 1].axvline(1.5, color="gray", linestyle="--", linewidth=0.5)
            # axes[idx+1].set_title(f"{label} by Classification")

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path)
            plt.savefig(str(save_path).rsplit(".", 1)[0] + ".svg")
        else:
            plt.show()


    def analyze_fbc_parameter_ranges(df, model_name, save_path=None):
        """
        Analyze the ranges of FBC parameters where models perform well/poorly
        """
        params = {
            "HGB_g_L": "Haemoglobin (g/L)",
            "MCV_fL": "MCV (fL)",
            "MCH_pg": "MCH (pg)",
            "ferritin": format_with_unit("Ferritin", "ug/L"),
        }

        fig, axes = plt.subplots(2, 2, figsize=(4, 4))
        axes = axes.ravel()

        for idx, (param, label) in enumerate(params.items()):
            # Create bins for parameter
            bins = pd.qcut(df[param], q=10, duplicates="drop")

            # Calculate accuracy in each bin
            accuracy = (
                df.groupby(bins)
                .apply(lambda x: np.mean(x["y_pred"] == x["y_true"]))
                .reset_index()
            )

            # Plot accuracy
            axes[idx].plot(
                [interval.mid for interval in accuracy[param]], accuracy[0], marker="o"
            )

            # print accuracies, bins and param
            print(
                f"Accuracy for {param} bins:\n{accuracy[0].values}\n{accuracy[param].values}\n{param}"
            )

            axes[idx].set_xlabel(label)
            axes[idx].set_ylabel("Classification Accuracy")
            axes[idx].grid(True, alpha=0.3)
            axes[idx].set_ylim(0.45, 1)

            # Use log scale for ferritin
            if param == "ferritin":
                # axes[idx].set_xticks([0, 15, 30, 60, 120])
                background_alpha = 0.6
                axes[idx].fill_between(
                    range(16), 0.45, 1, alpha=background_alpha, color="salmon", zorder=0
                )
                axes[idx].fill_between(
                    range(15, 31), 0.45, 1, alpha=background_alpha, color="bisque", zorder=0
                )
                axes[idx].fill_between(
                    range(30, 1001),
                    0.45,
                    1,
                    alpha=background_alpha,
                    color="lightblue",
                    zorder=0,
                )
                axes[idx].set_xscale("log")
                axes[idx].set_xlim(3, 1000)

        # plt.suptitle(f"Classification Accuracy by CBC Parameter Ranges - {model_name}")
        # plt.suptitle(model_name)
        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path)
            plt.savefig(str(save_path).rsplit(".", 1)[0] + ".svg")
        else:
            plt.show()


    plt.close("all")
    # For each model, run the analyses
    for df, model_name in [
        # (standard_df, "Standard CBC"),
        # (hd_df, "HD-CBC"),
        (raw_df, "Raw CBC Neural Network"),
    ]:
        # Plot distributions of FBC parameters by classification outcome
        plot_fbc_parameter_distributions(
            df[df["subject_gender"] == SEX],
            model_name,
            save_path=fig_path
            + f"rawCBC_param_distributions_by_classification_outcome_{SEX}.pdf",
        )

        # Plot correlations between FBC parameters
        # plot_fbc_parameter_correlations(df, model_name)

        # Analyze misclassification rates at different thresholds
        # analyze_fbc_misclassification_thresholds(df, model_name)

        # Analyze accuracy across parameter ranges
        analyze_fbc_parameter_ranges(
            df, model_name, save_path=fig_path + "rawCBC_accuracy_by_parameter_range.pdf"
        )




    def calculate_distribution_pvalues(df):
        """
        Calculate Mann-Whitney U test p-values between TP vs FN and TN vs FP
        for key blood parameters.

        Parameters:
        df: DataFrame containing predictions, true labels and blood parameters

        Returns:
        DataFrame with p-values for each comparison and parameter
        """
        # Parameters to analyze
        blood_params = {
            "HGB_g_L": "Haemoglobin",
            "MCV_fL": "MCV",
            "MCH_pg": "MCH",
            "RDW_SD_fL": "RDW",
        }

        results = []

        for param, name in blood_params.items():
            # TP vs FN comparison
            tp_values = df[(df["y_true"] == 1) & (df["y_pred"] == 1)][param]
            fn_values = df[(df["y_true"] == 1) & (df["y_pred"] == 0)][param]
            stat_tp_fn, p_tp_fn = stats.mannwhitneyu(
                tp_values, fn_values, alternative="two-sided"
            )

            # Calculate normalized U statistic for TP vs FN
            # U ranges from 0 to n1*n2, normalize to 0-1 range
            n1, n2 = len(tp_values), len(fn_values)
            norm_u_tp_fn = stat_tp_fn / (n1 * n2)

            # TN vs FP comparison
            tn_values = df[(df["y_true"] == 0) & (df["y_pred"] == 0)][param]
            fp_values = df[(df["y_true"] == 0) & (df["y_pred"] == 1)][param]
            stat_tn_fp, p_tn_fp = stats.mannwhitneyu(
                tn_values, fp_values, alternative="two-sided"
            )

            # Calculate normalized U statistic for TN vs FP
            n3, n4 = len(tn_values), len(fp_values)
            norm_u_tn_fp = stat_tn_fp / (n3 * n4)

            # Store results
            results.append(
                {
                    "Parameter": name,
                    "TP_vs_FN_pvalue": p_tp_fn,
                    "TP_vs_FN_effect": norm_u_tp_fn,
                    "TN_vs_FP_pvalue": p_tn_fp,
                    "TN_vs_FP_effect": norm_u_tn_fp,
                    "TP_n": n1,
                    "FN_n": n2,
                    "TN_n": n3,
                    "FP_n": n4,
                }
            )

        # Create DataFrame and format p-values
        results_df = pd.DataFrame(results)
        results_df["TP_vs_FN_pvalue"] = results_df["TP_vs_FN_pvalue"].apply(
            lambda x: f"{x:.2e}"
        )
        results_df["TN_vs_FP_pvalue"] = results_df["TN_vs_FP_pvalue"].apply(
            lambda x: f"{x:.2e}"
        )

        return results_df


    # Calculate p-values
    pvalue_results = calculate_distribution_pvalues(raw_df)


if __name__ == "__main__":
    from irondeficiency.cli import add_results_panel_flags
    _parser = argparse.ArgumentParser(description="Generate iron-deficiency ML results panel figures")
    add_results_panel_flags(_parser)
    main(_parser.parse_args())

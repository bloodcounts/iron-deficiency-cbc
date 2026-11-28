import pickle
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)
from testAUC import dashboard

from irondeficiency.cli import build_type_parser, add_training_flags
from irondeficiency.config import get_params
from irondeficiency.feature_loader import (
    feature_lookup,
    pretty_feature_names,
)
from irondeficiency.figures import init_paper_figures
from irondeficiency.training.data_prep import (
    augment_feature_list,
    build_pretty_feature_list,
    load_split,
)
from irondeficiency.training.explain import compute_shap_explanations
from irondeficiency.training.model_pipeline import train_and_calibrate
from irondeficiency.training.feature_resolution import (
    TARGET_TO_FERRITIN_COL,
    resolve_targets,
)
from irondeficiency.ml_model_evaluation import (
    find_thresholds,
    get_metrics,
)
from irondeficiency.ml_utils import get_algorithm_class, ml_clean

# Pure constants — no side effects at import time
SEABORN_PALETTE = "colorblind"
PLOT_LABEL_FONTSIZE = 14
PLOT_TICKS_FONTSIZE = 14
LEGEND_FONTSIZE = 14
RANDOM_SEED = 7


def main(args):
    # Initialise paper style and random seeds inside main() to avoid
    # side effects when this module is imported (e.g. by tests).
    init_paper_figures(use_tight_layout=True)
    seaborn_colors = sns.color_palette(SEABORN_PALETTE)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    assert args.type in ["decrypted", "export"], f"Invalid type argument {args.type}"

    print("Environment:")
    print("\tPython: {}".format(sys.version.split(" ")[0]))
    print("\tNumPy: {}".format(np.__version__))

    print("Args:")
    for k, v in sorted(vars(args).items()):
        print("\t{}: {}".format(k, v))

    output_dir = args.output_dir

    # get dictionary of actually used features for this experiment
    features = {}
    for feature in args.features:
        if feature not in feature_lookup:
            raise NotImplementedError(f"Feature {feature} not found in feature_lookup")
        features[feature] = feature_lookup[feature]

    # get target variable (one target column per feature set, in iteration order)
    targets = resolve_targets(args.target, list(features.keys()))

    target_to_ferritin_col = TARGET_TO_FERRITIN_COL

    # initialise results dictionary
    results = {}
    for feature_name in features:
        results[feature_name] = {}
        for model_name in args.models:
            results[feature_name][model_name] = {}

    text_path = output_dir + "/text_outs/"
    fig_path = output_dir + "/figures/"
    csv_path = output_dir + "/csv_outs/"
    model_path = output_dir + "/models/"
    preds_path = output_dir + "/model_predictions/"
    explanation_path = output_dir + "/explanations/"

    for model_name in args.models:
        print(f"Model: {model_name}")
        text_file_path = (
            text_path
            + f"{args.experiment_name}_classification_evaluation_{model_name}.txt"
        )
        fig_roc, ax_roc = plt.subplots()
        fig_pr, ax_pr = plt.subplots()
        fig_cal, ax_cal = plt.subplots()
        distances_plot_df = pd.DataFrame()
        # create text file (overwrite if it already exists)
        with open(text_file_path, "w") as f:
            f.write(f"Evaluation of {model_name}\n")
        for i, (feature_name, feature_list) in enumerate(features.items()):
            label_type = "hard"  # hard or soft
            pretty_feature_name = pretty_feature_names[feature_name]
            pretty_feature_list = build_pretty_feature_list(
                feature_name, feature_list, args
            )

            target = targets[i]
            target_probas = []
            print("")
            print(f"Feature list: {pretty_feature_name}")
            print(f"Target is {target}")

            # load data
            df_train = load_split(
                args.train_path, out_dir, args.type, "train",
                feature_name, args.target, args.use_pgs,
            )
            feature_list = augment_feature_list(
                feature_list, feature_name, args, df_train.columns
            )

            # # add timepoint as feature for multi-timepoint features
            # if "alltimepoints" in feature_name:
            #     feature_list = feature_list + ["timepoint"]

            # drop target from feature_list if it is there
            if target in feature_list:
                feature_list.remove(target)

            df_train, binary_columns, non_binary_columns = ml_clean(
                df_train,
                feature_list,
                dropna=True if model_name != "xgboost" else False,
            )

            # Get the indices of non_binary_columns in feature_list
            non_binary_indices = [
                feature_list.index(column) for column in non_binary_columns
            ]

            # for ferritin classification we want the ferritin column name for later plots
            # if the target is something else like "subject_gender" we don't need to worry about this
            try:
                ferritin_col_name = target_to_ferritin_col[target]
            except KeyError:
                ferritin_col_name = "subject_ID"

            df_train = df_train.dropna(subset=[target, ferritin_col_name])

            if model_name != "xgboost":
                df_train = df_train.dropna(subset=feature_list)

            if ferritin_col_name in feature_list:
                df_train = df_train[df_train[ferritin_col_name] < 150]

            if model_name == "mlp" and target == "ferrlow":
                target_probas = ["ferrlow_probneg", "ferrlow_probpos"]
                df_train["ferrlow_probpos"] = df_train["ferrlow_probpos"].astype(float)
                df_train["ferrlow_probneg"] = df_train["ferrlow_probneg"].astype(float)
                label_type = "soft"

            # remove infitinite values in feature_list columns
            df_train[feature_list] = df_train[feature_list].astype("float32")
            for col in feature_list:
                if np.isinf(df_train[col]).any():
                    print(f"Removing infinite values in {col}")
                    df_train = df_train[~np.isinf(df_train[col])]

            X_train = df_train[feature_list].astype("float32")
            y_train = df_train[[target, ferritin_col_name] + target_probas]
            train_subject_IDs = df_train["subject_ID"]

            input_shape = X_train.shape[1]
            if label_type == "hard":
                n_classes = len(np.unique(y_train[target]))
            else:
                n_classes = len(target_probas)

            model = get_algorithm_class(
                model_name, input_shape, n_classes, random_state=RANDOM_SEED
            )

            # TRAINING — keep as DataFrame so sklearn stores feature_names_in_
            x_train = X_train
            y_train_ferritins = y_train[ferritin_col_name].astype(float).values
            if label_type == "hard":
                y_train = y_train[target].astype(int).values
            else:
                y_train = y_train[target_probas].astype(float).values

            # # split data into training and testing sets keeping subject_IDs together
            # gss = GroupShuffleSplit(
            #     n_splits=1, train_size=7 / 8, random_state=RANDOM_SEED
            # )
            # train_indices, val_indices = next(
            #     gss.split(x_train, groups=train_subject_IDs)
            # )
            # x_train, x_val = x_train[train_indices], x_train[val_indices]
            # y_train, y_val = y_train[train_indices], y_train[val_indices]

            df_val = load_split(
                args.val_path, out_dir, args.type, "val",
                feature_name, args.target, args.use_pgs,
            )

            df_val = df_val.dropna(subset=[target, ferritin_col_name])

            if model_name != "xgboost":
                df_val = df_val.dropna(subset=feature_list)

            x_val = df_val[feature_list].astype(float)
            y_val = df_val[[target, ferritin_col_name] + target_probas]
            if label_type == "hard":
                y_val = y_val[target].astype(int).values
            else:
                y_val = y_val[target_probas].astype(float).values

            print("X_train shape:", x_train.shape)
            print("y_train shape:", y_train.shape)
            print("X_val shape:", x_val.shape)
            print("y_val shape:", y_val.shape)

            #! since we are only using RandomForestClassifier, we don't need to scale the data
            # train_scaler = preprocessing.StandardScaler().fit(
            #     x_train[:, non_binary_indices]
            # )
            # x_train[:, non_binary_indices] = train_scaler.transform(
            #     x_train[:, non_binary_indices]
            # )
            # x_val[:, non_binary_indices] = train_scaler.transform(
            #     x_val[:, non_binary_indices]
            # )

            (
                model,
                model_uncal,
                sensspec_threshold,
                y_pred_proba_val,
                x_train,
                y_train,
            ) = train_and_calibrate(
                model,
                model_name,
                x_train,
                y_train,
                x_val,
                y_val,
                balance_data=args.balance_data,
                label_type=label_type,
                random_seed=RANDOM_SEED,
            )

            # EVALUATION ON TEST SET
            df_test = load_split(
                args.test_path, out_dir, args.type, "test",
                feature_name, args.target, args.use_pgs,
            )

            df_test = df_test.dropna(subset=[target, ferritin_col_name])

            if model_name != "xgboost":
                df_test = df_test.dropna(subset=feature_list)

            X_test = df_test[feature_list].astype(float)
            y_test = df_test[[target, ferritin_col_name] + target_probas]
            y_ferritin = y_test[ferritin_col_name].astype(float).values
            y_test = y_test[target].astype(int).values

            x_test = X_test
            # x_test[:, non_binary_indices] = train_scaler.transform(
            #     x_test[:, non_binary_indices]
            # )

            # # save test set
            # np.save(f"{model_name}_{feature_name}_x_test.npy", x_test)
            # np.save(f"{model_name}_{feature_name}_y_test.npy", y_test)

            y_pred_proba = model.predict_proba(x_test)
            if y_pred_proba.shape[1] > 1:
                y_pred_proba = y_pred_proba[:, 1]

            y_pred = y_pred_proba > sensspec_threshold

            if args.use_model_predictions_directly:
                y_pred = model.predict(x_test)

            test_results_df = pd.DataFrame(
                columns=["y_true", "y_pred", "y_pred_proba", "ferritin"],
                data=np.column_stack([y_test, y_pred, y_pred_proba, y_ferritin]),
            )
            test_results_df = pd.concat(
                [df_test.reset_index(drop=True), test_results_df], axis=1
            )
            test_results_df["used_threshold"] = sensspec_threshold
            test_results_df.to_csv(
                preds_path
                + f"{args.experiment_name}_predictions_{model_name}_{feature_name}.csv"
            )

            if target == "ferrlow":
                #! DEBUG: save predictions where model predicts ferr>15 but ferr<15
                severe_wrong_mask = (y_test == 1) & (y_pred == 0)
                moderate_wrong_mask = (y_ferritin > 30) & (y_pred == 1)
                df_test["severe_wrong"] = severe_wrong_mask
                df_test["moderate_wrong"] = moderate_wrong_mask
                df_test["used_threshold"] = sensspec_threshold
                # wrong_df = df_test[severe_wrong_mask | moderate_wrong_mask]
                df_test.to_csv(
                    csv_path
                    + f"{args.experiment_name}_wrong_predictions_{model_name}_{feature_name}.csv"
                )

            if args.shap_explanations:
                explanation_uncal = compute_shap_explanations(
                    model,
                    model_uncal,
                    model_name,
                    x_train,
                    X_train,
                    y_train,
                    y_train_ferritins,
                    x_test,
                    X_test,
                    feature_list,
                    pretty_feature_list,
                    sensspec_threshold,
                    explanation_path,
                    args.experiment_name,
                    feature_name,
                )

            # save model using pickle
            with open(
                model_path
                + f"{args.experiment_name}_{model_name}_{feature_name}_model.pkl",
                "wb",
            ) as f:
                pickle.dump(model, f)

            f1, bal_acc, auc, pr_auc, sens, spec = get_metrics(
                y_test, y_pred, y_pred_proba
            )

            # find thresholds for 0.95 correct classification rate (negative and positive class)
            thresholds_outputs = find_thresholds([y_val], [y_pred_proba_val], 0.95)

            with open(text_file_path, "a") as f:
                f.write(f"Feature: {pretty_feature_name}\n")
                f.write(f"X_train shape: {x_train.shape}\n")
                f.write(f"X_val shape: {x_val.shape}\n")
                f.write(f"X_test shape: {x_test.shape}\n")
                f.write(
                    f"Number of training samples before class balancing: {X_train.shape[0]}\n"
                )
                if label_type == "hard":
                    f.write(
                        f"Number of training samples per class before class balancing: {np.bincount(df_train[target].astype(int).values)}\n"
                    )
                f.write(
                    f"Number of training samples after class balancing: {x_train.shape[0]}\n"
                )
                f.write(
                    "Found best threshold for sensitivity/specificity: {:.2f}\n".format(
                        sensspec_threshold
                    )
                )
                f.write("F1 score: {:.2f}\n".format(np.mean(f1)))
                f.write("Sensitivity: {:.2f}\n".format(np.mean(sens)))
                f.write("Specificity: {:.2f}\n".format(np.mean(spec)))
                f.write("Balanced accuracy: {:.2f}\n".format(np.mean(bal_acc)))
                f.write("ROC AUC: {:.2f}\n".format(np.mean(auc)))
                f.write(
                    "PR-curve average precision: {:.2f}\n".format(
                        np.mean(pr_auc),
                    )
                )
                f.write(
                    "For 0.95 correct classification rate negatives:\n"
                    + f"Threshold: {thresholds_outputs["neg_threshold"]}\n"
                    + f"Percentage of samples: {thresholds_outputs["percent_classified_neg"]}\n"
                )
                f.write(
                    "For 0.95 correct classification rate positives:\n"
                    + f"Threshold: {thresholds_outputs["pos_threshold"]}\n"
                    + f"Percentage of samples: {thresholds_outputs["percent_classified_pos"]}\n"
                )
                f.write(
                    "Percentages together: {:.2f}\n".format(
                        thresholds_outputs["percent_classified_neg"]
                        + thresholds_outputs["percent_classified_pos"]
                    )
                )

            # plot confusion matrix
            fig_cm, ax_cm = plt.subplots()
            ConfusionMatrixDisplay(
                confusion_matrix=confusion_matrix(y_test, y_pred),
                display_labels=[r"Ferritin $\geq$ 15µg/L", r"Ferritin $<$ 15µg/L"],
            ).plot(ax=ax_cm)
            fig_cm.tight_layout()
            fig_cm.savefig(
                fig_path
                + f"{args.experiment_name}_confusion_matrix_{model_name}_{feature_name}.pdf"
            )
            plt.close(fig_cm)
            # plot_confusion_matrix_with_severity_single_run(
            #     y_test,
            #     y_pred,
            #     y_ferritin,
            #     path=fig_path
            #     + f"{args.experiment_name}_confusion_matrix_severity_{model_name}_{feature_name}.pdf",
            # )
            # plt.close()

            # plot testAUC dashboard
            dashboard(y_val, y_pred_proba_val, y_test, y_pred_proba)
            plt.savefig(
                fig_path
                + f"{args.experiment_name}_testAUC_dashboard_{model_name}_{feature_name}.pdf"
            )
            plt.close()

            # get ROC, PR and calibration curves
            RocCurveDisplay.from_predictions(
                y_test,
                y_pred_proba,
                name=pretty_feature_name,
                ax=ax_roc,
                curve_kwargs={"color": seaborn_colors[i]},
            )
            PrecisionRecallDisplay.from_predictions(
                y_test,
                y_pred_proba,
                name=pretty_feature_name,
                ax=ax_pr,
                color=seaborn_colors[i],
            )
            markers = ["^", "v", "s", "o"]
            CalibrationDisplay.from_predictions(
                y_test,
                y_pred_proba,
                name=pretty_feature_name,
                ax=ax_cal,
                color=seaborn_colors[i],
                marker=markers[i],
                strategy="uniform",
                n_bins=10,
            )

            if args.shap_explanations:
                # plot shap summary plot for feature importance of the top ten features
                # fig_shap, ax_shap = plt.subplots() #! ax feature not yet on release branch
                plt.figure()
                shap.plots.beeswarm(
                    explanation_uncal,
                    # X_train,
                    # feature_names=pretty_feature_list,
                    show=False,
                    max_display=10,
                    group_remaining_features=False,
                    # ax=ax_shap,
                )
                plt.tight_layout()
                plt.savefig(
                    fig_path
                    + f"{args.experiment_name}_shap_beeswarm_{model_name}_{feature_name}.pdf"
                )
                plt.savefig(
                    fig_path
                    + f"{args.experiment_name}_shap_beeswarm_{model_name}_{feature_name}.svg"
                )
                plt.close()

                # high_proba_explanation = explanation[high_proba_index]
                # low_proba_explanation = explanation[low_proba_index]
                # unsure_proba_explanation = explanation[unsure_proba_index]
                # plt.figure()
                # plot_waterfall_explanation(
                #     high_proba_explanation, train_scaler, non_binary_indices
                # )
                # plt.xlabel("Estimated probability of ID", fontsize=PLOT_LABEL_FONTSIZE)
                # plt.tight_layout()
                # plt.savefig(
                #     fig_path
                #     + f"{args.experiment_name}_shap_decision_highproba_{model_name}_{feature_name}.pdf"
                # )
                # plt.close()
                # plt.figure()
                # plot_waterfall_explanation(
                #     low_proba_explanation, train_scaler, non_binary_indices
                # )
                # plt.xlabel("Estimated probability of ID", fontsize=PLOT_LABEL_FONTSIZE)
                # plt.tight_layout()
                # plt.savefig(
                #     fig_path
                #     + f"{args.experiment_name}_shap_decision_lowproba_{model_name}_{feature_name}.pdf"
                # )
                # plt.close()
                # plt.figure()
                # plot_waterfall_explanation(
                #     unsure_proba_explanation, train_scaler, non_binary_indices
                # )
                # plt.xlabel("Estimated probability of ID", fontsize=PLOT_LABEL_FONTSIZE)
                # plt.tight_layout()
                # plt.savefig(
                #     fig_path
                #     + f"{args.experiment_name}_shap_decision_unsureproba_{model_name}_{feature_name}.pdf"
                # )
                # plt.close()
            if target == "ferrlow":
                #! DEBUG: save explanations for some samples where model predicts wrong
                severe_wrong_mask = (y_test == 1) & (y_pred == 0)
                moderate_wrong_mask = (y_ferritin > 30) & (y_pred == 1)

            # prepare data for distances plot
            distances_df_feature = pd.DataFrame()
            wrong_mask = y_test != y_pred
            probas = y_pred_proba
            ferritins = y_ferritin
            distances = np.abs(ferritins - args.ferritin_threshold)
            right_wrong = np.where(wrong_mask, "Wrong", "Right")
            distances_df_feature = pd.DataFrame(
                {
                    "Feature set": pretty_feature_name,
                    "Probas": probas,
                    "Distances": distances,
                    "Ferritins": ferritins,
                    "Right/Wrong": right_wrong,
                }
            )
            distances_plot_df = pd.concat([distances_plot_df, distances_df_feature])

        # save figures
        # ax_roc.plot([0, 1], [0, 1], linestyle="--", lw=2, color="r", label="Chance")
        ax_roc.set_xlabel("1 - Specificity", fontsize=PLOT_LABEL_FONTSIZE)
        ax_roc.set_ylabel("Sensitivity", fontsize=PLOT_LABEL_FONTSIZE)
        # ax_roc.set_title("ROC Curve", fontsize=PLOT_LABEL_FONTSIZE)
        ax_roc.legend(loc="lower right", fontsize=LEGEND_FONTSIZE)
        fig_roc.tight_layout()
        # set label and tick font sizes
        ax_roc.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
        ax_roc.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)
        fig_roc.savefig(fig_path + f"{args.experiment_name}_roc_curve_{model_name}.pdf")
        plt.close(fig_roc)

        # ax_pr.set_title(f"Precision-Recall curve", fontsize=PLOT_LABEL_FONTSIZE)
        ax_pr.set_xlabel("Sensitivity", fontsize=PLOT_LABEL_FONTSIZE)
        ax_pr.set_ylabel("Positive Predictive Value", fontsize=PLOT_LABEL_FONTSIZE)
        ax_pr.legend(loc="lower left", fontsize=LEGEND_FONTSIZE)
        fig_pr.tight_layout()
        # set label and tick font sizes
        ax_pr.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
        ax_pr.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)
        fig_pr.savefig(fig_path + f"{args.experiment_name}_pr_curve_{model_name}.pdf")
        plt.close(fig_pr)

        # ax_cal.plot([0, 1], [0, 1], linestyle="--", lw=2, color="r")
        ax_cal.set_xlabel("Predicted probability", fontsize=PLOT_LABEL_FONTSIZE)
        ax_cal.set_ylabel("Observed frequency", fontsize=PLOT_LABEL_FONTSIZE)
        ax_cal.legend(loc="upper left", fontsize=LEGEND_FONTSIZE)
        fig_cal.tight_layout()
        # set label and tick font sizes
        ax_cal.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
        ax_cal.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)
        fig_cal.savefig(fig_path + f"{args.experiment_name}_cal_curve_{model_name}.pdf")
        plt.close(fig_cal)

        # evaluate model proba output
        distances_plot_df.reset_index(drop=True, inplace=True)
        proba_bins = [0.5, 0.7, 0.9, 1.0]
        proba_bin_labels = ["<70%", "70-90%", ">90%"]
        distances_plot_df["ProbaBin"] = pd.cut(
            distances_plot_df["Probas"], proba_bins, labels=proba_bin_labels
        )
        distances_plot_df.groupby(
            ["Feature set", "ProbaBin", "Right/Wrong"], observed=False
        ).size().to_csv(
            csv_path
            + f"{args.experiment_name}_proba_bins_{model_name}_{targets[0]}.csv"
        )
        # # plot boxplot
        # plt.clf()
        # g = boxplot_with_counts(
        #     data_display=distances_plot_df[distances_plot_df["Right/Wrong"] == "Wrong"],
        #     data_overall=distances_plot_df,
        #     x_continuous="Distances",
        #     y_categorical="ProbaBin",
        #     hue_categorical="Feature set",
        # )
        # plt.xlabel("Distance to threshold", fontsize=PLOT_LABEL_FONTSIZE)
        # plt.ylabel("Model output for ID", fontsize=PLOT_LABEL_FONTSIZE)
        # plt.title(
        #     "Distance from Ferritin Threshold for Wrong Predictions",
        #     fontsize=PLOT_LABEL_FONTSIZE,
        # )
        # # set legend and tick font sizes
        # plt.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
        # plt.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)
        # g.legend(loc="lower right", fontsize=LEGEND_FONTSIZE)
        # plt.savefig(
        #     fig_path + f"{args.experiment_name}_distances_boxplot_{model_name}.pdf"
        # )

        # # same plot but with ferritin values
        # plt.clf()
        # g = boxplot_with_counts(
        #     data_display=distances_plot_df[distances_plot_df["Right/Wrong"] == "Wrong"],
        #     data_overall=distances_plot_df,
        #     x_continuous="Ferritins",
        #     y_categorical="ProbaBin",
        #     hue_categorical="Feature set",
        # )
        # plt.xlabel("Ferritin concentration (µg/L)", fontsize=PLOT_LABEL_FONTSIZE)
        # plt.ylabel("Model output for [<15 µg/L] class", fontsize=PLOT_LABEL_FONTSIZE)
        # # plt.title(
        # #     "True ferritin in cases incorrectly classified as ID",
        # #     fontsize=PLOT_LABEL_FONTSIZE,
        # # )
        # # set legend and tick font sizes
        # plt.tick_params(axis="both", which="major", labelsize=PLOT_TICKS_FONTSIZE)
        # plt.tick_params(axis="both", which="minor", labelsize=PLOT_TICKS_FONTSIZE)
        # g.legend(loc="lower right", fontsize=LEGEND_FONTSIZE)
        # plt.savefig(
        #     fig_path + f"{args.experiment_name}_ferritins_boxplot_{model_name}.pdf",
        #     bbox_inches="tight",
        # )


if __name__ == "__main__":
    params = get_params()
    out_dir = params.out_dir  # used in the fallback else-branches inside main()

    parser = build_type_parser("Train and evaluate iron-deficiency classifiers")
    add_training_flags(parser)
    args = parser.parse_args()

    main(args)

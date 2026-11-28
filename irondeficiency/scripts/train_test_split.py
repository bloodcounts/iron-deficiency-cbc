import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from irondeficiency._feature_lists_decrypted import (
    pretty_name_translation_dict,
    pretty_name_translation_dict_timepoints,
)
from irondeficiency.config import get_params
from irondeficiency.io import read_crypt, write_crypt
from irondeficiency.feature_loader import (
    feature_lookup,
    multi_timepoint_featuresets,
    pgs_features,
    pretty_feature_names,
    pretty_pgs_features,
)
from irondeficiency.ml_utils import ml_clean

sns.set_theme()
sns.set(rc={"figure.dpi": 150})
sns.set_style("whitegrid", {"legend.frameon": True, "grid.linestyle": "--"})
SEABORN_PALETTE = "colorblind"
seaborn_colors = sns.color_palette(SEABORN_PALETTE)

PLOT_LABEL_FONTSIZE = 14
PLOT_TICKS_FONTSIZE = 14
LEGEND_FONTSIZE = 14
RANDOM_SEED = 7


def _base_feature_name_for_pretty_lookup(feature: str) -> str:
    """Strip only known timepoint suffixes before pretty-name lookup."""
    for suffix in ("_bl", "_24m", "_48m"):
        if feature.endswith(suffix):
            return feature[: -len(suffix)]
    return feature


def _pretty_name_for_feature(feature: str) -> str:
    """Return a mapped pretty feature name or raise a clear error."""
    base_feature = _base_feature_name_for_pretty_lookup(feature)
    if base_feature not in pretty_name_translation_dict:
        raise KeyError(
            "Missing pretty-name mapping for feature "
            f"'{feature}' (base feature '{base_feature}'). "
            "Add it to pretty_name_translation_dict."
        )
    return pretty_name_translation_dict[base_feature]


def _uses_long_format_features(feature_set_name: str) -> bool:
    """Whether a feature set should be run against the long-format dataframe."""
    return (
        "alltimepoints" in feature_set_name
        or feature_set_name.startswith("HD_FBC_no")
        or feature_set_name.startswith("HD-FBC_noGaussian")
    )


def main(args):
    assert args.type in ["decrypted", "export"], "Invalid type argument"

    print("Environment:")
    print("\tPython: {}".format(sys.version.split(" ")[0]))
    print("\tNumPy: {}".format(np.__version__))

    print("Args:")
    for k, v in sorted(vars(args).items()):
        print("\t{}: {}".format(k, v))

    output_dir = args.output_dir

    # create output directories
    os.makedirs(f"{out_dir}/data/train_test_splits/", exist_ok=True)

    df = read_crypt(f"{out_dir}/data/INTERVAL_preprocessed_{args.type}.crypt")

    # get dictionary of actually used features for this experiment
    features = {}
    for feature in args.features:
        if feature not in feature_lookup:
            raise NotImplementedError(f"Feature {feature} not found in feature_lookup")
        features[feature] = feature_lookup[feature]

    # get target variable
    targets = []
    if args.target == "ferritin_15":
        for feature in features.keys():
            if _uses_long_format_features(feature):
                targets.append("ferrlow")
                continue
            if "24m" in feature:
                targets.append("ferrlow_24m")
                continue
            elif "48m" in feature:
                targets.append("ferrlow_48m")
                continue
            else:
                targets.append("ferrlow_bl")
    elif args.target == "sex":
        targets = ["subject_gender"] * len(features)
    elif args.target == "bloodtype_O":
        targets = ["subject_bloodgroup_o"] * len(features)
    elif args.target == "rhd_positive":
        targets = ["subject_bloodgroup_rhd_positive"] * len(features)
    elif args.target == "deferral_24m":
        targets = ["hgb_deferral_24m"] * len(features)
    elif args.target == 'gs_bl':
        targets = ['gs_bl'] * len(features)
    elif args.target == "gs_24m":
        targets = ["gs_24m"] * len(features)
    elif args.target == "hb_underdonorthreshold":
        for feature in features.keys():
            if "24m" in feature:
                targets.append("HGB_under_donation_threshold_48m")
                continue
            else:
                targets.append("HGB_under_donation_threshold_24m")
    else:
        raise NotImplementedError(f"Target {args.target} not found")

    target_to_ferritin_col = {
        "ferrlow_bl": "FERR_bl",
        "ferrlow_24m": "FERR_24m",
        "ferrlow_48m": "FERR_48m",
        "ferrlow": "FERR",
    }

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
        for i, (feature_name, feature_list) in enumerate(tqdm(features.items())):
            label_type = "hard"  # hard or soft
            pretty_feature_name = pretty_feature_names[feature_name]
            if feature_name in multi_timepoint_featuresets:
                pretty_feature_list = [
                    pretty_name_translation_dict_timepoints[s] for s in feature_list
                ]
            else:
                pretty_feature_list = [_pretty_name_for_feature(s) for s in feature_list]
            if args.use_agesex:
                pretty_feature_list = pretty_feature_list + [
                    "Age",
                    "Sex",
                    # "Ferritin PGS",
                    # "Weight",
                    #   "Height"
                ]
            if args.use_heightweight:
                pretty_feature_list = pretty_feature_list + [
                    # "Age",
                    # "Sex",
                    # "Ferritin PGS",
                    "Weight",
                    "Height",
                ]
            if args.use_pgs:
                pretty_feature_list = pretty_feature_list + list(
                    pretty_pgs_features.values()
                )
            if args.use_analyser_ID:
                if "alltimepoints" in feature_name:
                    pretty_feature_list = pretty_feature_list + ["Analyser ID"]
                else:
                    pretty_feature_list = pretty_feature_list + [
                        "Analyser ID BL",
                        "Analyser ID 24m",
                        "Analyser ID 48m",
                    ]
            if args.use_newdonor_status:
                pretty_feature_list = pretty_feature_list + ["New donor"]

            target = targets[i]
            target_probas = []
            print(f"Feature list: {pretty_feature_name}")
            print(f"Target is {target}")
            # initialise ML dataframe
            # if we are using all timepoints we need to load the long dataframe
            df_ml = df.copy()
            if _uses_long_format_features(feature_name):
                df_ml = read_crypt(
                    f"{out_dir}/data/INTERVAL_preprocessed_{args.type}_long.crypt"
                )
                df_ml["timepoint"] = df_ml["timepoint"].map(
                    {"bl": 0, "24m": 1, "48m": 2}
                )
                feature_list = feature_list + ["timepoint"]
            if args.use_agesex:
                feature_list = feature_list + [
                    (
                        "FBC_subject_age_bl"
                        if "FBC_subject_age_bl" in df_ml.columns
                        else "FBC_subject_age"
                    ),
                    "subject_gender",
                    # "subject_ferritin_pgs",
                    # "subject_weight_bl",
                    # "subject_height_bl",
                ]
            if args.use_heightweight:
                feature_list = feature_list + (
                    ["subject_weight_bl", "subject_height_bl"]
                    if "subject_weight_bl" in df_ml.columns
                    else ["subject_weight", "subject_height"]
                )
            if args.use_pgs:
                feature_list = feature_list + list(pretty_pgs_features.keys())

            if args.use_analyser_ID:
                if _uses_long_format_features(feature_name):
                    feature_list = feature_list + ["FBC_analyser_ID"]
                    df_ml["FBC_analyser_ID"] = df_ml["FBC_analyser_ID"].map(
                        {"XN-10^11036": 0, "XN-10^11041": 1}
                    )
                else:
                    feature_list = feature_list + [
                        "FBC_analyser_ID_bl",
                        "FBC_analyser_ID_24m",
                        "FBC_analyser_ID_48m",
                    ]
                    df_ml["FBC_analyser_ID_bl"] = df_ml["FBC_analyser_ID_bl"].map(
                        {"XN-10^11036": 1, "XN-10^11041": 2}
                    )
                    df_ml["FBC_analyser_ID_24m"] = df_ml["FBC_analyser_ID_24m"].map(
                        {"XN-10^11036": 1, "XN-10^11041": 2}
                    )
                    df_ml["FBC_analyser_ID_48m"] = df_ml["FBC_analyser_ID_48m"].map(
                        {"XN-10^11036": 1, "XN-10^11041": 2}
                    )

            if args.use_newdonor_status:
                feature_list = feature_list + ["subject_newDonor"]
                df_ml["subject_newDonor"] = df_ml["subject_newDonor"].astype(int)

            df_ml["subject_gender"] = df_ml["subject_gender"].map({"M": 0, "F": 1})

            if args.use_pgs:
                # exclude non-Europeans as PGS is less reliable
                df_ml = df_ml[df_ml["subject_genetic_ancestry"] == "EUR"]

            # drop target from feature_list if it is there
            if target in feature_list:
                feature_list.remove(target)

            df_ml, binary_columns, non_binary_columns = ml_clean(
                df_ml, feature_list, dropna=False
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
                ferritin_col_name = target

            # df_ml = df_ml.dropna(subset=feature_list + [target, ferritin_col_name])

            if ferritin_col_name in feature_list:
                df_ml = df_ml[df_ml[ferritin_col_name] < 150]

            if model_name == "mlp" and target == "ferrlow":
                target_probas = ["ferrlow_probneg", "ferrlow_probpos"]
                df_ml["ferrlow_probpos"] = df_ml["ferrlow_probpos"].astype(float)
                df_ml["ferrlow_probneg"] = df_ml["ferrlow_probneg"].astype(float)
                label_type = "soft"

            if (args.sample_nos is not None) and ("Sample No." in df_ml.columns):
                print("Using provided sample numbers for train/test split:")
                print(args.sample_nos)
                import json

                with open(args.sample_nos) as f:
                    sample_nos_dict = json.load(f)

                train_samples = sample_nos_dict["train"]
                val_samples = sample_nos_dict["val"]
                test_samples = sample_nos_dict["test"]

                df_train = df_ml[df_ml["Sample No."].isin(train_samples)]
                df_val = df_ml[df_ml["Sample No."].isin(val_samples)]
                df_test = df_ml[df_ml["Sample No."].isin(test_samples)]
            else:
                # shuffle df_ml with RANDOM_SEED
                df_ml = df_ml.sample(frac=1, random_state=RANDOM_SEED).reset_index(
                    drop=True
                )

                # split data into training and testing sets keeping subject_IDs together
                gss = GroupShuffleSplit(
                    n_splits=1, train_size=0.8, random_state=RANDOM_SEED
                )
                train_indices, test_indices = next(
                    gss.split(df_ml, groups=df_ml["subject_ID"])
                )
                df_train = df_ml.iloc[train_indices]
                df_test = df_ml.iloc[test_indices]

                # split train further into train and val (using Simon's int split)
                df_train = df_train.copy()
                df_train.loc[:, "cross_val_fold_nr"] = (
                    df_train.loc[:, "subject_ID"] % 5
                ) + 1
                FOLD_NR_FOR_VAL = 1
                df_val = df_train[df_train["cross_val_fold_nr"] == FOLD_NR_FOR_VAL]
                df_train = df_train[df_train["cross_val_fold_nr"] != FOLD_NR_FOR_VAL]

            # save the train and test sets to csv
            write_crypt(
                df_train,
                f"{out_dir}/data/train_test_splits/INTERVAL_{args.type}_train_{feature_name}_{args.target}_pgs_{str(args.use_pgs)}.crypt",
            )
            write_crypt(
                df_val,
                f"{out_dir}/data/train_test_splits/INTERVAL_{args.type}_val_{feature_name}_{args.target}_pgs_{str(args.use_pgs)}.crypt",
            )
            write_crypt(
                df_test,
                f"{out_dir}/data/train_test_splits/INTERVAL_{args.type}_test_{feature_name}_{args.target}_pgs_{str(args.use_pgs)}.crypt",
            )


if __name__ == "__main__":
    # load data
    out_dir = get_params().out_dir

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--type", help="Whether decrypted or export INTERVAL", default="decrypted"
    )
    parser.add_argument(
        "--features",
        help="List of features to include in the analysis",
        nargs="+",
        default=list(pretty_feature_names.keys()),
    )
    parser.add_argument(
        "--target",
        help="Target variable to predict",
        default="ferritin_15",
    )
    parser.add_argument(
        "--ferritin_threshold",
        help="Threshold for low ferritin (only needed when using a specific ferritin threshold as target)",
        default=15,
    )
    parser.add_argument(
        "--models",
        help="List of models to train",
        nargs="+",
        default=["mlp"],
    )
    parser.add_argument(
        "--balance_data",
        help="Whether/how to balance the data",
        default="smote",
    )
    parser.add_argument(
        "--output_dir",
        help="Output directory",
        default="outs/",
    )
    parser.add_argument(
        "--n_splits",
        help="Number of splits for cross-validation",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--experiment_name",
        help="Name of the experiment",
        default="ferr15_train_test_split",  # e.g. "ferritin_15"
    )
    parser.add_argument(
        "--use_agesex",
        help="Whether to use age and sex of the subject as features",
        action="store_true",
    )
    parser.add_argument(
        "--use_heightweight",
        help="Whether to use height and weight of the subject as features",
        action="store_true",
    )
    parser.add_argument(
        "--use_pgs",
        help="Whether to use polygenic scores of the subject as features",
        action="store_true",
    )
    parser.add_argument(
        "--use_nonlinearpgs",
        help="Whether to use learned non-linear polygenic scores of the subject as features",
        action="store_true",
    )
    parser.add_argument(
        "--use_analyser_ID",
        help="Whether to use analyser ID as a feature",
        action="store_true",
    )
    parser.add_argument(
        "--use_newdonor_status",
        help="Whether to use new donor status as a feature",
        action="store_true",
    )
    parser.add_argument(
        "--sample_nos",
        help="Provide a JSON file to indicated sample numbers to use for train, test, and val",
        default=None,
    )

    args = parser.parse_args()

    main(args)

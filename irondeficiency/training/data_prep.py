"""Data loading and feature-list augmentation for classifier training.

Extracted behaviour-preserving from the inline blocks in
``ml_train_classifier.main``. Two parallel augmentation routines existed: one
building the *pretty* (display) feature names and one building the *actual*
column names. They are kept as two functions here (they run at different points
— pretty names before the data load, actual names after, because the actual
names depend on which columns the loaded frame has) but the append rules are
now defined in one module.

Nothing here consumes randomness or mutates global state; the only side effect
is reading encrypted split files in :func:`load_split`.
"""

from __future__ import annotations

import argparse

import pandas as pd

from irondeficiency._feature_lists_decrypted import (
    pretty_name_translation_dict,
    pretty_name_translation_dict_timepoints,
)
from irondeficiency.feature_loader import (
    multi_timepoint_featuresets,
    pretty_feature_names,
    pretty_pgs_features,
)
from irondeficiency.io import read_crypt


def build_pretty_feature_list(
    feature_name: str, feature_list: list[str], args: argparse.Namespace
) -> list[str]:
    """Build the display-name list aligned with the augmented feature columns.

    Mirrors :func:`augment_feature_list` append-for-append so SHAP plots and the
    shape assertions line up. Display only — never used for model input.
    """
    if feature_name in multi_timepoint_featuresets:
        pretty_feature_list = [
            pretty_name_translation_dict_timepoints[s] for s in feature_list
        ]
    else:
        pretty_feature_list = [
            pretty_name_translation_dict[s.rsplit("_", 1)[0]] for s in feature_list
        ]
    if args.use_agesex:
        pretty_feature_list = pretty_feature_list + [
            "Age",
            "Sex",
        ]
    if args.use_heightweight:
        pretty_feature_list = pretty_feature_list + [
            "Weight",
            "Height",
        ]
    if args.use_pgs:
        pretty_feature_list = pretty_feature_list + list(pretty_pgs_features.values())

    if args.use_analyser_ID:
        if ("alltimepoints" in feature_name) or ("_no" in feature_name):
            pretty_feature_list = pretty_feature_list + ["Analyser ID"]
        else:
            pretty_feature_list = pretty_feature_list + [
                "Analyser ID BL",
                "Analyser ID 24m",
                "Analyser ID 48m",
            ]

    if args.use_newdonor_status:
        pretty_feature_list = pretty_feature_list + ["New donor"]

    return pretty_feature_list


def augment_feature_list(
    feature_list: list[str],
    feature_name: str,
    args: argparse.Namespace,
    df_columns,
) -> list[str]:
    """Append the optional covariate columns selected by ``--use_*`` flags.

    Parameters
    ----------
    feature_list:
        Base feature columns for this feature set.
    feature_name:
        Feature-set name (decides the analyser-ID column scheme).
    args:
        Parsed CLI args providing the ``use_*`` flags.
    df_columns:
        Columns of the loaded training frame; used to choose between the
        ``*_bl`` and unsuffixed age/height/weight column names.

    Returns
    -------
    list[str]
        A new list with the augmentation columns appended (input not mutated).
    """
    feature_list = feature_list + []  # copy to avoid mutating caller's list
    if args.use_agesex:
        feature_list = feature_list + [
            (
                "FBC_subject_age_bl"
                if "FBC_subject_age_bl" in df_columns
                else "FBC_subject_age"
            ),
            "subject_gender",
        ]
    if args.use_heightweight:
        feature_list = feature_list + (
            ["subject_weight_bl", "subject_height_bl"]
            if "subject_weight_bl" in df_columns
            else ["subject_weight", "subject_height"]
        )
    if args.use_pgs:
        feature_list = feature_list + list(pretty_pgs_features.keys())

    if args.use_analyser_ID:
        if ("alltimepoints" in feature_name) or ("_no" in feature_name):
            feature_list = feature_list + ["FBC_analyser_ID"]
        else:
            feature_list = feature_list + [
                "FBC_analyser_ID_bl",
                "FBC_analyser_ID_24m",
                "FBC_analyser_ID_48m",
            ]

    if args.use_newdonor_status:
        feature_list = feature_list + ["subject_newDonor"]

    return feature_list


def load_split(
    explicit_path: str | None,
    out_dir: str,
    data_type: str,
    split: str,
    feature_name: str,
    target_arg: str,
    use_pgs: bool,
) -> pd.DataFrame:
    """Read a train/val/test split, preferring an explicit path.

    Reproduces the original fallback: if *explicit_path* is given use it,
    otherwise build the conventional split path under ``out_dir``.
    """
    if explicit_path is not None:
        print(f"Using provided {split} data at", explicit_path)
        return read_crypt(explicit_path)
    path = (
        f"{out_dir}/data/train_test_splits/"
        f"INTERVAL_{data_type}_{split}_{feature_name}_{target_arg}_pgs_{str(use_pgs)}.crypt"
    )
    return read_crypt(path)

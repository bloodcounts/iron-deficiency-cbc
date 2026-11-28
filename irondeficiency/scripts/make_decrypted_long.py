import argparse
import json

import numpy as np
import pandas as pd

from irondeficiency._feature_lists_decrypted import baseline_blood_feats, hl_features
from irondeficiency.config import get_params
from irondeficiency.curated_features import CURATED_UNCORR_FEATURES
from irondeficiency.io import read_crypt, write_crypt


def main(args):
    assert args.type in ["decrypted", "export"], "Invalid type argument"

    blood_features = [x[:-3] for x in baseline_blood_feats]

    df = read_crypt(
        f"{out_dir}/data/INTERVAL_preprocessed_{args.type}.crypt"
        if not args.skip_adjustment
        else f"{out_dir}/data/INTERVAL_preprocessed_noadjust_{args.type}.crypt"
    )

    # Step 1: Get the list of columns with and without suffixes
    suffixes = ["_bl", "_24m", "_48m"]
    columns_with_suffix = [
        col for col in df.columns if any(col.endswith(suffix) for suffix in suffixes)
    ]
    columns_without_suffix = [
        col for col in df.columns if col not in columns_with_suffix
    ]

    # Step 2: Split the dataframe into suffix and non-suffix columns
    df_with_suffix = df[columns_with_suffix + ["subject_ID"]]
    df_without_suffix = df[columns_without_suffix]

    # Step 3: Create a new long dataframe by processing each suffix
    df_long = pd.DataFrame()

    for suffix in suffixes:
        # Select columns with the current suffix and ID
        temp_df = df_with_suffix[
            [col for col in df_with_suffix.columns if col.endswith(suffix)]
            + ["subject_ID"]
        ].copy()
        # Rename columns by removing the suffix
        temp_df.columns = [
            col.replace(suffix, "") if col != "subject_ID" else col
            for col in temp_df.columns
        ]
        temp_df["timepoint"] = suffix.replace("_", "")
        # Concatenate the temporary dataframe to the long dataframe
        df_long = pd.concat([df_long, temp_df], ignore_index=True)

    # Step 4: Merge the non-suffix columns with the long dataframe based on "ID"
    result_df = df_long.merge(df_without_suffix, on="subject_ID", how="left")

    print("Resulting dataframe:")
    print("Shape: {}".format(result_df.shape))
    print("Number of unique donors: {}".format(result_df["subject_ID"].nunique()))

    print("Features in blood_feats not in the dataframe columns:")
    print(set(blood_features) - set(result_df.columns))

    # Step 5: Save the long dataframe
    write_crypt(
        result_df,
        f"{out_dir}/data/INTERVAL_preprocessed_{args.type}_long.crypt"
        if not args.skip_adjustment
        else f"{out_dir}/data/INTERVAL_preprocessed_noadjust_{args.type}_long.crypt",
    )

    df = result_df
    # check correlations in the features
    # Calculate correlation matrix
    correlation_matrix = df[blood_features].corr(numeric_only=True)

    # Get columns with correlation >= 0.8 with any column in standard FBC features
    cols = []
    corr_feats = []
    corr_values = []
    for col in hl_features:
        # get correlated columns, and save them and the correlation value
        correlated = correlation_matrix[col][
            (np.abs(correlation_matrix[col]) >= 0.8)
            & (correlation_matrix[col].index != col)
        ].index.tolist()
        for c in correlated:
            cols.append(col)
            corr_feats.append(c)
            corr_values.append(correlation_matrix.loc[col, c])

    # Build the uncorr feature list. Features highly correlated with the EHR-CBC
    # panel are dropped, EXCEPT the curated Sysmex features, which are immune to
    # the filter (see irondeficiency/curated_features.py for the rationale —
    # e.g. RET-He correlates ~0.86 with MCH but carries independent clinical
    # signal). The result is deterministic and ordered: the curated features
    # first (in their specified order), then every other retained feature in its
    # natural data order. This replaces the former `list(set(...))`, whose order
    # was nondeterministic across runs.
    protected = set(hl_features) | set(CURATED_UNCORR_FEATURES)
    removed = set(corr_feats) - protected
    retained = [f for f in blood_features if f not in removed]
    retained_set = set(retained)

    curated_present = [f for f in CURATED_UNCORR_FEATURES if f in retained_set]
    curated_set = set(curated_present)
    rest = [f for f in retained if f not in curated_set]
    features = curated_present + rest

    # save to json
    with open(f"{out_dir}/data/decrypt_blood_feats_uncorr.json", "w") as f:
        json.dump(features, f)


if __name__ == "__main__":
    # load data
    out_dir = get_params().out_dir

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--type", help="Whether decrypted or export INTERVAL", default="decrypted"
    )
    parser.add_argument(
        "--skip_adjustment",
        help="Whether to run parameter adjustment to mitigate covariates",
        action="store_true",
    )

    args = parser.parse_args()

    main(args)

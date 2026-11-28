import json

import numpy as np
import pandas as pd

from irondeficiency._feature_lists_decrypted import renaming_dict
from irondeficiency.config import get_params
from irondeficiency.io import write_crypt

###########################
# COLUMNS
###########################

export_blood_feats = [
    "WBC_10_9_L",
    "RBC_10_12_L",
    "HGB_g_dL",
    "HCT_PCT",
    "MCV_fL",
    "MCH_pg",
    "MCHC_g_dL",
    "PLT_10_9_L",
    "RDW_SD_fL",
    "RDW_CV_PCT",
    "PDW_fL",
    "MPV_fL",
    "P_LCR_PCT",
    "PCT_PCT",
    "NRBC_10_9_L",
    "NRBC_PCT",
    "NEUT_10_9_L",
    "LYMPH_10_9_L",
    "MONO_10_9_L",
    "EO_10_9_L",
    "BASO_10_9_L",
    "NEUT_PCT",
    "LYMPH_PCT",
    "MONO_PCT",
    "EO_PCT",
    "BASO_PCT",
    "IG_10_9_L",
    "IG_PCT",
    "RET_PCT",
    "RET_10_6_uL",
    "IRF_PCT",
    "LFR_PCT",
    "MFR_PCT",
    "HFR_PCT",
    "RET_He_pg",
    "IPF",
    "PLT_I_10_9_L",
    "MicroR_PCT",
    "MacroR_PCT",
    "TNC_10_9_L",
    "WBC_N_10_9_L",
    "TNC_N_10_9_L",
    "BA_N_10_9_L",
    "BA_N_PCT",
    "WBC_D_10_9_L",
    "TNC_D_10_9_L",
    "NEUTx_10_9_L",
    "NEUTx_PCT",
    "LYMP_10_9_L",
    "LYMP_PCT",
    "BA_D_10_9_L",
    "BA_D_PCT",
    "NE_SSC_ch",
    "NE_SFL_ch",
    "NE_FSC_ch",
    "LY_X_ch",
    "LY_Y_ch",
    "LY_Z_ch",
    "MO_X_ch",
    "MO_Y_ch",
    "MO_Z_ch",
    "NE_WX",
    "NE_WY",
    "NE_WZ",
    "LY_WX",
    "LY_WY",
    "LY_WZ",
    "MO_WX",
    "MO_WY",
    "MO_WZ",
    "RBC_O_10_12_L",
    "PLT_O_10_9_L",
    "RBC_He_pg",
    "Delta_He_pg",
    "RET_Y_ch",
    "RET_RBC_Y_ch",
    "IRF_Y_ch",
    "HYPO_He_PCT",
    "HYPER_He_PCT",
    "RPI",
    "RET_UPP",
    "RET_TNC",
    "PLT_F_10_9_L",
    "H_IPF",
    "IPFx_10_9_L",
]

overarching_features = [
    "identifier",
    "interval",
    "sexPulse",
    "agePulse",
    "ethnicPulse",
    "newDonor",
    "nDonation_hx2",
]

# through testing we have found features that are >0.8 correlated to the standard FBC features
#! take out during ML pre-processing
# redundant_features = [
#     "NE-BF%(%)",
#     "P-MFV(fL)",
#     "PLT-F_DATA_COUNT_A()",
#     "WNR_TOTAL_COUNT()",
#     "WBC_N_10_9_L",
#     "WBC-N(SSC-FSC)(10^3/uL)",
#     "PLT_O_10_9_L",
#     "EO-BF#(10^3/uL)",
#     "R-MFV(fL)",
#     "WDF_TOTAL_COUNT()",
#     "PLT_I_10_9_L",
#     "LY-BF%(%)",
#     "MN#(10^3/uL)",
#     "RBC(hsA)(10^6/uL)",
#     "RBC-BF-I(10^6/uL)",
#     "EO-BF%(%)",
#     "LYMP_10_9_L",
#     "PLT-F_PLOT_COUNT_A()",
#     "PDW_fL",
#     "NEUTx_10_9_L",
#     "RBC-O(hsA)(10^6/uL)",
#     "AREA-F#()",
#     "RET_TOTAL_COUNT()",
#     "PLT_F_10_9_L",
#     "LY-BF#(10^3/uL)",
#     "BA_N_PCT",
#     "HGB-O(g/dL)",
#     "PLT-F2(10^3/uL)",
#     "TNC_D_10_9_L",
#     "RBC_O_10_12_L",
#     "TNC_10_9_L",
#     "PMN%(%)",
#     "TNC_N_10_9_L",
#     "P_LCR_PCT",
#     "PMN#(10^3/uL)",
#     "MN%(%)",
#     "PLT-F_SIGNAL_COUNT_A()",
#     "TNC-N2(10^3/uL)",
#     "MO-BF#(10^3/uL)",
#     "WDF_PLOT_COUNT()",
#     "WBC-N2(10^3/uL)",
#     "BA_N_10_9_L",
#     "NE-BF#(10^3/uL)",
#     "NEUTx_PCT",
#     "WBC_D_10_9_L",
#     "RET_TNC",
#     "WBC-BF(10^3/uL)",
#     "WBC-D2(10^3/uL)",
#     "LYMP_PCT",
#     "MO-BF%(%)",
#     "WBC-N(SSC-FSC)2(10^3/uL)",
# ]

###########################
# MAIN SCRIPT
###########################

if __name__ == "__main__":
    params = get_params()
    print(params)
    data_path = params.interval_export
    interval_decrypt_export_linkage = params.interval_decrypt_export_linkage
    willtable_loc = params.willtable
    out_dir = params.out_dir
    raw_rbc_loc = params.interval_raw_rbc_embeddings
    # raw_ret_pltf_loc = params.interval_raw_ret_pltf
    raw_flowcyto_loc = params.interval_raw_flowcyto

    # import unprocessed INTERVAL
    df_unprocessed = pd.read_csv(data_path, encoding="latin1")
    # dropping all entries for which df_unprocessed has duplicate identifiers
    df_unprocessed = df_unprocessed.drop_duplicates(subset="identifier")
    df_unprocessed["identifier"] = df_unprocessed["identifier"].astype(int)

    df_decrypt = pd.read_csv(
        "data/irondef_data/data/XN_SAMPLE_processed_INTERVAL_20250406_120836.csv"
    )
    df_decrypt["ana_datetime"] = pd.to_datetime(
        df_decrypt["Date"] + " " + df_decrypt["Time"], format="%Y/%m/%d %H:%M:%S"
    )
    df_linkage = pd.read_csv(interval_decrypt_export_linkage)
    # df_linkage.rename(columns={"identifier": "donor_ID"}, inplace=True)
    df_decrypt = df_decrypt.rename(columns={"Analyzer ID": "FBC_analyser_ID"})
    df_decrypt = df_decrypt.merge(
        df_linkage[["donor_ID", "Sample No.", "Timepoint"]],
        on="Sample No.",
        how="inner",
    )
    # df_decrypt.drop(columns=["Unnamed: 0"], inplace=True)
    df_decrypt["Date"] = pd.to_datetime(df_decrypt["Date"])
    df_decrypt = df_decrypt.sort_values(by=["donor_ID", "Date"])

    willtable = pd.read_csv(willtable_loc)
    # Initialise a trust_rank column to give matchings in Will's table higher rank (0) than those manually matched by me
    df_decrypt["trust_rank"] = 1
    timepoints = ["_bl", "_24m", "_48m"]

    print("Number of rows before Will trust check:", df_decrypt.shape[0])

    for donor_id in df_decrypt["donor_ID"].unique():
        df_id = df_decrypt[df_decrypt["donor_ID"] == donor_id]
        will_id = willtable[willtable["identifier"] == donor_id]

        for timepoint in timepoints:
            df_timepoint = df_id[df_id["Timepoint"] == timepoint]

            if len(df_timepoint) > 1:
                will_entry = will_id[will_id["Timepoint"] == timepoint]

                if not will_entry.empty:
                    assert len(will_entry) == 1, "multiple in willtable"
                    sample_no = will_entry["Sample No."].iloc[0]
                    # Update trust_rank to 0 (very trustworthy)
                    df_decrypt.loc[
                        df_decrypt["Sample No."] == sample_no,
                        ["donor_ID", "Timepoint", "trust_rank"],
                    ] = [donor_id, timepoint, 0]
                else:
                    # Update trust_rank to 2 (untrustworthy)
                    df_decrypt.loc[
                        (df_decrypt["donor_ID"] == donor_id)
                        & (df_decrypt["Timepoint"] == timepoint),
                        "trust_rank",
                    ] = 2

    # get rid of untrustworthy rows
    df_decrypt = df_decrypt[df_decrypt["trust_rank"] != 2]
    # in case of duplicates per donor and timepoint, keep higher trustworthiness
    df_decrypt = df_decrypt.sort_values(
        by=["donor_ID", "Timepoint", "trust_rank"], ascending=True
    )
    df_decrypt = df_decrypt.drop_duplicates(
        subset=["donor_ID", "Timepoint"], keep="first"
    )

    # drop trust_rank column
    df_decrypt.drop(columns=["trust_rank"], inplace=True)

    print("Number of rows after Will trust check:", df_decrypt.shape[0])

    # add raw RBC embeddings
    raw_rbc_embeddings = pd.read_csv(raw_rbc_loc, parse_dates=["ana_datetime"])
    df_decrypt = df_decrypt.merge(
        raw_rbc_embeddings, on=["Sample No.", "ana_datetime"], how="left"
    )
    # # same for RET and PLT-F channel embeddings
    # raw_ret_pltf = pd.read_csv(raw_ret_pltf_loc, parse_dates=["ana_datetime"])
    # df_decrypt = df_decrypt.merge(
    #     raw_ret_pltf, on=["Sample No.", "ana_datetime"], how="left"
    # )
    # same for flow cytometry channel embeddings
    raw_flowcyto = pd.read_csv(raw_flowcyto_loc, parse_dates=["ana_datetime"])
    df_decrypt = df_decrypt.merge(
        raw_flowcyto, on=["Sample No.", "ana_datetime"], how="left"
    )

    # display duplicate sample no rows
    print(
        df_decrypt[df_decrypt.duplicated(subset="Sample No.", keep=False)][
            ["Sample No.", "ana_datetime", "donor_ID", "Timepoint"]
        ]
    )
    # assert no rows with duplicate sample no
    assert (
        df_decrypt["Sample No."].nunique() == df_decrypt.shape[0]
    ), "Duplicate sample no"

    df_decrypt.rename(columns={"ana_datetime": "analyser_datetime"}, inplace=True)

    # take away first character from Timepoint column to make it "bl", "24m", "48m"
    df_decrypt["Timepoint"] = df_decrypt["Timepoint"].str[1:]
    df_decrypt["donor_ID"] = df_decrypt["donor_ID"].astype(int)

    # drop columns with over 90% missing values
    # first print all those columns
    print(
        "Columns with over 90% missing values in decrypted data:\n",
        df_decrypt.columns[df_decrypt.isnull().mean() > 0.9],
    )
    # then drop them
    df_decrypt = df_decrypt.loc[:, df_decrypt.columns[df_decrypt.isnull().mean() < 0.9]]

    print(
        "Unique number of donors in decrypted data:", df_decrypt["donor_ID"].nunique()
    )

    # recalculate correlation to standard full blood count features and save the ones with less than 0.8 correlation
    STANDARD_FBC_FEATURES = [
        "PLT(10^3/uL)",
        "MPV(fL)",
        "PCT(%)",
        "RBC(10^6/uL)",
        "HGB(g/dL)",
        "HCT(%)",
        "MCV(fL)",
        "MCH(pg)",
        "MCHC(g/dL)",
        "RDW-SD(fL)",
        "WBC(10^3/uL)",
        "NEUT#(10^3/uL)",
        "LYMPH#(10^3/uL)",
        "MONO#(10^3/uL)",
        "EO#(10^3/uL)",
        "BASO#(10^3/uL)",
        "NEUT%(%)",
        "LYMPH%(%)",
        "MONO%(%)",
        "EO%(%)",
        "BASO%(%)",
    ]
    # get correlation of all features to standard FBC features
    corr = df_decrypt.corr(numeric_only=True)
    corr_features = []
    for standard_feature in STANDARD_FBC_FEATURES:
        for decrypt_feature in corr.columns:
            if (
                abs(corr.loc[standard_feature, decrypt_feature]) > 0.8
                and decrypt_feature not in STANDARD_FBC_FEATURES
            ):
                print(
                    f"Feature {decrypt_feature} is correlated to {standard_feature} with correlation {corr.loc[standard_feature, decrypt_feature]}"
                )
                corr_features.append(decrypt_feature)

    # make list of uncorrelated features
    uncorrelated_features = list(set(df_decrypt.columns) - set(corr_features))
    # rename uncorrelated features that are in renaming dict keys using the dict, rest stays the same
    uncorrelated_features = [renaming_dict.get(x, x) for x in uncorrelated_features]
    # save to json
    with open(f"{out_dir}/data/decrypt_blood_feats_uncorr.json", "w") as f:
        json.dump(uncorrelated_features, f)

    # get list of blood columns
    non_blood = [
        "Sample No.",
        "Date",
        "Time",
        "Date_sin",
        "Date_cos",
        "Time_sin",
        "Time_cos",
        "Reception Date",
        "Reception Date_sin",
        "Reception Date_cos",
        "Reception_Time_sin",
        "Reception_Time_cos",
        "donor_ID",
        "Timepoint",
        "FBC_analyser_ID",
        "analyser_datetime",
    ]
    decrypt_blood_feats = list(set(list(df_decrypt)) - set(non_blood))
    decrypt_blood_feats.sort()

    # add all decrypted with the correct timepoint
    df_bl = df_decrypt[(df_decrypt["Timepoint"] == "bl")][
        decrypt_blood_feats
        + ["donor_ID", "Sample No.", "FBC_analyser_ID", "analyser_datetime"]
    ]
    print("Number of bl samples in decrypted data:", df_bl.shape[0])
    df_bl.rename(columns={"donor_ID": "identifier"}, inplace=True)
    df_bl.rename(columns={x: x + "_bl" for x in decrypt_blood_feats}, inplace=True)
    df_bl.rename(columns={"Sample No.": "Sample No._bl"}, inplace=True)
    df_bl.rename(columns={"FBC_analyser_ID": "FBC_analyser_ID_bl"}, inplace=True)
    df_bl.rename(columns={"analyser_datetime": "analyser_datetime_bl"}, inplace=True)
    df_unprocessed = df_unprocessed.merge(
        df_bl, on="identifier", how="left", validate="one_to_one"
    )

    df_24m = df_decrypt[(df_decrypt["Timepoint"] == "24m")][
        decrypt_blood_feats
        + ["donor_ID", "Sample No.", "FBC_analyser_ID", "analyser_datetime"]
    ]
    print("Number of 24m samples in decrypted data:", df_24m.shape[0])
    df_24m.rename(columns={"donor_ID": "identifier"}, inplace=True)
    df_24m.rename(columns={x: x + "_24m" for x in decrypt_blood_feats}, inplace=True)
    df_24m.rename(columns={"Sample No.": "Sample No._24m"}, inplace=True)
    df_24m.rename(columns={"FBC_analyser_ID": "FBC_analyser_ID_24m"}, inplace=True)
    df_24m.rename(columns={"analyser_datetime": "analyser_datetime_24m"}, inplace=True)
    df_unprocessed = df_unprocessed.merge(
        df_24m, on="identifier", how="left", validate="one_to_one"
    )

    df_48m = df_decrypt[(df_decrypt["Timepoint"] == "48m")][
        decrypt_blood_feats
        + ["donor_ID", "Sample No.", "FBC_analyser_ID", "analyser_datetime"]
    ]
    print("Number of 48m samples in decrypted data:", df_48m.shape[0])
    df_48m.rename(columns={"donor_ID": "identifier"}, inplace=True)
    df_48m.rename(columns={x: x + "_48m" for x in decrypt_blood_feats}, inplace=True)
    df_48m.rename(columns={"Sample No.": "Sample No._48m"}, inplace=True)
    df_48m.rename(columns={"FBC_analyser_ID": "FBC_analyser_ID_48m"}, inplace=True)
    df_48m.rename(columns={"analyser_datetime": "analyser_datetime_48m"}, inplace=True)
    df_unprocessed = df_unprocessed.merge(
        df_48m, on="identifier", how="left", validate="one_to_one"
    )

    # drop all old timepoint rich
    df_unprocessed.drop(columns=[x + "_bl" for x in export_blood_feats], inplace=True)
    df_unprocessed.drop(columns=[x + "_24m" for x in export_blood_feats], inplace=True)
    df_unprocessed.drop(columns=[x + "_48m" for x in export_blood_feats], inplace=True)

    # list of some other features that have multiple timepoints
    multiple_measurements_features = decrypt_blood_feats + [
        "ht",
        "wt",
        "blood6m",
        "blood2y",
        "bloodLife",
        "ironLow",
        "ironSupp",
        "ironFreq",
        "CRP",
        "FERR",
        "IRON",
        "TRANSFS",
        "UIBC",
        "TRANSF",
        "HEP",
        "AnalyserID",
        "menopause",
        "Sample No.",
        "ironSupp",  # has only 18m and 24m
        "ironFreq",
        "supp_otc_2",  # "If you take any over the counter dietary or vitamin supplements, do they contain iron?"
        "analyser_datetime",
    ]

    # building our final dataframe piece by piece
    df = pd.DataFrame()

    for feature in multiple_measurements_features:
        for time_point in ["_bl", "_24m", "_48m"]:
            if feature + time_point in df_unprocessed.columns:
                df[feature + time_point] = df_unprocessed[feature + time_point]

    df = df.copy()
    print("DEBUG: Number of rows in dataframe:", df.shape[0])

    # # keep only within suggested limits (Vis & Huisman, 2016)
    # df = df[df["HGB_g_dL_bl"] >= 7.0]
    # df = df[(df["WBC_10_9_L_bl"] >= 2.0) & (df["WBC_10_9_L_bl"] <= 40.0)]
    # df = df[df["PLT_F_10_9_L_bl"] >= 50.0]
    # df = df[df["NEUT_10_9_L_bl"] >= 0.5]

    # convert HGB to g/L
    df["HGB(g/L)_bl"] = df["HGB(g/dL)_bl"] * 10
    df["HGB(g/L)_24m"] = df["HGB(g/dL)_24m"] * 10
    df["HGB(g/L)_48m"] = df["HGB(g/dL)_48m"] * 10
    df.drop(columns=["HGB(g/dL)_bl", "HGB(g/dL)_24m", "HGB(g/dL)_48m"], inplace=True)

    # add subject sex as column
    df["subject_gender"] = df_unprocessed["sexPulse"].astype(str)
    df.loc[df["subject_gender"] == "1", "subject_gender"] = "M"
    df.loc[df["subject_gender"] == "2", "subject_gender"] = "F"

    # add subject age as column
    df["FBC_subject_age_bl"] = df_unprocessed["agePulse"]
    df["FBC_subject_age_24m"] = df["FBC_subject_age_bl"] + 2
    df["FBC_subject_age_48m"] = df["FBC_subject_age_bl"] + 4

    # add subject ethnicity as column
    df["subject_ethnicity"] = df_unprocessed["ethnicPulse"]

    # add subject trial arm as column
    df["subject_trial_arm"] = df_unprocessed["interval"]

    # add subject newDonor as column
    # df["subject_newDonor"] = df_unprocessed["newDonor"].astype(bool)
    df["subject_newDonor"] = df_unprocessed["nDonation_hx2"] == 0

    # add number of low-Hb deferrals as column
    df["subject_lowHb_deferrals_24m"] = df_unprocessed["nLowHB"]
    df["subject_lowHb_deferrals_48m"] = df_unprocessed["nLowHB_p2"]
    df["subject_lowHb_deferrals_2yprior"] = df_unprocessed["nLowHB_hx2"]

    # add number of donations and consequently iron lost as column
    df_unprocessed["nDonation"] = df_unprocessed["nDonation"].fillna(0)
    df_unprocessed["nUnder"] = df_unprocessed["nUnder"].fillna(0)
    df["subject_nDonations_24m"] = (
        df_unprocessed["nDonation"] + df_unprocessed["nUnder"]
    )
    df_unprocessed["nDonation_p2"] = df_unprocessed["nDonation_p2"].fillna(0)
    df_unprocessed["nUnder_p2"] = df_unprocessed["nUnder_p2"].fillna(0)
    df["subject_nDonations_48m"] = (
        df_unprocessed["nDonation_p2"] + df_unprocessed["nUnder_p2"]
    )
    # add subject dropout based on wether there was an attendance date at one timepoint and no date at the next
    df["subject_dropout_24m"] = (~df_unprocessed["attendanceDate"].isna()) & (
        df_unprocessed["attendanceDate_24m"].isna()
    )
    df["subject_dropout_48m"] = (~df_unprocessed["attendanceDate_24m"].isna()) & (
        df_unprocessed["attendanceDate_48m"].isna()
    )

    # men lose around 260 mg iron per donation, women 239 mg, menstrual is 12 * 60/477 of a donation per year (re-check for paper)
    # --> over two years that's like donating 3 times extra for women (on average)!
    # NB: initialise as float (0.0) and use .loc[mask, col] = ... — the previous
    # chained assignment (df["col"][mask] = ...) silently no-ops under pandas-3.0
    # Copy-on-Write and raised on the int64→float upcast. .loc with a Series RHS
    # aligns on index identically to the old chained assignment, so values are
    # unchanged; the column was upcast to float64 by the float F-branch regardless.
    df["subject_iron_loss_24m"] = 0.0
    df.loc[df["subject_gender"] == "M", "subject_iron_loss_24m"] = (
        260 * df["subject_nDonations_24m"]
    )
    df.loc[df["subject_gender"] == "F", "subject_iron_loss_24m"] = (
        239 * df["subject_nDonations_24m"] + 24 * 60 / 477 * 239
    )
    df["subject_iron_loss_48m"] = 0.0
    df.loc[df["subject_gender"] == "M", "subject_iron_loss_48m"] = (
        260 * df["subject_nDonations_48m"]
    )
    df.loc[df["subject_gender"] == "F", "subject_iron_loss_48m"] = (
        239 * df["subject_nDonations_48m"] + 24 * 60 / 477 * 239
    )

    # rename height and weight columns
    df.rename(
        columns={
            "ht_bl": "subject_height_bl",
            "ht_24m": "subject_height_24m",
            "ht_48m": "subject_height_48m",
        },
        inplace=True,
    )
    df.rename(
        columns={
            "wt_bl": "subject_weight_bl",
            "wt_24m": "subject_weight_24m",
            "wt_48m": "subject_weight_48m",
        },
        inplace=True,
    )

    # rename and re-code iron supplement columns
    df.rename(
        columns={
            "ironSupp_24m": "subject_ironSupp_gp_24m",
            "ironFreq_24m": "subject_ironFreq_24m",
            "supp_otc_2_24m": "subject_ironSupp_otc_24m",
        },
        inplace=True,
    )
    df["subject_ironSupp_gp_24m"] = df["subject_ironSupp_gp_24m"].replace({2: 0})
    df["subject_ironFreq_24m"] = df["subject_ironFreq_24m"].replace(
        {998: 0, 5: 1, 4: 2, 2: 4, 1: 5}
    )
    # .loc instead of chained assignment: df["col"][mask] = ... silently no-ops
    # under pandas-3.0 Copy-on-Write (the write lands on a temporary copy). .loc
    # aligns the mask on the index identically, so behaviour is unchanged.
    df.loc[
        df["subject_ironSupp_gp_24m"] == 0, "subject_ironFreq_24m"
    ] = 0  # set frequency to 0 if no supplement
    df["subject_ironSupp_otc_24m"] = df["subject_ironSupp_otc_24m"].replace(
        {2: 0, 999: 0}
    )
    df.loc[
        df_unprocessed["supp_otc_24m"].isin([2, 999]), "subject_ironSupp_otc_24m"
    ] = 0  # set supplement to 0 if original column asking about over the counter supplements is 2 or 999

    # add diabetic medication as column
    df["subject_diabetic_medication_24m"] = df_unprocessed["med_gluc_24m"]
    df["subject_diabetic_medication_24m"] = df[
        "subject_diabetic_medication_24m"
    ].replace({2: 0, 999: 0})

    # rename remaining FBC features
    # check all keys in renaming_dict are in df
    for key in renaming_dict:
        if key not in df.columns:
            print(f"Key {key} not in df")
    # check all keys in renaming_dict contain "("
    for key in renaming_dict:
        if "(" not in key:
            print(f"Key {key} doesn't contain '('!")
    df.rename(columns=renaming_dict, inplace=True)

    # save all current blood features to JSON
    blood_feats = []
    for time_point in ["_bl", "_24m", "_48m"]:
        blood_feats += [x + time_point for x in decrypt_blood_feats]
    # rename using renaming dict (only the ones in the dictionary, rest stays with current name)
    blood_feats = [renaming_dict.get(x, x) for x in blood_feats]

    blood_feats += ["HGB_g_L" + time_point for time_point in ["_bl", "_24m", "_48m"]]
    blood_feats.remove("HGB(g/dL)_bl")
    blood_feats.remove("HGB(g/dL)_24m")
    blood_feats.remove("HGB(g/dL)_48m")
    with open(f"{out_dir}/data/decrypt_blood_feats.json", "w") as f:
        json.dump(blood_feats, f)

    # add time columns
    df["FBC_datetime_ven_bl"] = pd.to_datetime(
        df_unprocessed["attendanceDate"] + df_unprocessed["appointmentTime"],
        format="%d%b%Y%H:%M",
    )
    df["FBC_datetime_process_bl"] = pd.to_datetime(
        df_unprocessed["processDate_bl"] + df_unprocessed["processTime_bl"],
        format="%d%b%Y%H:%M:%S",
    )
    df["FBC_datetime_ven_24m"] = pd.to_datetime(
        df_unprocessed["attendanceDate_24m"] + df_unprocessed["appointmentTime_24m"],
        format="%d%b%Y%H:%M:%S",
    )
    df["FBC_datetime_process_24m"] = pd.to_datetime(
        df_unprocessed["processDate_24m"] + df_unprocessed["processTime_24m"],
        format="%d%b%Y%H:%M:%S",
    )
    df["FBC_datetime_ven_48m"] = pd.to_datetime(
        df_unprocessed["attendanceDate_48m"] + df_unprocessed["appointmentTime_48m"],
        format="%d%b%Y%H:%M:%S",
    )
    df["FBC_datetime_process_48m"] = pd.to_datetime(
        df_unprocessed["processDate_48m"] + df_unprocessed["processTime_48m"],
        format="%d%b%Y%H:%M:%S",
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    df["FBC_sampleage_h_bl"] = (
        df["FBC_datetime_process_bl"] - df["FBC_datetime_ven_bl"]
    ).dt.total_seconds() / (60 * 60)
    df["FBC_sampleage_h_24m"] = (
        df["FBC_datetime_process_24m"] - df["FBC_datetime_ven_24m"]
    ).dt.total_seconds() / (60 * 60)
    df["FBC_sampleage_h_48m"] = (
        df["FBC_datetime_process_48m"] - df["FBC_datetime_ven_48m"]
    ).dt.total_seconds() / (60 * 60)

    # set study startdate
    studystart = min(df.loc[:, "FBC_datetime_ven_bl"].dropna()).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    # time into study in days
    df.loc[:, "FBC_t_d_bl"] = (
        df.loc[:, "FBC_datetime_process_bl"] - studystart
    ).dt.total_seconds() / (60 * 60 * 24)
    df.loc[:, "FBC_t_d_24m"] = (
        df.loc[:, "FBC_datetime_process_24m"] - studystart
    ).dt.total_seconds() / (60 * 60 * 24)
    df.loc[:, "FBC_t_d_48m"] = (
        df.loc[:, "FBC_datetime_process_48m"] - studystart
    ).dt.total_seconds() / (60 * 60 * 24)

    df["FBC_t_d_bl"] = (
        df["FBC_t_d_bl"].fillna(10_000_000).astype(int)
    )  # replace NaNs with 10_000_000 to avoid int casting error
    df["FBC_t_d_bl"] = df["FBC_t_d_bl"].replace(
        10_000_000, np.nan
    )  # replace back to NaNs
    df["FBC_t_d_24m"] = (
        df["FBC_t_d_24m"].fillna(10_000_000).astype(int)
    )  # same trick as above
    df["FBC_t_d_24m"] = df["FBC_t_d_24m"].replace(10_000_000, np.nan)
    df["FBC_t_d_48m"] = (
        df["FBC_t_d_48m"].fillna(10_000_000).astype(int)
    )  # same trick as above
    df["FBC_t_d_48m"] = df["FBC_t_d_48m"].replace(10_000_000, np.nan)

    # time in hours since start of day
    df.loc[:, "FBC_tday_h_bl"] = (
        df.loc[:, "FBC_datetime_process_bl"]
        - df.loc[:, "FBC_datetime_process_bl"].dt.floor("D")
    ).dt.total_seconds() / (60 * 60)
    df.loc[:, "FBC_tday_h_24m"] = (
        df.loc[:, "FBC_datetime_process_24m"]
        - df.loc[:, "FBC_datetime_process_24m"].dt.floor("D")
    ).dt.total_seconds() / (60 * 60)
    df.loc[:, "FBC_tday_h_48m"] = (
        df.loc[:, "FBC_datetime_process_48m"]
        - df.loc[:, "FBC_datetime_process_48m"].dt.floor("D")
    ).dt.total_seconds() / (60 * 60)

    # time in days since start of year
    df.loc[:, "FBC_tyear_d_bl"] = (
        df.loc[:, "FBC_datetime_process_bl"]
        - df.loc[:, "FBC_datetime_process_bl"].dt.to_period("Y").dt.to_timestamp()
    ).dt.total_seconds() / (60 * 60 * 24)
    df.loc[:, "FBC_tyear_d_24m"] = (
        df.loc[:, "FBC_datetime_process_24m"]
        - df.loc[:, "FBC_datetime_process_24m"].dt.to_period("Y").dt.to_timestamp()
    ).dt.total_seconds() / (60 * 60 * 24)
    df.loc[:, "FBC_tyear_d_48m"] = (
        df.loc[:, "FBC_datetime_process_48m"]
        - df.loc[:, "FBC_datetime_process_48m"].dt.to_period("Y").dt.to_timestamp()
    ).dt.total_seconds() / (60 * 60 * 24)

    df["FBC_tyear_d_bl"] = (
        df["FBC_tyear_d_bl"].fillna(10_000_000).astype(int)
    )  # same trick as above
    df["FBC_tyear_d_bl"] = df["FBC_tyear_d_bl"].replace(10_000_000, np.nan)
    df["FBC_tyear_d_24m"] = (
        df["FBC_tyear_d_24m"].fillna(10_000_000).astype(int)
    )  # same trick as above
    df["FBC_tyear_d_24m"] = df["FBC_tyear_d_24m"].replace(10_000_000, np.nan)
    df["FBC_tyear_d_48m"] = (
        df["FBC_tyear_d_48m"].fillna(10_000_000).astype(int)
    )  # same trick as above
    df["FBC_tyear_d_48m"] = df["FBC_tyear_d_48m"].replace(10_000_000, np.nan)

    # add weekday
    df.loc[:, "FBC_weekday_bl"] = df.loc[:, "FBC_datetime_process_bl"].dt.weekday
    df.loc[:, "FBC_weekday_24m"] = df.loc[:, "FBC_datetime_process_24m"].dt.weekday
    df.loc[:, "FBC_weekday_48m"] = df.loc[:, "FBC_datetime_process_48m"].dt.weekday

    # add analyser as column
    df["FBC_analyser_ID_bl"] = df_unprocessed["FBC_analyser_ID_bl"]
    df["FBC_analyser_ID_24m"] = df_unprocessed["FBC_analyser_ID_24m"]
    df["FBC_analyser_ID_48m"] = df_unprocessed["FBC_analyser_ID_48m"]

    # add identifier
    df["subject_ID"] = df_unprocessed["identifier"]

    # add bloodgroup as column
    df["subject_bloodgroup"] = df_unprocessed["ABORH"]

    # save filtered and cleaned dataframe
    write_crypt(df, f"{out_dir}/data/INTERVAL_queried_decrypted.crypt")
    print("Number of donors in final dataset:", df["subject_ID"].nunique())

    print(f"Number of baselines: {sum(~df["HGB_g_L_bl"].isna())}")
    print(f"Number of 24 months: {sum(~df["HGB_g_L_24m"].isna())}")
    print(f"Number of 48 months: {sum(~df["HGB_g_L_48m"].isna())}")

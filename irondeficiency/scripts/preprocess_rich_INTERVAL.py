import argparse
import importlib

import numpy as np
import pandas as pd
import yaml

from irondeficiency.config import get_params
from irondeficiency.io import read_crypt, write_crypt

from irondeficiency.shape_tracker import log_data_shape
from irondeficiency.utils import (
    add_menopause_updated_sex,
    classify_baseline_iron_status,
    classify_iron_status_strict,
    make_sex_iron_class,
)

if __name__ == "__main__":
    params = get_params()
    out_dir = params.out_dir
    pgs_scores = params.interval_ferritin_pgs
    fbc_pgs_scores = params.interval_fbc_pgs
    omicsmap = params.interval_omicsmap
    hfe_gt = params.interval_hfe_gt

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

    assert args.type in ["decrypted", "export"], "Invalid type argument"

    feature_lists = importlib.import_module(
        f"irondeficiency._feature_lists_{args.type}"
    )
    baseline_blood_feats = getattr(feature_lists, "baseline_blood_feats")
    twoyear_blood_feats = getattr(feature_lists, "twoyear_blood_feats")

    SHAPE_TRACKER_DIR = f"outs/preprocessing_prisma/interval_{args.type}/"
    STEP_NAME = "03_add_derived_columns"

    df = read_crypt(
        f"{out_dir}/data/INTERVAL_clean_{args.type}.crypt"
        if not args.skip_adjustment
        else f"{out_dir}/data/INTERVAL_clean_noadjust_{args.type}.crypt"
    )
    log_data_shape(STEP_NAME, df, "load_data", SHAPE_TRACKER_DIR)

    df.loc[
        df["subject_ethnicity"].isin(
            ["Eng/W/Scot/NI/Brit", "Other White backgrnd", "White Irish"]
        ),
        "subject_ethnicity",
    ] = "white"
    df.loc[
        ~(
            df["subject_ethnicity"].isin(
                [
                    "Eng/W/Scot/NI/Brit",
                    "Other White backgrnd",
                    "White Irish",
                    "Unknown",
                    "Not Disclosed",
                    "white",
                ]
            )
        ),
        "subject_ethnicity",
    ] = "non-white"
    log_data_shape(STEP_NAME, df, "rename_ethnicities", SHAPE_TRACKER_DIR)

    # calculate additional columns
    df["subject_bmi_bl"] = df["subject_weight_bl"] / (df["subject_height_bl"] ** 2)
    bins = np.array([0.0, 18.5, 25, 30, 40, 100])
    labels = ["<18.5", "18.5-25", "25-30", "30-40", ">40"]
    df["subject_bmi_bracket_bl"] = pd.cut(
        df.loc[:, "subject_bmi_bl"], bins=bins, labels=labels, right=False
    )
    log_data_shape(STEP_NAME, df, "add_bmi_bracket", SHAPE_TRACKER_DIR)

    bins = np.array([0.0, 18.0, 30.0, 50.0, 1000.0])
    labels = ["<18", "18-30", "30-50", ">50"]
    df["FBC_subject_age_bracket_bl"] = pd.cut(
        df.loc[:, "FBC_subject_age_bl"], bins=bins, labels=labels, right=False
    )
    df["FBC_subject_age_bracket_24m"] = pd.cut(
        df.loc[:, "FBC_subject_age_24m"], bins=bins, labels=labels, right=False
    )
    df["FBC_subject_age_bracket_48m"] = pd.cut(
        df.loc[:, "FBC_subject_age_48m"], bins=bins, labels=labels, right=False
    )
    log_data_shape(STEP_NAME, df, "add_age_bracket", SHAPE_TRACKER_DIR)
    # drop all rows with donors under 18
    df = df[df["FBC_subject_age_bracket_bl"] != "<18"]
    log_data_shape(STEP_NAME, df, "drop_under_18", SHAPE_TRACKER_DIR)

    # add columns for dropout reasons
    df["subject_dropout_Hb_24m"] = (df["subject_dropout_24m"]) & (
        df["subject_lowHb_deferrals_24m"] > 0
    )
    df["subject_dropout_other_24m"] = (df["subject_dropout_24m"]) & (
        df["subject_lowHb_deferrals_24m"] == 0
    )
    df["subject_dropout_Hb_48m"] = (df["subject_dropout_48m"]) & (
        df["subject_lowHb_deferrals_48m"] > 0
    )
    df["subject_dropout_other_48m"] = (df["subject_dropout_48m"]) & (
        df["subject_lowHb_deferrals_48m"] == 0
    )
    log_data_shape(STEP_NAME, df, "add_dropout_reasons", SHAPE_TRACKER_DIR)

    # add donation number bracket
    bins = np.array([0, 1, 3, 6, 9, 12, 1000])
    labels = ["0-1", "2-3", "4-6", "7-9", "10-12", ">12"]
    df["subject_nDonations_bracket_24m"] = pd.cut(
        df.loc[:, "subject_nDonations_24m"], bins=bins, labels=labels, right=False
    )
    df["subject_nDonations_bracket_48m"] = pd.cut(
        df.loc[:, "subject_nDonations_48m"], bins=bins, labels=labels, right=False
    )
    log_data_shape(STEP_NAME, df, "add_donation_number_bracket", SHAPE_TRACKER_DIR)

    df["TSAT_bl"] = df["IRON_bl"] / df["TRANSF_bl"] * 70.9  # PubMed 20722575
    log_data_shape(STEP_NAME, df, "add_TSAT", SHAPE_TRACKER_DIR)
    df["baseline_iron_class"] = df.apply(classify_baseline_iron_status, axis=1)
    df["baseline_sex_iron_class"] = df.apply(make_sex_iron_class, axis=1)
    log_data_shape(STEP_NAME, df, "add_baseline_iron_class", SHAPE_TRACKER_DIR)
    print("Baseline iron status:")
    print(df["baseline_iron_class"].value_counts())

    # format menopause status
    # cast to object first so string labels can be assigned into the numeric column
    df["menopause_bl"] = df["menopause_bl"].astype(object)
    df.loc[df["menopause_bl"] == 1.0, "menopause_bl"] = "yes"
    df.loc[df["menopause_bl"] == 2.0, "menopause_bl"] = "no"
    df.loc[df["menopause_bl"].isin([3.0, 4.0, 999.0]), "menopause_bl"] = "unknown"
    log_data_shape(STEP_NAME, df, "format_menopause", SHAPE_TRACKER_DIR)
    print("Menopause status:")
    print(df["menopause_bl"].value_counts())

    # add differences between BL and 24M
    for blood_feature in baseline_blood_feats:
        blood_feature = blood_feature[:-3]
        df[f"{blood_feature}_diff_24m"] = (
            df[f"{blood_feature}_24m"] - df[f"{blood_feature}_bl"]
        )

    log_data_shape(STEP_NAME, df, "add_blood_feature_diffs_bl_24m", SHAPE_TRACKER_DIR)

    # add strict iron class column (ferr<15 or >30, crp<5)
    df["sex_meno_class"] = df.apply(add_menopause_updated_sex, axis=1)
    log_data_shape(STEP_NAME, df, "add_sex_meno_class", SHAPE_TRACKER_DIR)
    df["crp_over_5"] = np.where(df["CRP_bl"].notnull(), df["CRP_bl"] > 5, np.nan)
    log_data_shape(STEP_NAME, df, "add_crp_over_5_indicator", SHAPE_TRACKER_DIR)
    df["class_ferrlow_crplow_gap_bl"] = df.apply(
        lambda x: classify_iron_status_strict(x, "_bl"), axis=1
    )
    df["class_ferrlow_crplow_gap_24m"] = df.apply(
        lambda x: classify_iron_status_strict(x, "_24m"), axis=1
    )
    df["class_ferrlow_crplow_gap_48m"] = df.apply(
        lambda x: classify_iron_status_strict(x, "_48m"), axis=1
    )
    log_data_shape(STEP_NAME, df, "add_strict_iron_class", SHAPE_TRACKER_DIR)

    # add information on when a donor became iron deficienct
    df["became_irondeficient"] = np.nan
    # cast to object first so string labels can be assigned into the numeric column
    df["became_irondeficient"] = df["became_irondeficient"].astype(object)
    df.loc[
        (df["class_ferrlow_crplow_gap_bl"] == 0.0)
        & (df["class_ferrlow_crplow_gap_24m"] == 1.0),
        "became_irondeficient",
    ] = "24m"
    df.loc[
        (df["class_ferrlow_crplow_gap_24m"] == 0.0)
        & (df["class_ferrlow_crplow_gap_48m"] == 1.0),
        "became_irondeficient",
    ] = "48m"
    log_data_shape(STEP_NAME, df, "add_became_irondeficient", SHAPE_TRACKER_DIR)
    print("Became irondeficient:")
    print(df["became_irondeficient"].value_counts())

    # add columns to indicate iron class based on Hb drop or ferritin levels
    #! have amended Hb drop to also include anaemia or ferritin<15
    HB_DROP_THRESHOLD = 10  # EHA abstract threshold is 10 g/L
    FERR_LOW_THRESHOLD = 15
    df["hgb_drop_24m"] = np.where(
        (df["HGB_g_L_bl"].notnull()) & (df["HGB_g_L_24m"].notnull()),
        df["HGB_g_L_bl"] - df["HGB_g_L_24m"] > HB_DROP_THRESHOLD,
        np.nan,
    )
    df["hgb_drop_48m"] = np.where(
        (df["HGB_g_L_24m"].notnull()) & (df["HGB_g_L_48m"].notnull()),
        df["HGB_g_L_24m"] - df["HGB_g_L_48m"] > HB_DROP_THRESHOLD,
        np.nan,
    )
    log_data_shape(STEP_NAME, df, "add_hgb_drop", SHAPE_TRACKER_DIR)
    print("DEBUG:", df["hgb_drop_24m"].isna().sum())
    # amend hgb_drop label to also include anaemic people at later time
    anaemic_males_mask_24m = (df["subject_gender"] == "M") & (df["HGB_g_L_24m"] < 130)
    anaemic_females_mask_24m = (df["subject_gender"] == "F") & (df["HGB_g_L_24m"] < 120)
    df.loc[anaemic_males_mask_24m, "hgb_drop_24m"] = 1.0
    df.loc[anaemic_females_mask_24m, "hgb_drop_24m"] = 1.0
    anaemic_males_mask_48m = (df["subject_gender"] == "M") & (df["HGB_g_L_24m"] < 130)
    anaemic_females_mask_48m = (df["subject_gender"] == "F") & (df["HGB_g_L_48m"] < 120)
    df.loc[anaemic_males_mask_48m, "hgb_drop_48m"] = 1.0
    df.loc[anaemic_females_mask_48m, "hgb_drop_48m"] = 1.0
    print("DEBUG:", df["hgb_drop_24m"].isna().sum())
    log_data_shape(STEP_NAME, df, "amend_hgb_drop_later_time", SHAPE_TRACKER_DIR)

    # amend hgb_drop label for people who dropped out due to Hb deferral and started less than the HB_DROP_THRESHOLD
    # above donation threshold
    male_mask_24m = (
        (df["subject_gender"] == "M")
        & (df["subject_dropout_Hb_24m"])
        & (df["HGB_g_L_bl"] - 135 <= HB_DROP_THRESHOLD)
    )
    female_mask_24m = (
        (df["subject_gender"] == "F")
        & (df["subject_dropout_Hb_24m"])
        & (df["HGB_g_L_bl"] - 125 <= HB_DROP_THRESHOLD)
    )
    df.loc[male_mask_24m, "hgb_drop_24m"] = 1.0
    df.loc[female_mask_24m, "hgb_drop_24m"] = 1.0
    male_mask_48m = (
        (df["subject_gender"] == "M")
        & (df["subject_dropout_Hb_48m"])
        & (df["HGB_g_L_24m"] - 135 <= HB_DROP_THRESHOLD)
    )
    female_mask_48m = (
        (df["subject_gender"] == "F")
        & (df["subject_dropout_Hb_48m"])
        & (df["HGB_g_L_24m"] - 125 <= HB_DROP_THRESHOLD)
    )
    df.loc[male_mask_48m, "hgb_drop_48m"] = 1.0
    df.loc[female_mask_48m, "hgb_drop_48m"] = 1.0
    print("DEBUG:", df["hgb_drop_24m"].isna().sum())
    log_data_shape(STEP_NAME, df, "amend_hgb_drop_deferral", SHAPE_TRACKER_DIR)

    df["ferrlow_bl"] = np.where(
        df["FERR_bl"].notnull(), df["FERR_bl"] < FERR_LOW_THRESHOLD, np.nan
    )
    df["ferrlow_24m"] = np.where(
        df["FERR_24m"].notnull(), df["FERR_24m"] < FERR_LOW_THRESHOLD, np.nan
    )
    df["ferrlow_48m"] = np.where(
        df["FERR_48m"].notnull(), df["FERR_48m"] < FERR_LOW_THRESHOLD, np.nan
    )
    log_data_shape(STEP_NAME, df, "add_ferrlow_labels", SHAPE_TRACKER_DIR)

    # add label probabilities for iron deficiency based on ferritin levels (linear interpolation)
    def add_iron_deficiency_labels(row, time_point: str):
        ferr = row[f"FERR_{time_point}"]
        if ferr < 15:
            return 1.0
        elif ferr > 45:
            return 0.0
        elif 15 <= ferr <= 45:
            return 1 - (ferr - 15) / (45 - 15)
        else:
            return np.nan

    df["ferrlow_probpos_bl"] = df.apply(
        lambda x: add_iron_deficiency_labels(x, "bl"), axis=1
    )
    df["ferrlow_probneg_bl"] = 1 - df["ferrlow_probpos_bl"]
    df["ferrlow_probpos_24m"] = df.apply(
        lambda x: add_iron_deficiency_labels(x, "24m"), axis=1
    )
    df["ferrlow_probneg_24m"] = 1 - df["ferrlow_probpos_24m"]
    df["ferrlow_probpos_48m"] = df.apply(
        lambda x: add_iron_deficiency_labels(x, "48m"), axis=1
    )
    df["ferrlow_probneg_48m"] = 1 - df["ferrlow_probpos_48m"]
    log_data_shape(STEP_NAME, df, "add_ferrlow_probabilities", SHAPE_TRACKER_DIR)

    df.loc[df["ferrlow_24m"] == 1.0, "hgb_drop_24m"] = 1.0
    df.loc[df["ferrlow_48m"] == 1.0, "hgb_drop_48m"] = 1.0
    df.loc[df["ferrlow_24m"].isna(), "hgb_drop_24m"] = np.nan
    df.loc[df["ferrlow_48m"].isna(), "hgb_drop_48m"] = np.nan
    log_data_shape(STEP_NAME, df, "add_ferrlow_labels_to_hgb_drop", SHAPE_TRACKER_DIR)

    # add similar label column as above but based on Hb deferrals
    # label should be one if the donor has had at least 1 Hb deferral
    # OR if they have 24-month ferritin < 15
    # OR if they have 24-month Hb under low-threshold
    df["hgb_deferral_24m"] = np.where(
        (df["subject_lowHb_deferrals_24m"] > 0)
        # | (df["FERR_24m"] < FERR_LOW_THRESHOLD)
        | ((df["subject_gender"] == "M") & (df["HGB_g_L_24m"] < 130))
        | ((df["subject_gender"] == "F") & (df["HGB_g_L_24m"] < 120)),
        1.0,
        np.where(
            df["subject_lowHb_deferrals_24m"].isna()
            # & df["FERR_24m"].isna()
            & df["HGB_g_L_24m"].isna(),
            np.nan,
            0.0,
        ),
    )
    log_data_shape(STEP_NAME, df, "add_hgb_deferral_24m_label", SHAPE_TRACKER_DIR)

    # add columns (BL, 24M) based on "gold standard" defined by Joseph Taylor (Barts Health) and Joseph Wacira (MRC The Gambia)
    def TfR_F_Index(Transfs,ferritin):
        """""
        This function computes the ration of TRANSfs OVER log ferriting
        inputs:
        - Transfs
        - ferritin
        Returns the ratio
        """
        return Transfs/np.log(np.maximum(ferritin, 1.1))
    
    df["gs_bl"] = TfR_F_Index(df["TRANSF_bl"], df["FERR_bl"])

    def Gold_Standard_24(df):
        change_hgb=df['HGB_g_L_bl']-df['HGB_g_L_24m']
        
        # keep only subjects with HGB change outside of [0,10] g/L and ferritin at baseline >=15 ug/L
        hgb_inbetween=((change_hgb<=0.0) | (change_hgb>=10.0))
        df_good=df[hgb_inbetween]
        df_good=df_good[df_good["FERR_bl"]>=15.0]

        change_mcv=df_good['MCV_fL_bl']-df_good['MCV_fL_24m']
        change_mch=df_good['MCH_pg_bl']-df_good['MCH_pg_24m']
        change_hgb=df_good['HGB_g_L_bl']-df_good['HGB_g_L_24m']
        hgb_positives=(change_hgb>=10.0).astype(int)
        mcv_positive=(change_mcv>0.0).astype(int)
        mch_positive=(change_mch>0.0).astype(int)

        new_label=(hgb_positives & mcv_positive & mch_positive).astype(int)
        return new_label

    df["gs_24m"] = Gold_Standard_24(df)
    log_data_shape(STEP_NAME, df, "add_gold_standard_labels", SHAPE_TRACKER_DIR)

    # add column to encode INTERVAL trial arm severity
    # trial arm entries are ['F12', None, 'F14', 'M08', 'F16', 'M12', 'M10']
    df["subject_trial_arm_severity"] = df["subject_trial_arm"].map(
        {
            "F12": 3,
            "F14": 2,
            "F16": 1,
            "M08": 3,
            "M12": 2,
            "M10": 1,
            None: np.nan,
        }
    )
    log_data_shape(STEP_NAME, df, "add_trial_arm_severity", SHAPE_TRACKER_DIR)

    for timepoint in ["bl", "24m", "48m"]:
        df[f"HGB_under_donation_threshold_{timepoint}"] = df.apply(
            lambda row: (
                (
                    row[f"HGB_g_L_{timepoint}"] < 135
                    if row["subject_gender"] == "M"
                    else (
                        row[f"HGB_g_L_{timepoint}"] < 125
                        if row["subject_gender"] == "F"
                        else np.nan
                    )
                )
                if pd.notnull(row[f"HGB_g_L_{timepoint}"])
                else np.nan
            ),
            axis=1,
        ).astype(float)
    log_data_shape(STEP_NAME, df, "add_hgb_under_donation_threshold", SHAPE_TRACKER_DIR)

    # add columns for ferritin PGS scores (Scores: 27/11/2024)
    ferritin_pgs = pd.read_csv(pgs_scores, sep="\t")
    omicsmap = pd.read_csv(omicsmap)
    ferritin_pgs = pd.merge(
        ferritin_pgs,
        omicsmap,
        left_on="Sample",
        right_on="Affymetrix_QC_bl",
        how="left",
    )
    df = pd.merge(
        df,
        ferritin_pgs[["Effect", "identifier"]],
        left_on="subject_ID",
        right_on="identifier",
        how="left",
    )
    df = df.rename(columns={"Effect": "pgs_ferritin"})
    log_data_shape(STEP_NAME, df, "merge_ferritin_pgs", SHAPE_TRACKER_DIR)
    # add columns for FBC PGS scores (Scores: 18/12/2024)
    fbc_pgs = pd.read_csv(fbc_pgs_scores)
    fbc_pgs = pd.merge(
        fbc_pgs,
        omicsmap,
        left_on="omics_ID",
        right_on="Affymetrix_QC_bl",
        how="left",
    )
    df = pd.merge(
        df,
        fbc_pgs[
            [
                "pgs_hct",
                "pgs_hgb",
                "pgs_mch",
                "pgs_mcv",
                "pgs_mpv",
                "pgs_pdw",
                "pgs_plt",
                "pgs_rdw",
                "subject_genetic_ancestry",
                "subject_genetic_PC1",
                "subject_genetic_PC2",
                "subject_genetic_PC3",
                "subject_genetic_PC4",
                "subject_genetic_PC5",
                "subject_genetic_PC6",
                "subject_genetic_PC7",
                "subject_genetic_PC8",
                "subject_genetic_PC9",
                "subject_genetic_PC10",
                "identifier",
            ]
        ],
        left_on="subject_ID",
        right_on="identifier",
        how="left",
    )
    log_data_shape(STEP_NAME, df, "merge_fbc_pgs", SHAPE_TRACKER_DIR)
    # add columns for HFE genotypes
    hfe_gt = pd.read_csv(hfe_gt, sep="\t")
    hfe_gt = pd.merge(
        hfe_gt,
        omicsmap,
        left_on="Unnamed: 0",
        right_on="Affymetrix_QC_bl",
        how="left",
    )

    def classify_haemchrom(row):
        cg = row["6:26091179-C-G"]
        at = row["6:26091185-A-T"]
        ga = row["6:26093141-G-A"]

        if ga == 2:
            return "C282Y homo"
        if cg == 2:
            return "H63D homo"
        if at == 2:
            return "S65C homo"
        if (ga == 0) & (cg == 0) & (at == 0):
            return "all reference"
        else:
            return "others"

    hfe_gt["Haemochromatosis Group"] = hfe_gt.apply(classify_haemchrom, axis=1)

    df = pd.merge(
        df,
        hfe_gt[["identifier", "Haemochromatosis Group"]],
        left_on="subject_ID",
        right_on="identifier",
        how="left",
    )
    log_data_shape(STEP_NAME, df, "merge_hfe_gt", SHAPE_TRACKER_DIR)

    # binary encode entries in "Haemochromatosis Group" column
    for group in ["all reference", "C282Y homo", "H63D homo", "S65C homo"]:
        column_name = f"hfe {group}"
        df[column_name] = (df["Haemochromatosis Group"] == group).astype(int)

    # define our own normal ranges based on new donor population
    # (as they will be the general public we expect to want to screen)
    normal_ranges_newdonors = {}
    df_newdonor_male = df[df["subject_newDonor"] & (df["subject_gender"] == "M")]
    df_newdonor_female = df[df["subject_newDonor"] & (df["subject_gender"] == "F")]
    for i, blood_feature in enumerate(baseline_blood_feats):
        #     normal_ranges[rich_with_units[i]] = {
        # print("Calculating normal range for", blood_feature)
        normal_ranges_newdonors[blood_feature] = {
            "Male": {
                "Median": float(df_newdonor_male[blood_feature].median()),
                "P2.5": float(df_newdonor_male[blood_feature].quantile(0.025)),
                "P97.5": float(df_newdonor_male[blood_feature].quantile(0.975)),
            },
            "Female": {
                "Median": float(df_newdonor_female[blood_feature].median()),
                "P2.5": float(df_newdonor_female[blood_feature].quantile(0.025)),
                "P97.5": float(df_newdonor_female[blood_feature].quantile(0.975)),
            },
        }

    # save normal ranges to yaml
    with open(f"{out_dir}/normal_ranges_newdonors.yaml", "w") as f:
        yaml.dump(normal_ranges_newdonors, f)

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

    #! hard-coding reference lows for abstract submission -> these are the national references
    mcv_low = 83
    mch_low = 25
    normal_ranges_newdonors["HGB_g_L_bl"]["Male"]["P2.5"] = 130
    normal_ranges_newdonors["HGB_g_L_bl"]["Female"]["P2.5"] = 120

    def add_pred_columns(df, time_point: str):
        df[f"MCV_pred_{time_point}"] = np.where(
            df[f"MCV_fL_{time_point}"].notnull(),
            df[f"MCV_fL_{time_point}"] < mcv_low,
            np.nan,
        )
        df[f"MCH_pred_{time_point}"] = np.where(
            df[f"MCH_pg_{time_point}"].notnull(),
            df[f"MCH_pg_{time_point}"] < mch_low,
            np.nan,
        )
        df[f"HGB_pred_{time_point}"] = np.where(
            df[f"HGB_g_L_{time_point}"].notnull(),  # Check if HGB value is not null
            np.where(
                df["subject_gender"] == "M",  # Condition for male
                df[f"HGB_g_L_{time_point}"]
                < normal_ranges_newdonors["HGB_g_L_bl"]["Male"]["P2.5"],
                np.where(
                    df["subject_gender"] == "F",  # Condition for female
                    df[f"HGB_g_L_{time_point}"]
                    < normal_ranges_newdonors["HGB_g_L_bl"]["Female"]["P2.5"],
                    np.nan,  # Handle unexpected cases
                ),
            ),
            np.nan,  # Assign NaN if HGB value is null
        )
        df[f"MCV_pred_aneamic_{time_point}"] = np.where(
            (df[f"MCV_pred_{time_point}"] == 1.0)
            & (df[f"HGB_pred_{time_point}"] == 1.0),
            1.0,
            0.0,
        )
        df[f"MCH_pred_aneamic_{time_point}"] = np.where(
            (df[f"MCH_pred_{time_point}"] == 1.0)
            & (df[f"HGB_pred_{time_point}"] == 1.0),
            1.0,
            0.0,
        )
        df[f"currentscreening_pred_{time_point}"] = np.where(
            (df[f"MCV_pred_{time_point}"] == 1.0)
            | (df[f"MCH_pred_{time_point}"] == 1.0)
            | (df[f"HGB_pred_{time_point}"] == 1.0),
            1.0,
            0.0,
        )
        df[f"currentscreening_pred_anaemic_{time_point}"] = np.where(
            (
                (df[f"MCV_pred_{time_point}"] == 1.0)
                | (df[f"MCH_pred_{time_point}"] == 1.0)
                | (df[f"HGB_pred_{time_point}"] == 1.0)
            )
            & (df[f"HGB_pred_{time_point}"] == 1.0),
            1.0,
            0.0,
        )

    # add columns for predictions
    add_pred_columns(df, "bl")
    add_pred_columns(df, "24m")
    add_pred_columns(df, "48m")
    log_data_shape(STEP_NAME, df, "add_refrange_prediction_columns", SHAPE_TRACKER_DIR)

    # delete all columns starting with "identifier" that have accumulated through the script
    df = df.loc[:, ~df.columns.str.startswith("identifier")]
    log_data_shape(
        STEP_NAME, df, "delete_superfluous_identifier_columns", SHAPE_TRACKER_DIR
    )

    # add blood group A/B/AB vs O label and RhD positive/negative label
    df["subject_bloodgroup_o"] = np.nan
    df["subject_bloodgroup_rhd_positive"] = np.nan

    df["subject_bloodgroup"] = df["subject_bloodgroup"].astype(str)

    df.loc[df["subject_bloodgroup"].str.startswith("O"), "subject_bloodgroup_o"] = 1
    df.loc[
        df["subject_bloodgroup"].str.startswith(("A", "B")), "subject_bloodgroup_o"
    ] = 0
    df.loc[
        df["subject_bloodgroup"].str.contains("\+"),
        "subject_bloodgroup_rhd_positive",
    ] = 1
    df.loc[
        df["subject_bloodgroup"].str.contains("\-"), "subject_bloodgroup_rhd_positive"
    ] = 0
    log_data_shape(STEP_NAME, df, "add_subject_bloodgroup_labels", SHAPE_TRACKER_DIR)

    # save preprocessed data to file
    write_crypt(
        df,
        f"{out_dir}/data/INTERVAL_preprocessed_{args.type}.crypt"
        if not args.skip_adjustment
        else f"{out_dir}/data/INTERVAL_preprocessed_noadjust_{args.type}.crypt",
    )

    print(f"Number of baselines: {sum(~df['HGB_g_L_bl'].isna())}")
    print(f"Number of 24 months: {sum(~df['HGB_g_L_24m'].isna())}")
    print(f"Number of 48 months: {sum(~df['HGB_g_L_48m'].isna())}")

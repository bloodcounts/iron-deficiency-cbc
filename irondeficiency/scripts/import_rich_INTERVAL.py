from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from irondeficiency.config import get_params
from irondeficiency.io import write_crypt
from irondeficiency.shape_tracker import log_data_shape

###########################
# COLUMNS
###########################

features_blood = [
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

multiple_measurements_features = features_blood + [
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
    "ironSupp",  # has only 18m and 24m
    "ironFreq",
    "supp_otc_2",  # "If you take any over the counter dietary or vitamin supplements, do they contain iron?"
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

SHAPE_TRACKER_DIR = "outs/preprocessing_prisma/interval_export/"
STEP_NAME = "01_import_INTERVAL_export"

###########################
# MAIN SCRIPT
###########################

if __name__ == "__main__":
    params = get_params()
    # print(params)
    data_path = params.interval_export
    mach_file = params.interval_machine_linkage
    out_dir = params.out_dir

    # import unprocessed INTERVAL
    df_unprocessed = pd.read_csv(data_path, encoding="latin1")
    log_data_shape(STEP_NAME, df_unprocessed, "data_loading", SHAPE_TRACKER_DIR)

    print(
        "Number of duplicate donors in unprocessed file:",
        sum(df_unprocessed.duplicated("identifier")),
    )
    # dropping all entries for which df_unprocessed has duplicate identifiers
    df_unprocessed = df_unprocessed.drop_duplicates(subset="identifier")
    log_data_shape(
        STEP_NAME, df_unprocessed, "drop_duplicate_identifiers", SHAPE_TRACKER_DIR
    )

    # link to used machine
    machine_meta = pd.read_csv(mach_file)
    machine_meta = machine_meta.rename(columns={"Analyzer ID": "Instrument"})
    df_unprocessed = df_unprocessed.merge(
        machine_meta[machine_meta["Timepoint"] == "_bl"][
            ["Instrument", "donor_ID"]
        ].rename(columns={"donor_ID": "identifier"}),
        how="left",
        on="identifier",
    )
    df_unprocessed.rename(columns={"Instrument": "FBC_analyser_ID_bl"}, inplace=True)
    log_data_shape(
        STEP_NAME, df_unprocessed, "merge_machine_meta_bl", SHAPE_TRACKER_DIR
    )

    df_unprocessed = df_unprocessed.merge(
        machine_meta[machine_meta["Timepoint"] == "_24m"][
            ["Instrument", "donor_ID"]
        ].rename(columns={"donor_ID": "identifier"}),
        how="left",
        on="identifier",
    )
    df_unprocessed.rename(columns={"Instrument": "FBC_analyser_ID_24m"}, inplace=True)
    log_data_shape(
        STEP_NAME, df_unprocessed, "merge_machine_meta_24m", SHAPE_TRACKER_DIR
    )

    df_unprocessed = df_unprocessed.merge(
        machine_meta[machine_meta["Timepoint"] == "_48m"][
            ["Instrument", "donor_ID"]
        ].rename(columns={"donor_ID": "identifier"}),
        how="left",
        on="identifier",
    )
    df_unprocessed.rename(columns={"Instrument": "FBC_analyser_ID_48m"}, inplace=True)
    log_data_shape(
        STEP_NAME, df_unprocessed, "merge_machine_meta_48m", SHAPE_TRACKER_DIR
    )

    print(
        "Number of duplicate donors in machine-matched file:",
        sum(df_unprocessed.duplicated("identifier")),
    )

    # building our final dataframe piece by piece
    df = pd.DataFrame()

    for feature in multiple_measurements_features:
        for time_point in ["_bl", "_24m", "_48m"]:
            if feature + time_point in df_unprocessed.columns:
                df[feature + time_point] = df_unprocessed[feature + time_point]

    df = df.copy()
    log_data_shape(
        STEP_NAME, df, "construct_main_dataframe_from_unprocessed", SHAPE_TRACKER_DIR
    )

    # # keep only within suggested limits (Vis & Huisman, 2016)
    # df = df[df["HGB_g_dL_bl"] >= 7.0]
    # df = df[(df["WBC_10_9_L_bl"] >= 2.0) & (df["WBC_10_9_L_bl"] <= 40.0)]
    # df = df[df["PLT_F_10_9_L_bl"] >= 50.0]
    # df = df[df["NEUT_10_9_L_bl"] >= 0.5]

    # convert HGB to g/L
    df["HGB_g_L_bl"] = df["HGB_g_dL_bl"] * 10
    df["HGB_g_L_24m"] = df["HGB_g_dL_24m"] * 10
    df["HGB_g_L_48m"] = df["HGB_g_dL_48m"] * 10
    df.drop(columns=["HGB_g_dL_bl", "HGB_g_dL_24m", "HGB_g_dL_48m"], inplace=True)
    log_data_shape(STEP_NAME, df, "convert_HGB_to_g_L", SHAPE_TRACKER_DIR)

    # add subject sex as column
    df["subject_gender"] = df_unprocessed["sexPulse"].astype(str)
    df.loc[df["subject_gender"] == "1", "subject_gender"] = "M"
    df.loc[df["subject_gender"] == "2", "subject_gender"] = "F"
    log_data_shape(STEP_NAME, df, "add_subject_sex", SHAPE_TRACKER_DIR)

    # add subject age as column
    df["FBC_subject_age_bl"] = df_unprocessed["agePulse"]
    df["FBC_subject_age_24m"] = df["FBC_subject_age_bl"] + 2
    df["FBC_subject_age_48m"] = df["FBC_subject_age_bl"] + 4
    log_data_shape(STEP_NAME, df, "add_subject_age", SHAPE_TRACKER_DIR)

    # add subject ethnicity as column
    df["subject_ethnicity"] = df_unprocessed["ethnicPulse"]
    log_data_shape(STEP_NAME, df, "add_subject_ethnicity", SHAPE_TRACKER_DIR)

    # add subject trial arm as column
    df["subject_trial_arm"] = df_unprocessed["interval"]
    print("Number of None trial arms:", df["subject_trial_arm"].isna().sum())
    log_data_shape(STEP_NAME, df, "add_subject_trial_arm", SHAPE_TRACKER_DIR)

    # add subject newDonor as column
    # df["subject_newDonor"] = df_unprocessed["newDonor"].astype(bool)
    df["subject_newDonor"] = df_unprocessed["nDonation_hx2"] == 0
    log_data_shape(STEP_NAME, df, "add_subject_newDonor", SHAPE_TRACKER_DIR)

    # add number of low-Hb deferrals as column
    df["subject_lowHb_deferrals_24m"] = df_unprocessed["nLowHB"]
    df["subject_lowHb_deferrals_48m"] = df_unprocessed["nLowHB_p2"]
    df["subject_lowHb_deferrals_2yprior"] = df_unprocessed["nLowHB_hx2"]
    log_data_shape(STEP_NAME, df, "add_subject_lowHb_deferrals", SHAPE_TRACKER_DIR)

    # add number of donations and consequently iron lost as column
    df_unprocessed["nDonation"] = df_unprocessed["nDonation"].fillna(0)
    df_unprocessed["nUnder"] = df_unprocessed["nUnder"].fillna(0)
    df["subject_nDonations_24m"] = (
        df_unprocessed["nDonation"] + df_unprocessed["nUnder"]
    )
    log_data_shape(STEP_NAME, df, "add_subject_nDonations_24m", SHAPE_TRACKER_DIR)

    df_unprocessed["nDonation_p2"] = df_unprocessed["nDonation_p2"].fillna(0)
    df_unprocessed["nUnder_p2"] = df_unprocessed["nUnder_p2"].fillna(0)
    df["subject_nDonations_48m"] = (
        df_unprocessed["nDonation_p2"] + df_unprocessed["nUnder_p2"]
    )
    log_data_shape(STEP_NAME, df, "add_subject_nDonations_48m", SHAPE_TRACKER_DIR)
    # add subject dropout based on whether there was an attendance date at one timepoint and no date at the next
    df["subject_dropout_24m"] = (~df_unprocessed["attendanceDate"].isna()) & (
        df_unprocessed["attendanceDate_24m"].isna()
    )
    df["subject_dropout_48m"] = (~df_unprocessed["attendanceDate_24m"].isna()) & (
        df_unprocessed["attendanceDate_48m"].isna()
    )
    log_data_shape(STEP_NAME, df, "add_subject_dropout", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "add_subject_iron_loss", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "rename_height_weight_columns", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "rename_iron_supplement_columns", SHAPE_TRACKER_DIR)

    # add diabetic medication as column
    df["subject_diabetic_medication_24m"] = df_unprocessed["med_gluc_24m"]
    df["subject_diabetic_medication_24m"] = df[
        "subject_diabetic_medication_24m"
    ].replace({2: 0, 999: 0})
    log_data_shape(STEP_NAME, df, "add_diabetic_medication", SHAPE_TRACKER_DIR)

    # add bloodgroup as column
    df["subject_bloodgroup"] = df_unprocessed["ABORH"]
    log_data_shape(STEP_NAME, df, "add_bloodgroup", SHAPE_TRACKER_DIR)

    # deal with FBC and appintment times
    def calculate_time_statistics(df, time_column):
        # Drop NaN values
        valid_times = df[time_column].dropna()

        if len(valid_times) == 0:
            return "No valid time values found."

        # Convert time strings to seconds since midnight for calculations
        seconds_since_midnight = []

        for time_str in valid_times:
            try:
                hours, minutes = map(int, time_str.split(":"))
                total_seconds = hours * 3600 + minutes * 60
                seconds_since_midnight.append(total_seconds)
            except (ValueError, AttributeError):
                # Skip invalid time formats
                continue

        if not seconds_since_midnight:
            return "No valid time values could be parsed."

        # Calculate mean time in seconds
        mean_seconds = sum(seconds_since_midnight) / len(seconds_since_midnight)

        # Calculate median time in seconds
        median_seconds = np.median(seconds_since_midnight)

        # Convert back to time format
        mean_time = str(timedelta(seconds=int(mean_seconds)))[:-3]  # Format as HH:MM
        median_time = str(timedelta(seconds=int(median_seconds)))[
            :-3
        ]  # Format as HH:MM

        # For better readability, remove leading zeros in hours
        if mean_time.startswith("0"):
            mean_time = mean_time[1:]
        if median_time.startswith("0"):
            median_time = median_time[1:]

        return {
            "mean_time": mean_time,
            "median_time": median_time,
            "sample_size": len(seconds_since_midnight),
        }

    median_appointment_time = calculate_time_statistics(
        df_unprocessed, "appointmentTime"
    )["median_time"]
    # replace all NaN appointment times with the median
    print("Replacing NaN appointment times with median:", median_appointment_time)
    df_unprocessed.loc[df_unprocessed["appointmentTime"].isna(), "appointmentTime"] = (
        median_appointment_time
    )
    df_unprocessed.loc[
        df_unprocessed["appointmentTime_24m"].isna(), "appointmentTime_24m"
    ] = (median_appointment_time + ":00")
    df_unprocessed.loc[
        df_unprocessed["appointmentTime_48m"].isna(), "appointmentTime_48m"
    ] = (median_appointment_time + ":00")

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
    log_data_shape(STEP_NAME, df, "add_time_columns", SHAPE_TRACKER_DIR)

    df = df.replace([np.inf, -np.inf], np.nan)
    log_data_shape(STEP_NAME, df, "replace_inf_values", SHAPE_TRACKER_DIR)

    df["FBC_sampleage_h_bl"] = (
        df["FBC_datetime_process_bl"] - df["FBC_datetime_ven_bl"]
    ).dt.total_seconds() / (60 * 60)
    df["FBC_sampleage_h_24m"] = (
        df["FBC_datetime_process_24m"] - df["FBC_datetime_ven_24m"]
    ).dt.total_seconds() / (60 * 60)
    df["FBC_sampleage_h_48m"] = (
        df["FBC_datetime_process_48m"] - df["FBC_datetime_ven_48m"]
    ).dt.total_seconds() / (60 * 60)
    log_data_shape(STEP_NAME, df, "add_sample_age", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "add_time_into_study", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "replace_large_t_d_values", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "add_time_into_day", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "add_time_into_year", SHAPE_TRACKER_DIR)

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
    log_data_shape(STEP_NAME, df, "replace_large_tyear_d_values", SHAPE_TRACKER_DIR)

    # add weekday
    df.loc[:, "FBC_weekday_bl"] = df.loc[:, "FBC_datetime_process_bl"].dt.weekday
    df.loc[:, "FBC_weekday_24m"] = df.loc[:, "FBC_datetime_process_24m"].dt.weekday
    df.loc[:, "FBC_weekday_48m"] = df.loc[:, "FBC_datetime_process_48m"].dt.weekday
    log_data_shape(STEP_NAME, df, "add_weekday", SHAPE_TRACKER_DIR)

    # add analyser as column
    df["FBC_analyser_ID_bl"] = df_unprocessed["FBC_analyser_ID_bl"]
    df["FBC_analyser_ID_24m"] = df_unprocessed["FBC_analyser_ID_24m"]
    df["FBC_analyser_ID_48m"] = df_unprocessed["FBC_analyser_ID_48m"]
    log_data_shape(STEP_NAME, df, "add_analyser", SHAPE_TRACKER_DIR)

    # add identifier
    df["subject_ID"] = df_unprocessed["identifier"]
    log_data_shape(STEP_NAME, df, "add_subjectID", SHAPE_TRACKER_DIR)

    # save filtered and cleaned dataframe
    write_crypt(df, f"{out_dir}/data/INTERVAL_queried_export.crypt")

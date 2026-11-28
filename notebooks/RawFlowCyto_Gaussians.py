"""
@year    :   2025
@author  :   Daniel Kreuter
@contact :   dk659@cam.ac.uk
@desc    :   This code was designed by the author and the majority of the file was written without use of an LLM AI tool.
"""

import argparse
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LogNorm
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

from irondeficiency.flow_gating_pipeline import FlowGatingSystem, process_samples

GATE_FOLDER = "/path/to/repo/flow_gates/"
N_JOBS = 64

# from tqdm_joblib import tqdm_joblib

parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset", type=str, default="INTERVAL", help="Dataset to process"
)
args = parser.parse_args()

# %%
if args.dataset == "INTERVAL":
    CSV_DIRECTORY = "/path/to/data/INTERVAL/HAAS_processed"

    sct_folders = [
        "XN-10^11036/SCT",
        "XN-10^11041/SCT",
    ]

elif args.dataset == "STRIDES":
    CSV_DIRECTORY = "/path/to/data/STRIDES/FBC_data/decrypted/STRIDES_SimonDecrypted/STRIDES/"

    sct_folders = [
        "simon_batch1_part1/SCT",
        "simon_batch1_part3/SCT",
        "simon_batch1_part8/SCT",
        "simon_batch1_part2/SCT",
        "simon_batch1_part5/SCT",
        "simon_batch2/SCT",
    ]
elif args.dataset == "STRIDES36":
    CSV_DIRECTORY = "/path/to/data/STRIDES/FBC_data/processed_decrypted/transformed_to_INTERVAL36/"

    sct_folders = [
        "SCT",
    ]

else:
    raise ValueError("Unknown dataset, must be STRIDES or INTERVAL")

# %%
# get all file names in the sct_folders starting with RET or PLT
ret_files = []
for sct_folder in sct_folders:
    ret_files += [
        os.path.join(CSV_DIRECTORY, sct_folder, f)
        for f in os.listdir(os.path.join(CSV_DIRECTORY, sct_folder))
        if f.startswith("RET")
    ]

pltf_files = []
for sct_folder in sct_folders:
    pltf_files += [
        os.path.join(CSV_DIRECTORY, sct_folder, f)
        for f in os.listdir(os.path.join(CSV_DIRECTORY, sct_folder))
        if f.startswith("PLT")
    ]

wnr_files = []
for sct_folder in sct_folders:
    wnr_files += [
        os.path.join(CSV_DIRECTORY, sct_folder, f)
        for f in os.listdir(os.path.join(CSV_DIRECTORY, sct_folder))
        if f.startswith("WNR")
    ]

wdf_files = []
for sct_folder in sct_folders:
    wdf_files += [
        os.path.join(CSV_DIRECTORY, sct_folder, f)
        for f in os.listdir(os.path.join(CSV_DIRECTORY, sct_folder))
        if f.startswith("WDF")
    ]

# %%
# delete all files that end in ").csv"
ret_files = [f for f in ret_files if not f.endswith(").csv")]
pltf_files = [f for f in pltf_files if not f.endswith(").csv")]
wnr_files = [f for f in wnr_files if not f.endswith(").csv")]
wdf_files = [f for f in wdf_files if not f.endswith(").csv")]

print(f"Found {len(ret_files)} RET files")
print(f"Found {len(pltf_files)} PLT-F files")
print(f"Found {len(wnr_files)} WNR files")
print(f"Found {len(wdf_files)} WDF files")


def parse_fc_filename(filename):
    """
    Parse flow cytometry filenames to extract channel name, analyser ID,
    datetime, and sample number.

    Expected format:
    channelname_[analyserID][numbers][yearmonthday_hourminutesecond][samplenumber].116.csv

    Example:
    PLTF_[XN-10^11036][00-11_8][20130304_093212][           QC-30141101].116.csv

    Args:
        filename (str): The filename to parse

    Returns:
        dict: Dictionary containing the extracted components:
            - channel_name: Name of the channel
            - analyser_id: ID of the analyser
            - datetime: Datetime object of the sample
            - sample_number: Sample number/identifier

    Raises:
        ValueError: If the filename doesn't match the expected pattern
    """
    # Pattern to match the filename components
    pattern = r"""
        ^                           # Start of string
        ([A-Z]+)                   # Channel name (uppercase letters)
        _\[                        # Underscore and opening bracket
        ([^\]]+)                   # Analyser ID (anything until closing bracket)
        \]                         # Closing bracket
        \[[^\]]+\]                 # Skip the middle bracketed section
        \[                         # Opening bracket for datetime
        (\d{8}_\d{6})             # DateTime (YYYYMMDD_HHMMSS)
        \]                         # Closing bracket
        \[\s*([^\]]+)\]           # Sample number (allowing for spaces)
        \.116                      # The .116 part
        (?:_transformed)?          # Optional _transformed suffix
        \.csv$                     # File extension
    """

    match = re.match(pattern, filename, re.VERBOSE)

    if not match:
        raise ValueError(f"Filename '{filename}' does not match expected pattern")

    channel_name, analyser_id, dt_str, sample_number = match.groups()

    # Convert datetime string to datetime object
    dt = datetime.strptime(dt_str, "%Y%m%d_%H%M%S")

    # Strip any leading/trailing whitespace from sample number
    sample_number = sample_number.strip()

    return {
        "channel_name": channel_name,
        "analyser_id": analyser_id,
        "datetime": dt,
        "sample_number": sample_number,
    }


# %% [markdown]
# ## Main Script


def process_sysmex_sample(channel_name, filepath, gatingpath):
    fs = FlowGatingSystem()
    # Process a single sample using the saved gates
    results = process_samples(fs, [filepath], gatingpath)
    sample_name = os.path.basename(filepath)[:-8]
    channels = fs.column_names

    output = {}
    for gate_name, params in results[sample_name]["gaussian_params"].items():
        string_start = f"{channel_name}_{gate_name}"
        for i, mean_entry in enumerate(params["mean"]):
            output[string_start + f"_mean_{channels[i]}"] = mean_entry
        for i in range(len(params["mean"])):
            for j in range(len(params["mean"])):
                if j >= i:
                    output[string_start + f"_cov_{channels[i]}_{channels[j]}"] = params[
                        "covariance"
                    ][i][j]

    return output


# # %%
# def load_ret_fit_gaussians(filepath):
#     df = pd.read_csv(filepath)
#     X = df[["SFL", "FSC"]].values
#     if len(X) < 2:
#         return {
#             "RET_PLT_mean_X": np.nan,
#             "RET_PLT_mean_Y": np.nan,
#             "RET_PLT_cov_XX": np.nan,
#             "RET_PLT_cov_XY": np.nan,
#             "RET_PLT_cov_YX": np.nan,
#             "RET_PLT_cov_YY": np.nan,
#             "RET_RBC_mean_X": np.nan,
#             "RET_RBC_mean_Y": np.nan,
#             "RET_RBC_cov_XX": np.nan,
#             "RET_RBC_cov_XY": np.nan,
#             "RET_RBC_cov_YX": np.nan,
#             "RET_RBC_cov_YY": np.nan,
#             "RET_RET_mean_X": np.nan,
#             "RET_RET_mean_Y": np.nan,
#             "RET_RET_cov_XX": np.nan,
#             "RET_RET_cov_XY": np.nan,
#             "RET_RET_cov_YX": np.nan,
#             "RET_RET_cov_YY": np.nan,
#         }
#     X = X[(X[:, 0] != 255) & (X[:, 1] != 255), :]
#     X = X / 255
#     gm = GaussianMixture(
#         n_components=3, means_init=[[0.15, 0.1], [0.05, 0.7], [0.25, 0.7]]
#     ).fit(X)
#     RET_result = {
#         "RET_PLT_mean_X": gm.means_[0, 0],
#         "RET_PLT_mean_Y": gm.means_[0, 1],
#         "RET_PLT_cov_XX": gm.covariances_[0, 0, 0],
#         "RET_PLT_cov_XY": gm.covariances_[0, 0, 1],
#         "RET_PLT_cov_YX": gm.covariances_[0, 1, 0],
#         "RET_PLT_cov_YY": gm.covariances_[0, 1, 1],
#         "RET_RBC_mean_X": gm.means_[1, 0],
#         "RET_RBC_mean_Y": gm.means_[1, 1],
#         "RET_RBC_cov_XX": gm.covariances_[1, 0, 0],
#         "RET_RBC_cov_XY": gm.covariances_[1, 0, 1],
#         "RET_RBC_cov_YX": gm.covariances_[1, 1, 0],
#         "RET_RBC_cov_YY": gm.covariances_[1, 1, 1],
#         "RET_RET_mean_X": gm.means_[2, 0],
#         "RET_RET_mean_Y": gm.means_[2, 1],
#         "RET_RET_cov_XX": gm.covariances_[2, 0, 0],
#         "RET_RET_cov_XY": gm.covariances_[2, 0, 1],
#         "RET_RET_cov_YX": gm.covariances_[2, 1, 0],
#         "RET_RET_cov_YY": gm.covariances_[2, 1, 1],
#     }
#     return RET_result


# def load_pltf_fit_gaussians(filepath):
#     df = pd.read_csv(filepath)
#     X = df[["SFL", "FSC", "SSC"]].values
#     if len(X) < 2:
#         return {
#             "PLTF_PLT_mean_X": np.nan,
#             "PLTF_PLT_mean_Y": np.nan,
#             "PLTF_PLT_mean_Z": np.nan,
#             "PLTF_PLT_cov_XX": np.nan,
#             "PLTF_PLT_cov_XY": np.nan,
#             "PLTF_PLT_cov_XZ": np.nan,
#             "PLTF_PLT_cov_YX": np.nan,
#             "PLTF_PLT_cov_YY": np.nan,
#             "PLTF_PLT_cov_YZ": np.nan,
#             "PLTF_PLT_cov_ZX": np.nan,
#             "PLTF_PLT_cov_ZY": np.nan,
#             "PLTF_PLT_cov_ZZ": np.nan,
#             "PLTF_RBC_mean_X": np.nan,
#             "PLTF_RBC_mean_Y": np.nan,
#             "PLTF_RBC_mean_Z": np.nan,
#             "PLTF_RBC_cov_XX": np.nan,
#             "PLTF_RBC_cov_XY": np.nan,
#             "PLTF_RBC_cov_XZ": np.nan,
#             "PLTF_RBC_cov_YX": np.nan,
#             "PLTF_RBC_cov_YY": np.nan,
#             "PLTF_RBC_cov_YZ": np.nan,
#             "PLTF_RBC_cov_ZX": np.nan,
#             "PLTF_RBC_cov_ZY": np.nan,
#             "PLTF_RBC_cov_ZZ": np.nan,
#             "PLTF_WBC_mean_X": np.nan,
#             "PLTF_WBC_mean_Y": np.nan,
#             "PLTF_WBC_mean_Z": np.nan,
#             "PLTF_WBC_cov_XX": np.nan,
#             "PLTF_WBC_cov_XY": np.nan,
#             "PLTF_WBC_cov_XZ": np.nan,
#             "PLTF_WBC_cov_YX": np.nan,
#             "PLTF_WBC_cov_YY": np.nan,
#             "PLTF_WBC_cov_YZ": np.nan,
#             "PLTF_WBC_cov_ZX": np.nan,
#             "PLTF_WBC_cov_ZY": np.nan,
#             "PLTF_WBC_cov_ZZ": np.nan,
#         }
#     X = X[(X[:, 0] != 255) & (X[:, 1] != 255) & (X[:, 2] != 255), :]
#     X = X / 255
#     gm = GaussianMixture(
#         n_components=3, means_init=[[0.3, 0.2, 0.5], [0.3, 0.9, 0.5], [1.0, 1.0, 0.5]]
#     ).fit(X)
#     PLTF_result = {
#         "PLTF_PLT_mean_X": gm.means_[0, 0],
#         "PLTF_PLT_mean_Y": gm.means_[0, 1],
#         "PLTF_PLT_mean_Z": gm.means_[0, 2],
#         "PLTF_PLT_cov_XX": gm.covariances_[0, 0, 0],
#         "PLTF_PLT_cov_XY": gm.covariances_[0, 0, 1],
#         "PLTF_PLT_cov_XZ": gm.covariances_[0, 0, 2],
#         "PLTF_PLT_cov_YX": gm.covariances_[0, 1, 0],
#         "PLTF_PLT_cov_YY": gm.covariances_[0, 1, 1],
#         "PLTF_PLT_cov_YZ": gm.covariances_[0, 1, 2],
#         "PLTF_PLT_cov_ZX": gm.covariances_[0, 2, 0],
#         "PLTF_PLT_cov_ZY": gm.covariances_[0, 2, 1],
#         "PLTF_PLT_cov_ZZ": gm.covariances_[0, 2, 2],
#         "PLTF_RBC_mean_X": gm.means_[1, 0],
#         "PLTF_RBC_mean_Y": gm.means_[1, 1],
#         "PLTF_RBC_mean_Z": gm.means_[1, 2],
#         "PLTF_RBC_cov_XX": gm.covariances_[1, 0, 0],
#         "PLTF_RBC_cov_XY": gm.covariances_[1, 0, 1],
#         "PLTF_RBC_cov_XZ": gm.covariances_[1, 0, 2],
#         "PLTF_RBC_cov_YX": gm.covariances_[1, 1, 0],
#         "PLTF_RBC_cov_YY": gm.covariances_[1, 1, 1],
#         "PLTF_RBC_cov_YZ": gm.covariances_[1, 1, 2],
#         "PLTF_RBC_cov_ZX": gm.covariances_[1, 2, 0],
#         "PLTF_RBC_cov_ZY": gm.covariances_[1, 2, 1],
#         "PLTF_RBC_cov_ZZ": gm.covariances_[1, 2, 2],
#         "PLTF_WBC_mean_X": gm.means_[2, 0],
#         "PLTF_WBC_mean_Y": gm.means_[2, 1],
#         "PLTF_WBC_mean_Z": gm.means_[2, 2],
#         "PLTF_WBC_cov_XX": gm.covariances_[2, 0, 0],
#         "PLTF_WBC_cov_XY": gm.covariances_[2, 0, 1],
#         "PLTF_WBC_cov_XZ": gm.covariances_[2, 0, 2],
#         "PLTF_WBC_cov_YX": gm.covariances_[2, 1, 0],
#         "PLTF_WBC_cov_YY": gm.covariances_[2, 1, 1],
#         "PLTF_WBC_cov_YZ": gm.covariances_[2, 1, 2],
#         "PLTF_WBC_cov_ZX": gm.covariances_[2, 2, 0],
#         "PLTF_WBC_cov_ZY": gm.covariances_[2, 2, 1],
#         "PLTF_WBC_cov_ZZ": gm.covariances_[2, 2, 2],
#     }
#     return PLTF_result


# %%
# go through all ret_files and make a dataframe with sample number and the results of the Gaussian Mixture model
def get_ret_result_entry(ret_file):
    parsed_file = parse_fc_filename(os.path.basename(ret_file))
    sample_number = parsed_file["sample_number"]
    # print(sample_number)
    if not (
        sample_number.startswith("INT")
        | sample_number.startswith("G=")
        | sample_number.startswith("=G")
    ):
        return None
    datetime = parsed_file["datetime"]
    try:
        ret_result = process_sysmex_sample(
            channel_name="RET",
            filepath=ret_file,
            gatingpath=GATE_FOLDER + "RET_gates.pkl",
        )
        ret_result["Sample No."] = sample_number
        ret_result["ana_datetime"] = datetime
        return ret_result
    except Exception as e:
        print(f"Error processing {ret_file}: {e}")
        return None


# with tqdm_joblib(desc="Loading RET files", total=len(ret_files)) as progress_bar:
ret_results = Parallel(n_jobs=N_JOBS)(
    delayed(get_ret_result_entry)(f) for f in tqdm(ret_files)
)

# drop None values from ret_results
ret_results = [r for r in ret_results if r is not None]

ret_results_df = pd.DataFrame(ret_results)
ret_results_df["ana_datetime"] = pd.to_datetime(
    ret_results_df["ana_datetime"],
    #   format="%Y%m%d_%H%M%S",
)


def get_pltf_result_entry(pltf_file):
    parsed_file = parse_fc_filename(os.path.basename(pltf_file))
    sample_number = parsed_file["sample_number"]
    # print(sample_number)
    if not (
        sample_number.startswith("INT")
        | sample_number.startswith("G=")
        | sample_number.startswith("=G")
    ):
        return None
    datetime = parsed_file["datetime"]
    try:
        pltf_result = process_sysmex_sample(
            channel_name="PLTF",
            filepath=pltf_file,
            gatingpath=GATE_FOLDER + "PLTF_gates.pkl",
        )
        pltf_result["Sample No."] = sample_number
        pltf_result["ana_datetime"] = datetime
        return pltf_result
    except Exception as e:
        print(f"Error processing {pltf_file}: {e}")
        return None


pltf_results = Parallel(n_jobs=N_JOBS)(
    delayed(get_pltf_result_entry)(f) for f in tqdm(pltf_files)
)

# drop None values
pltf_results = [r for r in pltf_results if r is not None]

pltf_results_df = pd.DataFrame(pltf_results)
pltf_results_df["ana_datetime"] = pd.to_datetime(
    pltf_results_df["ana_datetime"],
    #   format="%Y%m%d_%H%M%S",
)


def get_wnr_result_entry(wnr_file):
    parsed_file = parse_fc_filename(os.path.basename(wnr_file))
    sample_number = parsed_file["sample_number"]
    # print(sample_number)
    if not (
        sample_number.startswith("INT")
        | sample_number.startswith("G=")
        | sample_number.startswith("=G")
    ):
        return None
    datetime = parsed_file["datetime"]
    try:
        wnr_result = process_sysmex_sample(
            channel_name="WNR",
            filepath=wnr_file,
            gatingpath=GATE_FOLDER + "WNR_gates.pkl",
        )
        wnr_result["Sample No."] = sample_number
        wnr_result["ana_datetime"] = datetime
        return wnr_result
    except Exception as e:
        print(f"Error processing {wnr_file}: {e}")
        return None


wnr_results = Parallel(n_jobs=N_JOBS)(
    delayed(get_wnr_result_entry)(f) for f in tqdm(wnr_files)
)
# drop None values
wnr_results = [r for r in wnr_results if r is not None]
wnr_results_df = pd.DataFrame(wnr_results)
wnr_results_df["ana_datetime"] = pd.to_datetime(
    wnr_results_df["ana_datetime"],
    #   format="%Y%m%d_%H%M%S",
)


def get_wdf_result_entry(wdf_file):
    parsed_file = parse_fc_filename(os.path.basename(wdf_file))
    sample_number = parsed_file["sample_number"]
    # print(sample_number)
    if not (
        sample_number.startswith("INT")
        | sample_number.startswith("G=")
        | sample_number.startswith("=G")
    ):
        return None
    datetime = parsed_file["datetime"]
    try:
        wdf_result = process_sysmex_sample(
            channel_name="WDF",
            filepath=wdf_file,
            gatingpath=GATE_FOLDER + "WDF_gates.pkl",
        )
        wdf_result["Sample No."] = sample_number
        wdf_result["ana_datetime"] = datetime
        return wdf_result
    except Exception as e:
        print(f"Error processing {wdf_file}: {e}")
        return None


wdf_results = Parallel(n_jobs=N_JOBS)(
    delayed(get_wdf_result_entry)(f) for f in tqdm(wdf_files)
)
# drop None values
wdf_results = [r for r in wdf_results if r is not None]
wdf_results_df = pd.DataFrame(wdf_results)
wdf_results_df["ana_datetime"] = pd.to_datetime(
    wdf_results_df["ana_datetime"],
    #   format="%Y%m%d_%H%M%S",
)


# %%
# join the dataframes based on sample number and ana_datetime
results_df = pd.merge(
    ret_results_df,
    pltf_results_df,
    on=["Sample No.", "ana_datetime"],
    how="outer",
    suffixes=("_RET", "_PLTF"),
)
results_df = pd.merge(
    results_df,
    wnr_results_df,
    on=["Sample No.", "ana_datetime"],
    how="outer",
    suffixes=("", "_WNR"),
)
results_df = pd.merge(
    results_df,
    wdf_results_df,
    on=["Sample No.", "ana_datetime"],
    how="outer",
    suffixes=("", "_WDF"),
)

# %%
results_df.to_csv(
    f"/path/to/outputs/{args.dataset}_raw_flowcyto.csv",
    index=False,
)

# %%

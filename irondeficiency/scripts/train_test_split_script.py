import subprocess
import sys

print("Running: Make train test split for ferritin 15 experiments (without PGS)")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--use_agesex",
        "--use_analyser_ID",
        "--use_newdonor_status",
        "--sample_nos",
        "/path/to/outputs/data/dataset_split.json",
    ]
)

print("Running: Make train test split for ferritin 15 with current screening experiments (with PGS)")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--use_agesex",
        "--use_analyser_ID",
        "--use_newdonor_status",
        "--use_pgs",
        "--features",
        "current_screening_alltimepoints",
        "--sample_nos",
        "/path/to/outputs/data/dataset_split.json",
    ]
)

print("Running: Make train test split for deferral experiments (24 months)")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--target",
        "deferral_24m",
        "--features",
        "standard_FBC_trialarm_deferral",
        "HD_FBC_trialarm_deferral",
        "HD_FBC_ferritin_trialarm_deferral",
        "--use_agesex",
    ]
)

print("Running: Make train test split for ferritin 15 experiments (with PGS)")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--use_agesex",
        "--use_pgs",
        "--use_analyser_ID",
    ]
)

print(
    "Running: Make train test split for ferritin 15 experiments without blood features"
)
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--use_agesex",
        "--use_heightweight",
        "--use_pgs",
        "--features",
        "non_blood",
    ]
)

print("Running: Make train test split for hb deferral classification")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--target",
        "hb_underdonorthreshold",
        "--features",
        "HD_FBC_bl",
        "HD_FBC_bl_24m",
        "HD_FBC_bl_ferritin_trialarm",
        "HD_FBC_bl_24m_ferritin_trialarm",
        "--use_agesex",
    ]
)

print("Running: Make train test split for sex classification")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--target",
        "sex",
        "--features",
        "HD_FBC_bl",
        "HD_FBC_alltimepoints",
        "HD_FBC_uncorr_alltimepoints",
    ]
)

print("Running: Make train test split for ABO classification")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--target",
        "bloodtype_O",
        "--features",
        "HD_FBC_bl",
        "HD_FBC_alltimepoints",
        "HD_FBC_uncorr_alltimepoints",
    ]
)

print("Running: Make train test split for RhD classification")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--target",
        "rhd_positive",
        "--features",
        "HD_FBC_bl",
        "HD_FBC_alltimepoints",
        "HD_FBC_uncorr_alltimepoints",
    ]
)

print("Running: Make train test split for gold standard at baseline")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--use_agesex",
        "--use_analyser_ID",
        "--use_heightweight",
        "--target",
        "gs_bl",
        "--features",
        "HD_FBC_bl",
    ]
)

print("Running: Make train test split for gold standard at 24 months")
subprocess.run(
    [
        sys.executable,
        "-m",
        "irondeficiency.scripts.train_test_split",
        "--use_agesex",
        "--use_analyser_ID",
        "--use_heightweight",
        "--target",
        "gs_24m",
        "--features",
        "HD_FBC_24m",
    ]
)
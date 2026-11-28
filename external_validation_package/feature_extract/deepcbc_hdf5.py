"""
Wrapper around ``raw_data_preparation.preprocess_data.main`` used to
build the per-sample HDF5 files consumed by the DeepCBC VAE.

The raw data is expected to follow the INTERVAL HAAS_processed layout
(``<root>/SCT/*.116.csv`` plus ``<root>/OutputData*.csv``) or the older
layout with one analyser subdirectory per XN-10 instrument
(``<root>/XN-10^<id>/SCT/*.csv`` and ``<root>/XN-10^<id>/OutputData.csv``).
This module detects which layout is present and routes
``raw_data_preparation`` accordingly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd


DEFAULT_ENABLED_CHANNELS = ["WNR", "WDF"]


def folder_names_from_merged_metadata(metadata_df: pd.DataFrame) -> set[str] | None:
    """Return SCT folder keys ``YYYYMMDD_HHMMSS_<Sample No.>`` used by raw_data_preparation.

    These must match ``group_files_by_folder`` naming so HDF5 paths align with
    ``merged_df`` (OutputData-aligned ``analyser_datetime`` + ``Sample No.``).
    Returns ``None`` if timestamps cannot be resolved (full SCT scan is used).
    """
    df = metadata_df.copy()
    if "analyser_datetime" in df.columns:
        adt = pd.to_datetime(df["analyser_datetime"], errors="coerce")
    elif "Date" in df.columns and "Time" in df.columns:
        combined = (
            df["Date"].astype(str).str.replace("/", "-", regex=False)
            + " "
            + df["Time"].astype(str)
        )
        adt = pd.to_datetime(combined, errors="coerce")
    else:
        return None
    ndt = adt.dt.strftime("%Y%m%d_%H%M%S")
    valid = adt.notna()
    if not valid.any():
        return None
    keys = ndt[valid].astype(str) + "_" + df.loc[valid, "Sample No."].astype(str)
    return set(keys.tolist())


def _detect_input_paths(dataset_root: Path) -> list[Path]:
    """Return the list of subdirectories to feed into raw_data_preparation.

    The upstream tool expects each ``input_path`` to contain an ``SCT``
    subdirectory plus at least one OutputData CSV. We support the two
    known INTERVAL layouts.
    """
    if (dataset_root / "SCT").is_dir():
        return [dataset_root]
    analyser_dirs = sorted(
        p for p in dataset_root.iterdir()
        if p.is_dir() and (p / "SCT").is_dir()
    )
    if not analyser_dirs:
        raise FileNotFoundError(
            f"No SCT directory found under {dataset_root} "
            f"(checked {dataset_root}/SCT and {dataset_root}/*/SCT)."
        )
    return analyser_dirs


def _detect_output_data_filenames(input_paths: list[Path]) -> list[str]:
    """Return the OutputData CSV file names present in the first input path.

    ``raw_data_preparation.preprocess_data`` scans each input path for the
    filenames configured in ``output_data_filenames``. The INTERVAL full
    processed dump uses names like ``OutputData_INTERVAL_20260407_113236.csv``
    while the per-analyser layout uses plain ``OutputData.csv``.
    """
    seen: list[str] = []
    for p in input_paths:
        for candidate in sorted(p.glob("OutputData*.csv")):
            name = candidate.name
            if name not in seen:
                seen.append(name)
    return seen or ["OutputData.csv"]


def build_deepcbc_hdf5(
    dataset_root: Path,
    hdf5_out_dir: Path,
    enabled_channels: list[str] | None = None,
    num_workers: int = 0,
    save_dtype: str = "float32",
    logger: logging.Logger | None = None,
    metadata_df: pd.DataFrame | None = None,
) -> Path:
    """Build per-sample HDF5 files from raw Sysmex SCT + OutputData CSVs.

    Parameters
    ----------
    dataset_root : Path
        Root directory of the HAAS_processed dump.
    hdf5_out_dir : Path
        Destination for the ``YYYY/MM/DD/<folder>/data.h5`` tree.
    enabled_channels : list of str, optional
        Which 2D channel families to extract from SCT files. Defaults to
        ``["WNR", "WDF"]`` — the external deployment sites only have these
        two channels, and the fine-tuned DeepCBC checkpoint zeros RET /
        PLT-F internally.
    num_workers : int
        Passed through to ``raw_data_preparation``. A value of ``0`` lets
        it pick a sensible default based on the host CPU count.
    save_dtype : {"float16", "float32"}
        HDF5 storage dtype for the 2D histograms.
    logger : logging.Logger, optional
    metadata_df : pandas.DataFrame, optional
        Merged feature table with ``Sample No.`` and ``analyser_datetime`` (or
        ``Date``/``Time``). When provided, SCT folders are filtered to these
        keys so builds scale with cohort size (e.g. 50-row smoke tests) instead
        of scanning the entire ``dataset_root``.

    Returns
    -------
    Path
        The ``hdf5_out_dir`` path (created if needed).
    """
    dataset_root = Path(dataset_root)
    hdf5_out_dir = Path(hdf5_out_dir)
    hdf5_out_dir.mkdir(parents=True, exist_ok=True)

    if enabled_channels is None:
        enabled_channels = list(DEFAULT_ENABLED_CHANNELS)

    input_paths = _detect_input_paths(dataset_root)
    output_data_filenames = _detect_output_data_filenames(input_paths)

    allowlist: list[str] | None = None
    if metadata_df is not None:
        keys = folder_names_from_merged_metadata(metadata_df)
        if keys:
            allowlist = sorted(keys)
            if logger:
                logger.info(
                    "Restricting HDF5 preprocessing to %d folder name(s) from metadata",
                    len(allowlist),
                )
        elif logger:
            logger.warning(
                "Could not derive folder keys from metadata (missing analyser_datetime / "
                "Date+Time); preprocessing will scan all SCT folders under the dataset root."
            )

    if logger:
        logger.info(
            "DeepCBC HDF5 build: %d input path(s), channels=%s, output=%s",
            len(input_paths), enabled_channels, hdf5_out_dir,
        )
        logger.info("  OutputData files: %s", output_data_filenames)

    # Ensure the vendored package is importable; we add vendor/ to sys.path
    # lazily so this module is cheap to import.
    import sys
    pkg_root = Path(__file__).resolve().parent.parent
    vendor_dir = pkg_root / "vendor"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    from raw_data_preparation.preprocess_data import main as rdp_main

    overrides = {
        "input_paths": [str(p) for p in input_paths],
        "output_dir": str(hdf5_out_dir),
        "SCT_subdir": "SCT",
        "output_data_filenames": output_data_filenames,
        "enabled_channels": enabled_channels,
        "num_workers": num_workers,
        "skip_processed": True,
        "save_dtype": save_dtype,
        "require_all_channels": False,
        "include_fscw_histogram": True,
    }
    if allowlist is not None:
        overrides["folder_name_allowlist"] = allowlist
    rdp_main(overrides=overrides)
    return hdf5_out_dir

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from external_validation_package.impedance_autoencoder import generate_embeddings, load_model

_READCHUNK = 200_000
# Number of RBC_RAW_* channels the impedance autoencoder expects (RBC_RAW_000..127).
_RBC_RAW_LEN = 128
# Fallback normalisation factor used by raw_data_preparation to scale RBC_RAW
# values before storing the ``rbc_raw`` dataset in the DeepCBC HDF5 files. The
# authoritative value is read from the vendored params.yaml; this is only used
# if that file cannot be read.
_DEFAULT_NORM_FACTOR_RBC_RAW = 4500.0
_logger = logging.getLogger(__name__)


def _read_output_data_file(path: Path, sample_nos: set[str] | None) -> pd.DataFrame:
    read_kw = dict(encoding="ISO-8859-1", low_memory=False)
    if sample_nos is not None:
        sample_nos = {str(s) for s in sample_nos}
        chunks = []
        matched_rows = 0
        chunk_count = 0
        for chunk in pd.read_csv(path, chunksize=_READCHUNK, **read_kw):
            chunk_count += 1
            s = chunk["Sample No."].astype(str)
            m = s.isin(sample_nos)
            sub = chunk.loc[m]
            if len(sub):
                chunks.append(sub)
                matched_rows += len(sub)
            if chunk_count % 10 == 0:
                _logger.info(
                    "Impedance read progress for %s: %d chunks processed, %d matched rows so far",
                    path.name,
                    chunk_count,
                    matched_rows,
                )
        _logger.info(
            "Completed impedance read for %s: %d chunks, %d matched rows",
            path.name,
            chunk_count,
            matched_rows,
        )
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, axis=0)
    return pd.read_csv(path, **read_kw)


def load_output_data(
    dataset_root: Path, sample_nos: set[str] | None = None
) -> pd.DataFrame:
    t0 = time.perf_counter()
    candidate_files = [
        dataset_root / "XN-10^11036" / "OutputData.csv",
        dataset_root / "XN-10^11041" / "OutputData.csv",
    ]
    # Also support "full_processed" style: OutputData_INTERVAL_*.csv in root.
    candidate_files.extend(sorted(dataset_root.glob("OutputData*.csv")))
    existing = [f for f in candidate_files if f.exists()]
    if not existing:
        raise FileNotFoundError("Could not find INTERVAL-style OutputData.csv files")
    _logger.info("Loading impedance source rows from %d OutputData files", len(existing))
    _logger.debug("Impedance OutputData files: %s", [str(f) for f in existing])
    dfs = [_read_output_data_file(f, sample_nos) for f in existing]
    dfs = [d for d in dfs if len(d)]
    if not dfs:
        raise ValueError(
            "No OutputData rows matched metadata sample numbers (check Sample No. alignment)."
        )
    df = pd.concat(dfs, axis=0).drop_duplicates().reset_index(drop=True)
    if sample_nos is not None:
        sample_nos = {str(s) for s in sample_nos}
        df = df[df["Sample No."].astype(str).isin(sample_nos)].copy()
    if "AnalyzeDate" in df.columns and "AnalyzeTime" in df.columns:
        df["ana_datetime"] = pd.to_datetime(
            df["AnalyzeDate"] + " " + df["AnalyzeTime"],
            format="%Y/%m/%d %H:%M:%S",
            errors="coerce",
        )
    _logger.info("Loaded and filtered impedance source rows in %.1fs", time.perf_counter() - t0)
    return df


def _embed_and_dedupe(df: pd.DataFrame, artifact_dir: Path) -> pd.DataFrame:
    """Run the impedance autoencoder on RBC_RAW columns and dedupe per sample.

    Shared tail for both impedance entry points. ``df`` must carry the
    ``RBC_RAW_000..127`` columns plus ``Sample No.`` and ``ana_datetime``.
    """
    model = load_model(artifact_dir / "impedence_embedding_model.pt")
    _logger.info("Loaded impedance embedding model from %s", artifact_dir)
    with open(artifact_dir / "impedance_train_max.json", "r", encoding="utf-8") as f:
        train_max = json.load(f)["train_max"]
    emb = generate_embeddings(df, model, train_max)
    _logger.info("Generated impedance embeddings with shape (%d, %d)", emb.shape[0], emb.shape[1])
    out = pd.concat([df[["Sample No.", "ana_datetime"]].reset_index(drop=True), emb], axis=1)
    out = out.sort_values("ana_datetime").drop_duplicates(subset="Sample No.", keep="last")
    _logger.info("Impedance features after dedupe: %d unique samples", len(out))
    return out.reset_index(drop=True)


def generate_impedance_features(
    dataset_root: Path,
    artifact_dir: Path,
    sample_nos: set[str] | None = None,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    _logger.info("Starting impedance feature generation")
    df = load_output_data(dataset_root, sample_nos=sample_nos)
    _logger.info("Loaded impedance rows: %d", len(df))
    out = _embed_and_dedupe(df, artifact_dir)
    _logger.info("Impedance feature generation completed in %.1fs", time.perf_counter() - t0)
    return out


def _parse_hdf5_folder_name(name: str) -> tuple[datetime, str] | None:
    """Parse a DeepCBC HDF5 sample folder name into ``(datetime, Sample No.)``.

    Folder names follow ``YYYYMMDD_HHMMSS_<Sample No.>`` (see
    ``vendor/deepcbc/data/preprocessing/h5_handling.py:get_folder_path``). The
    sample number may itself contain underscores, so only the leading 15-char
    timestamp is split off. Returns ``None`` for names that do not match.
    """
    if len(name) < 17 or name[8] != "_" or name[15] != "_":
        return None
    dt_str, sample_no = name[:15], name[16:]
    if not sample_no:
        return None
    try:
        dt = datetime.strptime(dt_str, "%Y%m%d_%H%M%S")
    except ValueError:
        return None
    return dt, sample_no


def _load_norm_factor_rbc_raw() -> float:
    """Read ``norm_factor_rbc_raw`` from the vendored raw_data_preparation params.

    This is the factor raw_data_preparation divided RBC_RAW by before writing the
    ``rbc_raw`` dataset, so it must be applied in reverse to recover the
    autoencoder input. Falls back to the documented default if unreadable.
    """
    params_path = (
        Path(__file__).resolve().parents[1]
        / "vendor"
        / "raw_data_preparation"
        / "params.yaml"
    )
    try:
        import yaml

        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        return float(params["normalization"]["norm_factor_rbc_raw"])
    except Exception as exc:  # pragma: no cover - defensive fallback
        _logger.warning(
            "Could not read norm_factor_rbc_raw from %s (%s); using default %s",
            params_path, exc, _DEFAULT_NORM_FACTOR_RBC_RAW,
        )
        return _DEFAULT_NORM_FACTOR_RBC_RAW


def load_output_data_from_hdf5(
    hdf5_dir: Path,
    sample_nos: set[str] | None = None,
    norm_factor: float | None = None,
) -> pd.DataFrame:
    """Recover an OutputData-style RBC_RAW table from a pre-built DeepCBC HDF5 tree.

    The DeepCBC HDF5 files store a top-level ``rbc_raw`` dataset equal to the
    128 ``RBC_RAW_*`` values divided by ``norm_factor`` (float16). Multiplying
    back by ``norm_factor`` recovers the autoencoder input. The folder name
    supplies ``ana_datetime`` and ``Sample No.``.

    Parameters
    ----------
    hdf5_dir
        Root of the ``YYYY/MM/DD/<ts>_<sample>/data.h5`` tree.
    sample_nos
        If given, only folders whose trailing sample number is in this set are read.
    norm_factor
        RBC_RAW normalisation factor used when the HDF5 was built. Defaults to the
        value in the vendored ``raw_data_preparation/params.yaml``.

    Returns
    -------
    pd.DataFrame
        Columns ``RBC_RAW_000..127`` plus ``Sample No.`` and ``ana_datetime``.
    """
    t0 = time.perf_counter()
    hdf5_dir = Path(hdf5_dir)
    if not hdf5_dir.exists():
        raise FileNotFoundError(f"DeepCBC HDF5 directory not found: {hdf5_dir}")
    if norm_factor is None:
        norm_factor = _load_norm_factor_rbc_raw()
    _logger.info(
        "Recovering RBC_RAW impedance from HDF5 tree %s (norm_factor=%s)",
        hdf5_dir, norm_factor,
    )
    if sample_nos is not None:
        sample_nos = {str(s) for s in sample_nos}

    # Imported here rather than at module scope: h5py is only needed for the
    # DeepCBC HDF5 route, and sites (and reviewers) running the XGBoost models
    # from OutputData alone should not have to install it.
    import h5py

    rbc_cols = [f"RBC_RAW_{i:03d}" for i in range(_RBC_RAW_LEN)]
    rows: list[dict] = []
    n_matched = n_missing_rbc = n_bad_len = n_read_err = 0
    for h5_path in hdf5_dir.rglob("data.h5"):
        parsed = _parse_hdf5_folder_name(h5_path.parent.name)
        if parsed is None:
            continue
        dt, sample_no = parsed
        if sample_nos is not None and sample_no not in sample_nos:
            continue
        n_matched += 1
        try:
            with h5py.File(h5_path, "r") as h5f:
                if "rbc_raw" not in h5f:
                    n_missing_rbc += 1
                    continue
                arr = np.asarray(h5f["rbc_raw"][()], dtype=np.float64).ravel()
        except (OSError, KeyError) as exc:
            n_read_err += 1
            _logger.debug("Could not read rbc_raw from %s: %s", h5_path, exc)
            continue
        if arr.shape[0] != _RBC_RAW_LEN:
            n_bad_len += 1
            _logger.debug(
                "Skipping %s: rbc_raw length %d != %d",
                h5_path, arr.shape[0], _RBC_RAW_LEN,
            )
            continue
        row = dict(zip(rbc_cols, arr * float(norm_factor)))
        row["Sample No."] = sample_no
        row["ana_datetime"] = dt
        rows.append(row)

    _logger.info(
        "HDF5 impedance scan in %.1fs: matched folders=%d, recovered=%d, "
        "missing rbc_raw=%d, bad length=%d, read errors=%d",
        time.perf_counter() - t0, n_matched, len(rows),
        n_missing_rbc, n_bad_len, n_read_err,
    )
    if not rows:
        raise ValueError(
            "No rbc_raw arrays recovered from the HDF5 tree (check that "
            "--deepcbc-hdf5-dir points at a built tree and that folder sample "
            "numbers match the metadata)."
        )
    df = pd.DataFrame(rows)
    df["ana_datetime"] = pd.to_datetime(df["ana_datetime"])
    return df


def generate_impedance_features_from_hdf5(
    hdf5_dir: Path,
    artifact_dir: Path,
    sample_nos: set[str] | None = None,
    norm_factor: float | None = None,
) -> pd.DataFrame:
    """Impedance features derived from a pre-built DeepCBC HDF5 tree.

    Drop-in alternative to :func:`generate_impedance_features` for collaborator
    sites that hold the DeepCBC HDF5s but not the raw ``OutputData`` files. The
    recovered RBC_RAW table is fed through the same autoencoder, so the output
    schema (``raw_RBC_embed_0..7`` + ``raw_RBC_reconloss``) is identical.
    """
    t0 = time.perf_counter()
    _logger.info("Starting impedance feature generation from HDF5 tree: %s", hdf5_dir)
    df = load_output_data_from_hdf5(
        hdf5_dir, sample_nos=sample_nos, norm_factor=norm_factor
    )
    _logger.info("Recovered impedance rows from HDF5: %d", len(df))
    out = _embed_and_dedupe(df, artifact_dir)
    _logger.info(
        "Impedance (HDF5) feature generation completed in %.1fs",
        time.perf_counter() - t0,
    )
    return out

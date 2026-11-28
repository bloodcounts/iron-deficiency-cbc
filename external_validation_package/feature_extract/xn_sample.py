"""Per-sample FBC feature extraction from raw Sysmex ``XN_SAMPLE*.csv`` exports.

External sites are expected to deliver only minimal metadata (``Sample No.`` plus
age/sex/optional ferritin); all FBC numeric columns required by the bundled
XGBoost classifiers are derived from the ``XN_SAMPLE`` files in
``--dataset-root``. This module mirrors the file-discovery, chunked-read, and
latest-timestamp dedupe behaviour used by ``impedance.load_output_data``.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

_READCHUNK = 200_000
_logger = logging.getLogger(__name__)


# Mapping of raw ``XN_SAMPLE`` column names to the canonical model feature
# names. Built by stripping ``_bl``/``_24m``/``_48m`` time-point suffixes from
# ``irondeficiency/_feature_lists_decrypted.py::renaming_dict`` and keeping
# only entries whose canonical target appears in the bundled XGBoost model
# feature lists (HD or standard). ``HGB(g/dL)`` is renamed *and* unit-converted
# in :func:`_apply_xn_renames`; do not list it here. Percentage channels (raw
# names ending in ``(%)``) are additionally rescaled 0-100 -> 0-1 in
# :func:`_apply_xn_renames`; see that function for why.
_RENAME_MAP: dict[str, str] = {
    "WBC(10^3/uL)": "WBC_10_9_L",
    "RBC(10^6/uL)": "RBC_10_12_L",
    "HCT(%)": "HCT_PCT",
    "MCV(fL)": "MCV_fL",
    "MCH(pg)": "MCH_pg",
    "MCHC(g/dL)": "MCHC_g_dL",
    "PLT(10^3/uL)": "PLT_10_9_L",
    "RDW-SD(fL)": "RDW_SD_fL",
    "RDW-CV(%)": "RDW_CV_PCT",
    "PDW(fL)": "PDW_fL",
    "MPV(fL)": "MPV_fL",
    "P-LCR(%)": "P_LCR_PCT",
    "NEUT#(10^3/uL)": "NEUT_10_9_L",
    "LYMPH#(10^3/uL)": "LYMPH_10_9_L",
    "MONO#(10^3/uL)": "MONO_10_9_L",
    "EO#(10^3/uL)": "EO_10_9_L",
    "BASO#(10^3/uL)": "BASO_10_9_L",
    "NRBC#(10^3/uL)": "NRBC_10_9_L",
    "IG#(10^3/uL)": "IG_10_9_L",
    "NEUT%(%)": "NEUT_PCT",
    "LYMPH%(%)": "LYMPH_PCT",
    "MONO%(%)": "MONO_PCT",
    "NEUT%&(%)": "NEUTx_PCT",
    "LYMP%&(%)": "LYMP_PCT",
    "BA-D#(10^3/uL)": "BA_D_10_9_L",
    "BA-D%(%)": "BA_D_PCT",
    "HFR(%)": "HFR_PCT",
    "MicroR(%)": "MicroR_PCT",
    "MacroR(%)": "MacroR_PCT",
    "RPI()": "RPI",
    "NE-FSC(ch)": "NE_FSC_ch",
    "NE-SFL(ch)": "NE_SFL_ch",
    "NE-SSC(ch)": "NE_SSC_ch",
    "NE-WX()": "NE_WX",
    "NE-WY()": "NE_WY",
    "NE-WZ()": "NE_WZ",
    "LY-X(ch)": "LY_X_ch",
    "LY-Y(ch)": "LY_Y_ch",
    "LY-Z(ch)": "LY_Z_ch",
    "LY-WX()": "LY_WX",
    "LY-WY()": "LY_WY",
    "LY-WZ()": "LY_WZ",
    "MO-X(ch)": "MO_X_ch",
    "MO-Y(ch)": "MO_Y_ch",
    "MO-Z(ch)": "MO_Z_ch",
    "MO-WX()": "MO_WX",
    "MO-WY()": "MO_WY",
    "MO-WZ()": "MO_WZ",
}


def _discover_xn_sample_files(dataset_root: Path) -> list[Path]:
    """Find all ``XN_SAMPLE*.csv`` files under ``dataset_root``.

    Mirrors ``impedance.load_output_data`` discovery: the per-analyser
    ``XN-10^*/XN_SAMPLE.csv`` layout used by the live HAAS export and the
    flat ``XN_SAMPLE_INTERVAL_*.csv`` layout used by ``full_processed``.
    """
    candidates: list[Path] = []
    candidates.extend(sorted(dataset_root.glob("XN_SAMPLE*.csv")))
    for sub in sorted(dataset_root.glob("XN-10^*")):
        if sub.is_dir():
            candidates.extend(sorted(sub.glob("XN_SAMPLE*.csv")))
    seen: set[Path] = set()
    out: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        out.append(p)
    return out


def _read_xn_sample_file(path: Path, sample_nos: set[str] | None) -> pd.DataFrame:
    read_kw = dict(encoding="ISO-8859-1", low_memory=False)
    if sample_nos is None:
        return pd.read_csv(path, **read_kw)

    sample_nos = {str(s) for s in sample_nos}
    chunks = []
    matched_rows = 0
    chunk_count = 0
    for chunk in pd.read_csv(path, chunksize=_READCHUNK, **read_kw):
        chunk_count += 1
        if "Sample No." not in chunk.columns:
            raise ValueError(
                f"XN_SAMPLE file {path} is missing required 'Sample No.' column"
            )
        s = chunk["Sample No."].astype(str)
        sub = chunk.loc[s.isin(sample_nos)]
        if len(sub):
            chunks.append(sub)
            matched_rows += len(sub)
        if chunk_count % 10 == 0:
            _logger.info(
                "XN_SAMPLE read progress for %s: %d chunks processed, %d matched rows so far",
                path.name,
                chunk_count,
                matched_rows,
            )
    _logger.info(
        "Completed XN_SAMPLE read for %s: %d chunks, %d matched rows",
        path.name,
        chunk_count,
        matched_rows,
    )
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, axis=0)


def _apply_xn_renames(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw Sysmex columns to canonical model names.

    Includes the HGB g/dL → g/L unit conversion (×10), the percentage-channel
    0-100 → 0-1 rescale (see below), and the ``Analyzer ID`` →
    ``FBC_analyser_ID`` numeric encoding. Raw columns that we know how to
    rename are dropped from the output to avoid leaking Sysmex names through
    the pipeline. All canonical FBC columns are coerced to numeric so the
    XGBoost models accept them — XN_SAMPLE uses ``"----"`` sentinels for
    missing measurements which would otherwise leave the columns as object
    dtype.

    Percentage rescaling: the Sysmex ``XN_SAMPLE`` export reports percentage
    channels (raw names ending in ``(%)`` — e.g. ``HCT(%)``, ``NEUT%(%)``,
    ``RDW-CV(%)``) on a 0-100 scale, but the INTERVAL training features store
    them as 0-1 fractions: the original trial export delivered these columns
    pre-divided, so every bundled model was fitted on the fractional scale.
    Feeding the raw 0-100 values inflates each percentage feature ~100× and
    corrupts predictions (most visibly HCT, which dominates the EHR model).
    We therefore divide every ``(%)`` column by 100 here. Count channels whose
    unit happens to mention percent but are not fractions of a whole — e.g.
    ``HF%(hsA)(/100WBC)`` — end in ``(/100WBC)`` rather than ``(%)`` and are
    left untouched.
    """
    df = df.copy()

    pct_cols = [c for c in df.columns if isinstance(c, str) and c.endswith("(%)")]
    for col in pct_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0

    rename_targets = {raw: can for raw, can in _RENAME_MAP.items() if raw in df.columns}
    if rename_targets:
        df = df.rename(columns=rename_targets)

    if "HGB(g/dL)" in df.columns:
        df["HGB_g_L"] = pd.to_numeric(df["HGB(g/dL)"], errors="coerce") * 10.0
        df = df.drop(columns=["HGB(g/dL)"])

    # Coerce every object/string column to numeric (sentinels like ``"----"``
    # for missing measurements become NaN). The XGBoost models reject
    # object-dtype features, so we cannot leave any numeric Sysmex column
    # as strings just because a few rows carry sentinel placeholders. The
    # short whitelist of genuinely-string columns is excluded.
    string_keepers = {"Sample No.", "Analyzer ID", "Date", "Time", "Reception Date"}
    for col in df.columns:
        if col in string_keepers:
            continue
        if df[col].dtype.name in {"object", "string", "str"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Analyzer ID" in df.columns:
        # Match the upstream training-pipeline encoding for the long-format
        # ``alltimepoints`` / ``HD_FBC_no*`` feature sets (see
        # ``irondeficiency/scripts/train_test_split.py``). External sites run
        # their own analysers, whose IDs are not in this map; those rows get
        # NaN, which the XGBoost models treat as a missing feature rather than
        # erroring. We warn so the site knows ``FBC_analyser_ID`` is being
        # treated as missing for unrecognised analysers.
        analyser_map = {"XN-10^11036": 0, "XN-10^11041": 1}
        raw_ids = df["Analyzer ID"].astype(str)
        df["FBC_analyser_ID"] = raw_ids.map(analyser_map)
        unknown_ids = sorted(set(raw_ids[~raw_ids.isin(analyser_map)]))
        if unknown_ids:
            _logger.warning(
                "%d/%d rows have an Analyzer ID not in the INTERVAL training "
                "map %s; FBC_analyser_ID set to NaN (treated as missing by the "
                "models). Unrecognised IDs: %s",
                int(df["FBC_analyser_ID"].isna().sum()),
                len(df),
                sorted(analyser_map),
                unknown_ids[:10],
            )
        df = df.drop(columns=["Analyzer ID"])
    return df


def load_xn_sample_features(
    dataset_root: Path,
    sample_nos: set[str] | None = None,
) -> pd.DataFrame:
    """Load and canonicalise per-sample FBC features from ``XN_SAMPLE`` exports.

    Parameters
    ----------
    dataset_root
        ``HAAS_processed``-style root containing one or more
        ``XN_SAMPLE*.csv`` files (top-level or under ``XN-10^*/`` subfolders).
    sample_nos
        Optional set of ``Sample No.`` strings to retain. When provided, rows
        are filtered chunk-wise during read (mirrors the impedance loader).

    Returns
    -------
    pandas.DataFrame
        One row per ``Sample No.`` (latest ``analyser_datetime`` wins),
        carrying the canonical FBC feature columns plus
        ``analyser_datetime`` and ``FBC_analyser_ID``.
    """
    t0 = time.perf_counter()
    files = _discover_xn_sample_files(dataset_root)
    if not files:
        raise FileNotFoundError(
            f"Could not find any XN_SAMPLE*.csv under {dataset_root}"
        )
    _logger.info("Loading XN_SAMPLE rows from %d file(s)", len(files))
    _logger.debug("XN_SAMPLE files: %s", [str(f) for f in files])

    parts = [_read_xn_sample_file(f, sample_nos) for f in files]
    parts = [p for p in parts if len(p)]
    if not parts:
        raise ValueError(
            "No XN_SAMPLE rows matched metadata sample numbers "
            "(check Sample No. alignment)."
        )
    df = pd.concat(parts, axis=0).reset_index(drop=True)
    df["Sample No."] = df["Sample No."].astype(str)

    if "Date" not in df.columns or "Time" not in df.columns:
        raise ValueError(
            "XN_SAMPLE files must include 'Date' and 'Time' columns to build analyser_datetime"
        )
    df["analyser_datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%Y/%m/%d %H:%M:%S",
        errors="coerce",
    )

    df = _apply_xn_renames(df)

    # Drop the small set of XN_SAMPLE columns that we don't want bleeding
    # through to the merged frame. Everything else stays — the HD-FBC model
    # consumes hundreds of additional XN_SAMPLE columns under their raw
    # Sysmex names (``AS-LYMP#(10^3/uL)``, ``IP ABN(...)``, ``Q-Flag(...)``,
    # ``*_linearity`` / ``*_unreliable`` variants handled by
    # ``align_to_model_features``), and pruning them here would mask them
    # from the alignment step.
    drop_cols = ["Date", "Time", "Reception Date"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df = (
        df.sort_values("analyser_datetime")
        .drop_duplicates(subset="Sample No.", keep="last")
        .reset_index(drop=True)
    )
    _logger.info(
        "XN_SAMPLE features after dedupe: %d unique samples, %d columns retained",
        len(df),
        len(df.columns),
    )
    _logger.info(
        "XN_SAMPLE feature load completed in %.1fs", time.perf_counter() - t0
    )
    return df

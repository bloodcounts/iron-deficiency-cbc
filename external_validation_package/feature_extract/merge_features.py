import logging
from pathlib import Path

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)


def _build_rename_candidates(col: str) -> list[str]:
    candidates = []
    candidates.append(col.replace("_linearity", "/M_oor_linearity"))
    candidates.append(col.replace("_unreliable", "/M_low_reliability"))
    candidates.append(col.replace("BA-D#", "BA-D#/M_oor"))
    candidates.append(col.replace("BA-D%", "BA-D%/M_oor"))
    return list(dict.fromkeys([c for c in candidates if c != col]))


def normalize_metadata_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the small set of metadata columns supplied by external sites.

    Only resolves age, sex, and ferritin aliases. FBC readouts (HGB, MCV, ...)
    and ``FBC_analyser_ID`` come from the XN_SAMPLE extraction stage, not from
    the metadata CSV — see :func:`feature_extract.xn_sample.load_xn_sample_features`.
    """
    df = df.copy()
    for sex_col in ["sex", "Sex", "gender", "Gender"]:
        if sex_col in df.columns and "subject_gender" not in df.columns:
            s = df[sex_col]
            if pd.api.types.is_numeric_dtype(s):
                df["subject_gender"] = s
            else:
                df["subject_gender"] = s.astype(str).str.upper().str.startswith("F").astype(int)
    # A site may already name the column canonically (``subject_gender``) but
    # still supply it as strings ("M"/"F"). The XGBoost models require a
    # numeric feature, so coerce it to the training encoding (M=0, F=1; see
    # ``irondeficiency/scripts/train_test_split.py``). Numeric values pass
    # through untouched.
    if "subject_gender" in df.columns and not pd.api.types.is_numeric_dtype(
        df["subject_gender"]
    ):
        df["subject_gender"] = (
            df["subject_gender"].astype(str).str.upper().str.startswith("F").astype(int)
        )
    for age_col in ["age", "Age", "subject_age", "FBC_subject_age_bl"]:
        if age_col in df.columns and "FBC_subject_age" not in df.columns:
            df["FBC_subject_age"] = df[age_col]
    for ferr_col in ["FERR", "ferr", "ferritin", "Ferritin"]:
        if ferr_col in df.columns and "FERR" not in df.columns:
            df["FERR"] = df[ferr_col]
    return df


def merge_input_tables(
    metadata_path: Path,
    impedance_df: pd.DataFrame,
    flow_df: pd.DataFrame,
    *,
    metadata_df: pd.DataFrame | None = None,
    xn_sample_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge metadata with extracted features.

    Pass ``metadata_df`` when it was already loaded or truncated in memory so
    the merge matches upstream filtering (e.g. ``--max-metadata-rows``).
    Pass ``xn_sample_df`` to inject canonicalised FBC features extracted from
    the dataset's ``XN_SAMPLE`` exports; columns of the same name already in
    the metadata CSV are dropped first so XN_SAMPLE values win.
    """
    meta = (
        metadata_df.copy()
        if metadata_df is not None
        else pd.read_csv(metadata_path, low_memory=False)
    )
    if "Sample No." not in meta.columns:
        raise ValueError("Metadata CSV must include 'Sample No.'")
    meta["Sample No."] = meta["Sample No."].astype(str)

    imp = impedance_df.copy()
    if "ana_datetime" in imp.columns:
        adt = pd.to_datetime(imp["ana_datetime"], errors="coerce")
        imp["analyser_datetime"] = adt.dt.strftime("%Y-%m-%d %H:%M:%S")
        imp = imp.drop(columns=["ana_datetime"])
    flow = flow_df.drop(columns=["ana_datetime"], errors="ignore").copy()

    # ``Sample No.`` is an opaque identifier, never a numeric quantity. Extracted
    # feature frames can carry it as int64 while the metadata CSV reads it as a
    # string (or vice versa), which makes pandas refuse the merge. Cast every
    # frame's key to str so the merges below always align on a common dtype.
    if "Sample No." in imp.columns:
        imp["Sample No."] = imp["Sample No."].astype(str)
    if "Sample No." in flow.columns:
        flow["Sample No."] = flow["Sample No."].astype(str)

    xn = xn_sample_df.copy() if xn_sample_df is not None else None
    if xn is not None:
        xn["Sample No."] = xn["Sample No."].astype(str)
        # Impedance carries the authoritative analyser_datetime for the
        # downstream DeepCBC HDF5 layout (it tracks the OutputData rows the
        # autoencoder was trained on). Drop XN_SAMPLE's copy here so the
        # merged frame has a single analyser_datetime column populated from
        # impedance.
        xn = xn.drop(columns=["analyser_datetime"], errors="ignore")

    # Metadata inputs can already contain feature columns (e.g. prior model
    # outputs). Drop overlapping metadata feature names so extracted features
    # keep canonical names without pandas adding _x/_y suffixes. XN_SAMPLE
    # features take precedence over anything of the same name in the metadata
    # CSV (per the external-validation input contract).
    if xn is not None:
        overlap_xn = [c for c in xn.columns if c != "Sample No." and c in meta.columns]
        if overlap_xn:
            meta = meta.drop(columns=overlap_xn, errors="ignore")

    overlap_imp = [c for c in imp.columns if c != "Sample No." and c in meta.columns]
    if overlap_imp:
        meta = meta.drop(columns=overlap_imp, errors="ignore")

    overlap_flow = [c for c in flow.columns if c != "Sample No." and c in meta.columns]
    if overlap_flow:
        meta = meta.drop(columns=overlap_flow, errors="ignore")

    _logger.debug(
        "merge_input_tables: meta rows=%d cols=%d | xn rows=%d cols=%d | "
        "imp rows=%d cols=%d | flow rows=%d cols=%d",
        len(meta), len(meta.columns),
        0 if xn is None else len(xn), 0 if xn is None else len(xn.columns),
        len(imp), len(imp.columns),
        len(flow), len(flow.columns),
    )

    out = meta
    if xn is not None:
        out = out.merge(xn, on="Sample No.", how="left")
    out = out.merge(imp, on="Sample No.", how="left")
    out = out.merge(flow, on="Sample No.", how="left")
    out = normalize_metadata_columns(out)
    _logger.debug(
        "merge_input_tables: merged frame rows=%d cols=%d", len(out), len(out.columns),
    )
    return out


def align_to_model_features(
    df: pd.DataFrame,
    model_feature_names: list[str],
    *,
    strict: bool = False,
) -> pd.DataFrame:
    """Align ``df`` to the ordered set of features expected by a model.

    Columns already present in ``df`` are kept as-is. Columns that match a
    known alias (e.g. ``_linearity`` → ``/M_oor_linearity``) are renamed.
    Columns that are still missing are **filled with NaN** so that downstream
    models (XGBoost natively handles NaN) can run even when a whole modality
    was unavailable at the external site. The caller is responsible for
    warning the user about degraded inputs — we log a summary here.

    Set ``strict=True`` to restore the previous behaviour of raising
    ``ValueError`` when any required feature is missing.
    """
    aligned = df.copy()
    rename_map: dict[str, str] = {}
    for col in model_feature_names:
        if col in aligned.columns:
            continue
        for alt in _build_rename_candidates(col):
            if alt in aligned.columns:
                rename_map[alt] = col
                break
    if rename_map:
        _logger.debug(
            "align_to_model_features: renaming %d columns via alias map (e.g. %s)",
            len(rename_map),
            list(rename_map.items())[:5],
        )
        aligned = aligned.rename(columns=rename_map)

    missing = [c for c in model_feature_names if c not in aligned.columns]
    if missing:
        missing_preview = ", ".join(missing[:15])
        if strict:
            raise ValueError(
                f"Missing {len(missing)} required model features, first: {missing_preview}"
            )
        _logger.warning(
            "align_to_model_features: %d/%d required features missing — "
            "filling with NaN so the model can still score. First missing: %s",
            len(missing),
            len(model_feature_names),
            missing_preview,
        )
        for col in missing:
            aligned[col] = np.nan
    else:
        _logger.debug(
            "align_to_model_features: all %d required features present",
            len(model_feature_names),
        )
    return aligned

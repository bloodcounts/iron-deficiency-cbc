import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from external_validation_package.feature_extract.merge_features import align_to_model_features


CONVENTIONAL_SCREENING_TAG = "conventional_screening"

# National reference lows used in the upstream pipeline
# (irondeficiency/scripts/preprocess_rich_INTERVAL.py, lines 515-518).
MCV_LOW_FL = 83.0
MCH_LOW_PG = 25.0
HGB_LOW_MALE_G_L = 130.0
HGB_LOW_FEMALE_G_L = 120.0


# Standard EHR-CBC features that do NOT gate sample eligibility (see
# ``required_cbc_features``). Each is excluded for a distinct reason:
#   * ``FBC_analyser_ID`` — a Sysmex machine identifier, not a measurement.
#     External sites run analysers absent from the INTERVAL encoding map, so it
#     is NaN by design (see ``xn_sample._apply_xn_renames``); requiring it would
#     reject every external sample.
#   * ``NRBC_10_9_L`` / ``IG_10_9_L`` — extended automated-differential
#     parameters that not every analyser/EHR exports as part of a standard CBC,
#     and that read exactly 0 in most healthy donors. A missing value there does
#     not signify an absent CBC (unlike a missing HGB/MCV/PLT), so gating on it
#     would drop samples that carry a genuine, complete CBC.
DEFAULT_CBC_FILTER_EXCLUDE: tuple[str, ...] = (
    "FBC_analyser_ID",
    "NRBC_10_9_L",
    "IG_10_9_L",
)


def required_cbc_features(
    standard_features: list[str],
    exclude: tuple[str, ...] | set[str] = DEFAULT_CBC_FILTER_EXCLUDE,
) -> list[str]:
    """Standard-CBC features a sample must carry to be eligible for scoring.

    The eligibility filter (see :func:`full_cbc_mask`) requires every feature in
    the standard EHR-CBC set to be present, except those in ``exclude`` (by
    default :data:`DEFAULT_CBC_FILTER_EXCLUDE`).

    Parameters
    ----------
    standard_features
        The ordered standard EHR-CBC model feature list.
    exclude
        Feature names that do not gate eligibility.

    Returns
    -------
    list of str
        The required feature names, in ``standard_features`` order.
    """
    excl = set(exclude)
    return [f for f in standard_features if f not in excl]


def full_cbc_mask(
    df: pd.DataFrame,
    required_features: list[str],
    logger=None,
) -> pd.Series:
    """Boolean mask flagging rows that carry a full standard CBC.

    A row is eligible only when **every** feature in ``required_features`` is
    present and non-missing (after numeric coercion, so sentinel strings such as
    ``"----"`` count as missing). A required feature that is entirely absent from
    ``df`` cannot be satisfied by any row, so the whole mask collapses to
    ``False`` — this is intentional (you cannot have a full CBC when the column
    was never produced) and is logged loudly.

    Parameters
    ----------
    df
        Merged per-sample frame.
    required_features
        Output of :func:`required_cbc_features`.
    logger : logging.Logger, optional

    Returns
    -------
    pandas.Series
        Boolean mask aligned to ``df.index``.
    """
    present = [f for f in required_features if f in df.columns]
    absent = [f for f in required_features if f not in df.columns]
    if absent and logger is not None:
        logger.warning(
            "CBC eligibility filter: %d/%d required CBC feature(s) are entirely "
            "absent from the merged frame, so no sample can be eligible. Missing: "
            "%s",
            len(absent), len(required_features), absent,
        )
    if not present:
        return pd.Series(False, index=df.index, dtype=bool)
    coerced = df[present].apply(pd.to_numeric, errors="coerce")
    mask = coerced.notna().all(axis=1)
    if absent:
        # A required column that does not exist can never be satisfied.
        mask &= False
    return mask.astype(bool)


def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def unwrap_xgb(model):
    """Recover the raw XGBoost estimator from the calibrated wrapper.

    The bundled tabular models are XGBoost classifiers wrapped in
    ``CalibratedClassifierCV(FrozenEstimator(xgb), method="sigmoid")``. This
    walks those layers until it reaches an estimator exposing ``get_booster``
    (the XGBoost classifier).

    Parameters
    ----------
    model
        A fitted estimator (typically a ``CalibratedClassifierCV``).

    Returns
    -------
    object
        The underlying fitted XGBoost classifier.

    Raises
    ------
    ValueError
        If no XGBoost estimator can be located within 12 unwrap steps.
    """
    cur: object = model
    for _ in range(12):
        # FrozenEstimator proxies attribute access to the wrapped estimator, so
        # it must be unwrapped *before* the get_booster check or it would falsely
        # match (and be handed to e.g. TreeExplainer, which rejects it).
        if type(cur).__name__ == "FrozenEstimator":
            cur = cur.estimator
            continue
        if hasattr(cur, "get_booster"):
            return cur
        ccs = getattr(cur, "calibrated_classifiers_", None)
        if ccs:
            cur = getattr(ccs[0], "estimator", ccs[0])
            continue
        nxt = getattr(cur, "estimator", None)
        if nxt is not None:
            cur = nxt
            continue
        break
    raise ValueError(
        "Could not locate an XGBoost estimator (get_booster) inside the model."
    )


def _get_feature_names(model) -> list[str] | None:
    """Extract feature_names_in_ from a fitted sklearn estimator.

    Walks through common wrappers (CalibratedClassifierCV,
    FrozenEstimator) until it finds the attribute.  Returns ``None``
    if it cannot be resolved.
    """
    cur: object = model
    for _ in range(12):
        names = getattr(cur, "feature_names_in_", None)
        if names is not None:
            return list(names)
        if type(cur).__name__ == "FrozenEstimator":
            cur = cur.estimator
            continue
        ccs = getattr(cur, "calibrated_classifiers_", None)
        if ccs:
            cur = getattr(ccs[0], "estimator", ccs[0])
            continue
        nxt = getattr(cur, "estimator", None)
        if nxt is not None:
            cur = nxt
            continue
        break
    return None


def _load_feature_names_fallback(model_path: Path) -> list[str] | None:
    models_dir = model_path.parent
    name = model_path.name
    if "standard_FBC_alltimepoints" in name:
        feature_json = models_dir / "feature_names_standard_FBC_alltimepoints.json"
    elif "HD_FBC_noRET_noPLTF" in name:
        feature_json = models_dir / "feature_names_HD_FBC_noRET_noPLTF.json"
    else:
        return None
    if not feature_json.exists():
        return None
    with open(feature_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        features = payload
    else:
        features = payload.get("features", [])
    return list(features) if features else None


def run_model_predictions(
    df: pd.DataFrame,
    model_path: Path,
    threshold: float,
    logger=None,
    tag: str | None = None,
) -> pd.DataFrame:
    """Score ``df`` with a bundled/fine-tuned model and append prediction columns.

    The output columns are ``y_pred_proba_<tag>``, ``y_pred_<tag>`` and
    ``used_threshold_<tag>``. By default ``tag`` is derived from the model
    filename (``model_path.stem`` with a trailing ``_model`` stripped); pass an
    explicit ``tag`` to namespace the columns, e.g. to keep an imported
    fine-tuned model's predictions from colliding with a locally fine-tuned
    model that shares the same bundle name.
    """
    model = load_model(model_path)
    model_features = _get_feature_names(model)
    json_features = _load_feature_names_fallback(model_path)

    if model_features is not None and json_features is not None:
        if model_features != json_features:
            raise ValueError(
                f"Feature name mismatch for {model_path.name}: model's feature_names_in_ "
                f"({len(model_features)} features) disagrees with the bundled JSON "
                f"({len(json_features)} features). Re-copy artifacts from the DVC outputs."
            )
    elif model_features is None and json_features is not None:
        if logger is not None:
            logger.warning(
                "Model did not expose feature_names_in_; using bundled JSON for %s",
                model_path.name,
            )
        model_features = json_features
    elif model_features is None:
        raise ValueError(
            f"Cannot determine feature names for {model_path.name}: model has no "
            f"feature_names_in_ and no bundled JSON was found."
        )

    aligned = align_to_model_features(df, model_features)
    x = aligned[model_features]
    y_pred_proba = model.predict_proba(x)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)
    out = df.copy()
    if tag is None:
        tag = model_path.stem.replace("_model", "")
    out[f"y_pred_proba_{tag}"] = y_pred_proba
    out[f"y_pred_{tag}"] = y_pred
    out[f"used_threshold_{tag}"] = threshold
    return out


def _sex_masks(gender: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return ``(is_female, is_male)`` boolean masks.

    Accepts either the numeric encoding produced by
    ``normalize_metadata_columns`` (``1`` = Female, ``0`` = Male) or the
    string encoding used in the upstream pipeline (``"F"`` / ``"M"``).
    Unrecognised entries map to ``False`` in both masks.
    """
    if pd.api.types.is_numeric_dtype(gender):
        numeric = pd.to_numeric(gender, errors="coerce")
        is_female = (numeric == 1).fillna(False).astype(bool)
        is_male = (numeric == 0).fillna(False).astype(bool)
        return is_female, is_male
    upper = gender.astype(str).str.upper()
    is_female = upper.str.startswith("F").fillna(False).astype(bool)
    is_male = upper.str.startswith("M").fillna(False).astype(bool)
    return is_female, is_male


def non_anaemic_mask(
    df: pd.DataFrame,
    hgb_low_female: float = HGB_LOW_FEMALE_G_L,
    hgb_low_male: float = HGB_LOW_MALE_G_L,
) -> pd.Series:
    """Boolean mask flagging non-anaemic samples (HGB at/above the sex low).

    A sample is non-anaemic when its haemoglobin is **at or above** the
    sex-specific anaemia threshold (``hgb_low_female`` for women,
    ``hgb_low_male`` for men). Rows with a missing HGB, a missing/unrecognised
    sex, or a sex outside the female/male encoding map to ``False`` (i.e. they
    are *not* counted as confirmed non-anaemic).

    This underpins the NAID (non-anaemic iron deficiency) metrics pass, which
    restricts evaluation to the non-anaemic sub-cohort.

    Parameters
    ----------
    df
        Frame with ``HGB_g_L`` and ``subject_gender`` columns.
    hgb_low_female, hgb_low_male
        Sex-specific anaemia thresholds in g/L.

    Returns
    -------
    pandas.Series
        Boolean mask aligned to ``df.index``.
    """
    if "HGB_g_L" not in df.columns or "subject_gender" not in df.columns:
        raise ValueError(
            "non_anaemic_mask requires 'HGB_g_L' and 'subject_gender' columns"
        )
    hgb = pd.to_numeric(df["HGB_g_L"], errors="coerce")
    is_female, is_male = _sex_masks(df["subject_gender"])
    non_anaemic = pd.Series(False, index=df.index, dtype=bool)
    non_anaemic[is_female & hgb.notna()] = (
        hgb[is_female & hgb.notna()] >= hgb_low_female
    )
    non_anaemic[is_male & hgb.notna()] = (
        hgb[is_male & hgb.notna()] >= hgb_low_male
    )
    return non_anaemic


def run_conventional_screening(
    df: pd.DataFrame,
    hgb_low_female: float = HGB_LOW_FEMALE_G_L,
    hgb_low_male: float = HGB_LOW_MALE_G_L,
) -> pd.DataFrame:
    """Add conventional screening predictions based on HGB / MCV / MCH.

    Mirrors the ``currentscreening_pred`` label defined in
    ``irondeficiency/scripts/preprocess_rich_INTERVAL.py`` (lines 515-564):
    a sample is flagged as iron deficient when **any** of MCV, MCH, or HGB
    falls below the national reference low. HGB thresholds are sex-specific
    (``hgb_low_male`` for males, ``hgb_low_female`` for females); MCV and MCH
    thresholds are shared (83 fL and 25 pg respectively).

    The female HGB anaemia low is parameterised (``hgb_low_female``) so that
    pregnancy cohorts, which use a lower anaemia cut-off (110 g/L rather than
    the standard 120 g/L), can be screened correctly. Lowering it shifts the
    HGB-positive boundary down accordingly, so fewer mildly low-HGB women are
    flagged by conventional screening.

    Required columns: ``MCV_fL``, ``MCH_pg``, ``HGB_g_L``, ``subject_gender``.
    Per-marker outputs (``MCV_pred``, ``MCH_pred``, ``HGB_pred``) are ``NaN``
    when the underlying measurement (or sex, for HGB) is missing;
    ``currentscreening_pred`` is ``NaN`` only when all three per-marker
    predictions are missing.
    """
    required = ["MCV_fL", "MCH_pg", "HGB_g_L", "subject_gender"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Conventional screening requires {required}; missing: {missing}"
        )

    out = df.copy()
    mcv = pd.to_numeric(out["MCV_fL"], errors="coerce")
    mch = pd.to_numeric(out["MCH_pg"], errors="coerce")
    hgb = pd.to_numeric(out["HGB_g_L"], errors="coerce")
    is_female, is_male = _sex_masks(out["subject_gender"])

    mcv_pred = pd.Series(np.nan, index=out.index, dtype=float)
    mcv_pred[mcv.notna()] = (mcv[mcv.notna()] < MCV_LOW_FL).astype(float)

    mch_pred = pd.Series(np.nan, index=out.index, dtype=float)
    mch_pred[mch.notna()] = (mch[mch.notna()] < MCH_LOW_PG).astype(float)

    hgb_pred = pd.Series(np.nan, index=out.index, dtype=float)
    female_mask = is_female & hgb.notna()
    male_mask = is_male & hgb.notna()
    hgb_pred[female_mask] = (hgb[female_mask] < hgb_low_female).astype(float)
    hgb_pred[male_mask] = (hgb[male_mask] < hgb_low_male).astype(float)

    any_positive = (mcv_pred == 1.0) | (mch_pred == 1.0) | (hgb_pred == 1.0)
    any_available = mcv_pred.notna() | mch_pred.notna() | hgb_pred.notna()
    currentscreening = pd.Series(np.nan, index=out.index, dtype=float)
    currentscreening[any_available] = any_positive[any_available].astype(float)

    out["MCV_pred"] = mcv_pred
    out["MCH_pred"] = mch_pred
    out["HGB_pred"] = hgb_pred
    out["currentscreening_pred"] = currentscreening
    out[f"y_pred_{CONVENTIONAL_SCREENING_TAG}"] = currentscreening
    return out


def load_thresholds(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_outputs(
    combined_df: pd.DataFrame,
    output_dir: Path,
    standard_tag: str,
    hd_tag: str,
    deepcbc_tag: str | None = None,
    include_conventional_screening: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_dir / "external_validation_predictions_combined.csv", index=False)
    cols_standard = [c for c in combined_df.columns if c.endswith(standard_tag) or c == "Sample No."]
    cols_hd = [c for c in combined_df.columns if c.endswith(hd_tag) or c == "Sample No."]
    pd.DataFrame(combined_df[cols_standard]).to_csv(
        output_dir / f"external_validation_predictions_{standard_tag}.csv", index=False
    )
    pd.DataFrame(combined_df[cols_hd]).to_csv(
        output_dir / f"external_validation_predictions_{hd_tag}.csv", index=False
    )
    if deepcbc_tag:
        cols_dc = [c for c in combined_df.columns if c.endswith(deepcbc_tag) or c == "Sample No."]
        pd.DataFrame(combined_df[cols_dc]).to_csv(
            output_dir / f"external_validation_predictions_{deepcbc_tag}.csv", index=False
        )
    if include_conventional_screening:
        cs_cols = [
            "Sample No.",
            "MCV_pred",
            "MCH_pred",
            "HGB_pred",
            "currentscreening_pred",
            f"y_pred_{CONVENTIONAL_SCREENING_TAG}",
        ]
        cs_cols = [c for c in cs_cols if c in combined_df.columns]
        pd.DataFrame(combined_df[cs_cols]).to_csv(
            output_dir / f"external_validation_predictions_{CONVENTIONAL_SCREENING_TAG}.csv",
            index=False,
        )

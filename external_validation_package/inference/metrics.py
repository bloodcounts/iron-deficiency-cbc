"""Per-model performance metrics for external-validation predictions.

Shared by :mod:`external_validation_package.validate_external` (computed
automatically at the end of a run when a ferritin label is available) and the
standalone :mod:`external_validation_package.scripts.debug_metrics` helper.

The binary label is ``y_true = FERR < ferritin_threshold``. For every model
that scored the cohort we report discrimination (AUROC, average precision) and
the operating-point confusion metrics (sensitivity / specificity / PPV / NPV /
accuracy) at the model's bundled decision threshold. Metrics can optionally be
stratified by one or more categorical metadata columns for quick subgroup
sanity checks.

Metrics are restricted to samples that actually have a measured CBC. XGBoost
emits a probability for *every* row — including metadata samples that never
matched a CBC, whose features are therefore all NaN — so without this gate such
samples would silently dilute the reported metrics. When the predictions frame
carries the ``has_xn_sample`` marker (written by ``validate_external`` from the
authoritative XN_SAMPLE sample set), rows without an FBC record are dropped
before any metric is computed. Frames lacking the marker (e.g. older combined
CSVs) are scored unrestricted, preserving the previous behaviour.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

_logger = logging.getLogger(__name__)

# Conventional screening is binary-only (no probability column).
CONVENTIONAL_TAG = "conventional_screening"

# Boolean marker column (written by ``validate_external``) flagging rows whose
# Sample No. matched an XN_SAMPLE FBC record. Metrics are restricted to these
# rows so that metadata samples without a measured CBC do not contaminate the
# reported numbers. See the module docstring.
XN_SAMPLE_COVERAGE_COL = "has_xn_sample"

# Numeric metric columns, used for display formatting.
_FLOAT_COLS = (
    "prevalence",
    "threshold",
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "accuracy",
    "balanced_accuracy",
)


def _threshold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Confusion-derived metrics at a fixed operating point.

    Parameters
    ----------
    y_true, y_pred
        Binary arrays of equal length (no NaNs).

    Returns
    -------
    dict
        Sensitivity, specificity, PPV, NPV and accuracy (NaN where the
        denominator is empty), plus the raw confusion counts.
    """
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    def _safe(num: int, den: int) -> float:
        return num / den if den else np.nan

    # Balanced accuracy = mean per-class recall. Computed via sklearn when both
    # classes are present; left NaN otherwise (single-class y_true makes it
    # ill-defined, matching the NaN convention used for sensitivity/specificity).
    if len(y_true) and len(np.unique(y_true)) == 2:
        balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
    else:
        balanced_accuracy = np.nan

    return {
        "sensitivity": _safe(tp, tp + fn),
        "specificity": _safe(tn, tn + fp),
        "ppv": _safe(tp, tp + fp),
        "npv": _safe(tn, tn + fn),
        "accuracy": _safe(tp + tn, tp + tn + fp + fn),
        "balanced_accuracy": balanced_accuracy,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _covered_mask(coverage: pd.Series) -> np.ndarray:
    """Coerce a ``has_xn_sample`` column to a boolean numpy mask.

    Handles the native ``bool`` dtype (in-memory frames, and CSVs pandas
    re-infers as boolean), numeric 0/1, and the string form ("True"/"False")
    that can survive a round-trip through ``read_csv`` (which may surface as
    either ``object`` or a dedicated string dtype). A plain ``astype(bool)``
    would treat the non-empty string ``"False"`` as ``True``, so non-boolean
    columns are compared case-insensitively instead.
    """
    if pd.api.types.is_bool_dtype(coverage):
        return coverage.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(coverage):
        return (coverage.fillna(0) != 0).to_numpy()
    return (
        coverage.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})
    ).to_numpy()


def _restrict_to_covered(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows without a measured CBC when the coverage marker is present.

    No-op when ``has_xn_sample`` is absent (e.g. older combined CSVs), keeping
    the previous unrestricted behaviour.
    """
    if XN_SAMPLE_COVERAGE_COL not in df.columns:
        return df
    return df[_covered_mask(df[XN_SAMPLE_COVERAGE_COL])]


def _discover_model_tags(columns: list[str]) -> list[str]:
    """Find model tags from ``y_pred_proba_<tag>`` columns, in column order."""
    tags = []
    for col in columns:
        m = re.match(r"^y_pred_proba_(.+)$", col)
        if m:
            tags.append(m.group(1))
    return tags


def compute_metrics(df: pd.DataFrame, ferritin_threshold: float = 15.0) -> pd.DataFrame:
    """Compute per-model metrics against the ``FERR < threshold`` label.

    Parameters
    ----------
    df
        Predictions frame (must contain ``FERR`` plus the per-model
        ``y_pred_proba_*`` / ``y_pred_*`` / ``used_threshold_*`` columns).
    ferritin_threshold
        Ferritin cut-off defining a positive (iron-deficient) sample.

    Returns
    -------
    pandas.DataFrame
        One row per scored model. Empty if no labelled samples remain.
    """
    if "FERR" not in df.columns:
        raise ValueError("Predictions frame has no 'FERR' column; cannot derive labels")

    df = _restrict_to_covered(df)
    labelled = df[df["FERR"].notna()].copy()
    y_true_all = (labelled["FERR"] < ferritin_threshold).astype(int).to_numpy()

    rows: list[dict] = []
    proba_tags = _discover_model_tags(list(df.columns))
    binary_only_tags = [
        CONVENTIONAL_TAG
        for _ in (1,)
        if f"y_pred_{CONVENTIONAL_TAG}" in df.columns and CONVENTIONAL_TAG not in proba_tags
    ]

    for tag in proba_tags + binary_only_tags:
        proba_col = f"y_pred_proba_{tag}"
        pred_col = f"y_pred_{tag}"
        thr_col = f"used_threshold_{tag}"

        has_proba = proba_col in labelled.columns
        if has_proba:
            mask = labelled[proba_col].notna().to_numpy()
        elif pred_col in labelled.columns:
            mask = labelled[pred_col].notna().to_numpy()
        else:
            continue

        y_true = y_true_all[mask]
        n = int(mask.sum())
        n_pos = int(y_true.sum())

        auroc = np.nan
        auprc = np.nan
        if has_proba and 0 < n_pos < n:
            proba = labelled.loc[mask, proba_col].to_numpy()
            auroc = float(roc_auc_score(y_true, proba))
            auprc = float(average_precision_score(y_true, proba))

        threshold = (
            float(labelled.loc[mask, thr_col].iloc[0])
            if thr_col in labelled.columns and n
            else np.nan
        )
        if pred_col in labelled.columns:
            y_pred = labelled.loc[mask, pred_col].to_numpy()
        elif has_proba and np.isfinite(threshold):
            y_pred = (labelled.loc[mask, proba_col].to_numpy() >= threshold).astype(int)
        else:
            continue
        pred_ok = ~pd.isna(y_pred)
        cm = _threshold_metrics(y_true[pred_ok], y_pred[pred_ok].astype(int))

        rows.append(
            {
                "model": tag,
                "n": n,
                "positives": n_pos,
                "prevalence": n_pos / n if n else np.nan,
                "threshold": threshold,
                "auroc": auroc,
                "auprc": auprc,
                **{k: cm[k] for k in ("sensitivity", "specificity", "ppv", "npv", "accuracy", "balanced_accuracy")},
                **{k: cm[k] for k in ("tp", "fp", "tn", "fn")},
            }
        )

    return pd.DataFrame(rows)


def compute_stratified_metrics(
    df: pd.DataFrame,
    ferritin_threshold: float = 15.0,
    by: list[str] | None = None,
) -> pd.DataFrame:
    """Compute overall metrics plus per-category metrics for each ``by`` column.

    Parameters
    ----------
    df
        Predictions frame (see :func:`compute_metrics`).
    ferritin_threshold
        Ferritin cut-off defining a positive sample.
    by
        Categorical metadata columns to stratify on. Each present column adds
        one block of rows per distinct category value. Missing columns are
        skipped with a warning.

    Returns
    -------
    pandas.DataFrame
        Long-form metrics with leading ``stratum`` / ``category`` columns. The
        overall block uses ``stratum="(overall)"``, ``category="(all)"``.
    """
    by = by or []
    frames: list[pd.DataFrame] = []

    overall = compute_metrics(df, ferritin_threshold)
    if not overall.empty:
        overall.insert(0, "category", "(all)")
        overall.insert(0, "stratum", "(overall)")
        frames.append(overall)

    for col in by:
        if col not in df.columns:
            _logger.warning(
                "metrics: stratification column %r not found in predictions; skipping",
                col,
            )
            continue
        for value, sub in df.groupby(col, dropna=False):
            block = compute_metrics(sub, ferritin_threshold)
            if block.empty:
                continue
            block.insert(0, "category", "NaN" if pd.isna(value) else str(value))
            block.insert(0, "stratum", col)
            frames.append(block)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def compute_confident_metrics(
    df: pd.DataFrame,
    ferritin_threshold: float = 15.0,
    quantile: float = 0.1,
) -> pd.DataFrame:
    """Per-model metrics restricted to each model's most confident predictions.

    For every probabilistic model the labelled cohort is reduced to the rows
    whose predicted probability lies in the lowest ``quantile`` or highest
    ``quantile`` tail (the model's "most sure" negative and positive calls).
    Metrics are then computed on that high-confidence subset. This is a
    debugging aid: a well-calibrated, discriminating model should score close
    to perfectly on its own confident tails.

    Unlike :func:`compute_metrics`, the subset is **per model** (each model has
    its own probability distribution), so binary-only models without a
    probability column (e.g. conventional screening) are skipped.

    Parameters
    ----------
    df
        Predictions frame (see :func:`compute_metrics`).
    ferritin_threshold
        Ferritin cut-off defining a positive sample.
    quantile
        Tail fraction kept at each end (default 0.1 -> lowest and highest 10%,
        i.e. the most confident ~20% of predictions per model).

    Returns
    -------
    pandas.DataFrame
        One row per probabilistic model, with an extra ``confident_quantile``
        column. Empty if no probabilistic model has labelled samples.
    """
    if "FERR" not in df.columns:
        raise ValueError("Predictions frame has no 'FERR' column; cannot derive labels")
    if not 0 < quantile < 0.5:
        raise ValueError(f"quantile must be in (0, 0.5); got {quantile}")

    df = _restrict_to_covered(df)
    labelled = df[df["FERR"].notna()].copy()
    y_true_all = (labelled["FERR"] < ferritin_threshold).astype(int).to_numpy()

    rows: list[dict] = []
    for tag in _discover_model_tags(list(df.columns)):
        proba_col = f"y_pred_proba_{tag}"
        thr_col = f"used_threshold_{tag}"
        valid = labelled[proba_col].notna().to_numpy()
        proba_all = labelled[proba_col].to_numpy()
        if valid.sum() == 0:
            continue
        proba_valid = proba_all[valid]
        lo = np.quantile(proba_valid, quantile)
        hi = np.quantile(proba_valid, 1.0 - quantile)
        # Most-confident tails: lowest-q (sure negatives) + highest-q (sure
        # positives). Ties at the cut value are kept so the subset is never empty.
        confident = valid & ((proba_all <= lo) | (proba_all >= hi))

        y_true = y_true_all[confident]
        proba = proba_all[confident]
        n = int(confident.sum())
        n_pos = int(y_true.sum())

        auroc = np.nan
        auprc = np.nan
        if 0 < n_pos < n:
            auroc = float(roc_auc_score(y_true, proba))
            auprc = float(average_precision_score(y_true, proba))

        threshold = (
            float(labelled.loc[confident, thr_col].iloc[0])
            if thr_col in labelled.columns and n
            else np.nan
        )
        if np.isfinite(threshold):
            y_pred = (proba >= threshold).astype(int)
            cm = _threshold_metrics(y_true, y_pred)
            confusion = {k: cm[k] for k in ("sensitivity", "specificity", "ppv", "npv", "accuracy", "balanced_accuracy")}
            counts = {k: cm[k] for k in ("tp", "fp", "tn", "fn")}
        else:
            confusion = {k: np.nan for k in ("sensitivity", "specificity", "ppv", "npv", "accuracy", "balanced_accuracy")}
            counts = {k: 0 for k in ("tp", "fp", "tn", "fn")}

        rows.append(
            {
                "model": tag,
                "confident_quantile": quantile,
                "n": n,
                "positives": n_pos,
                "prevalence": n_pos / n if n else np.nan,
                "threshold": threshold,
                "auroc": auroc,
                "auprc": auprc,
                **confusion,
                **counts,
            }
        )

    return pd.DataFrame(rows)


def sweep_metrics_row(
    test_scored: pd.DataFrame,
    ferritin_threshold: float = 15.0,
    *,
    n_train: int,
    n_train_persons: int,
    train_frac: float,
    seed: int,
    model: str | None = None,
) -> pd.DataFrame:
    """One tidy metrics block for a single training-size-sweep experiment.

    Wraps :func:`compute_metrics` on a **test**-scored frame and prepends the sweep
    keys so the accumulated CSV can be pivoted into an AUPRC-vs-training-size plot.
    ``compute_metrics`` already provides ``auprc``/``auroc`` and the confusion
    metrics per auto-discovered model tag; when ``model`` is given, only that tag's
    row is kept.

    Parameters
    ----------
    test_scored
        Held-out test frame carrying the experiment's ``y_pred_proba_<tag>`` columns.
    ferritin_threshold
        Ferritin cut-off defining a positive sample.
    n_train, n_train_persons
        Realized training-subset size in samples (the plot x-axis) and persons.
    train_frac
        Fraction of the train pool used for this experiment.
    seed
        Subsample seed for this experiment.
    model
        Optional model tag to restrict the returned rows to.

    Returns
    -------
    pandas.DataFrame
        ``compute_metrics`` rows with leading ``seed``, ``train_frac``, ``n_train``,
        ``n_train_persons``, ``split`` columns. Empty if nothing scored.
    """
    m = compute_metrics(test_scored, ferritin_threshold)
    if m.empty:
        return m
    if model is not None:
        m = m[m["model"] == model].copy()
        if m.empty:
            return m
    m.insert(0, "split", "test")
    m.insert(0, "n_train_persons", int(n_train_persons))
    m.insert(0, "n_train", int(n_train))
    m.insert(0, "train_frac", float(train_frac))
    m.insert(0, "seed", int(seed))
    return m


def format_metrics_table(metrics: pd.DataFrame) -> str:
    """Render a metrics frame as a compact, fixed-precision text table."""
    show = metrics.copy()
    for col in _FLOAT_COLS:
        if col in show.columns:
            show[col] = show[col].map(lambda v: "  n/a" if pd.isna(v) else f"{v:.3f}")
    return show.to_string(index=False)

"""Fairness / subgroup evaluation for the external-validation cohorts.

This mirrors the INTERVAL ``subgroup_evaluation`` DVC stage but is designed to
run *inside a secure, non-networked validation-site VM* on the per-sample
predictions that :mod:`external_validation_package.validate_external` writes to
``external_validation_predictions_combined.csv``.

Target task
-----------
NAID detection: the analysis population is everyone with haemoglobin
``>= --hgb-min`` g/L (default 110, i.e. non-anaemic), and the positive class is
ferritin ``< --ferritin-threshold`` ug/L (default 30). ``y_true`` is derived
per row from the ``FERR`` column exactly as ``validate_external``'s NAID metrics
pass does.

Models compared
---------------
The three zero-shot models (EHR-CBC, HD-CBC, R-CBC/DeepCBC) and their locally
fine-tuned counterparts, auto-discovered from the ``y_pred_proba_<tag>`` columns
and split by the ``_finetuned`` tag suffix (same convention as
``irondeficiency/external_validation/style.py``). ``conventional_screening`` is
excluded by default.

Fairness groups
---------------
Supplied as a ``group_config`` dict, one entry per grouping dimension, e.g.::

    GROUP_CONFIG = {
        "Age": {
            "column_name": "age",
            "bins": [0, 25, 30, 35, 40, 200],          # numeric -> binned
            "nice_categories": ["<25", "25-29", "30-34", "35-39", "40+"],
        },
        "Ethnicity": {
            "column_name": "ethnicity",
            "categories": ["White", "Asian", "Black", "Other"],  # raw values, in order
            "nice_categories": ["White", "Asian", "Black", "Other"],
        },
        "Haemoglobinopathy": {
            "column_name": "has_hbopathy",
            "categories": [True, False],
            "nice_categories": ["yes", "no"],
        },
    }

Rows whose group value is missing (NaN) or not listed in ``categories`` are
excluded from that dimension's analysis. A dimension whose column is absent from
the dataframe (e.g. a site with no haemoglobinopathy labels) is skipped with a
warning, so the same config can be reused across sites.

Dependencies: numpy, pandas, scikit-learn, and (only for the optional
``--plots`` quick-look figures) matplotlib and seaborn. There is deliberately no
``fairlearn`` dependency -- the equalized-odds difference and per-group TPR/FPR
are computed directly (see :func:`compute_fairness_gaps`) -- and nothing is
imported from ``irondeficiency``, so the module can be copy-pasted onto a locked
down site VM as a single file.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

# --------------------------------------------------------------------------- #
# Conventions
# --------------------------------------------------------------------------- #
MODEL_ORDER = ["EHR-CBC", "HD-CBC", "R-CBC"]
VARIANT_ORDER = ["Zero-shot", "Fine-tuned"]
CONVENTIONAL_TAG = "conventional_screening"

# Default NAID definition for the antenatal cohort.
DEFAULT_FERRITIN_THRESHOLD = 30.0
DEFAULT_HGB_MIN = 110.0

# Keep subgroups with at least this many labelled, covered samples.
DEFAULT_MIN_GROUP_SIZE = 10

# Default (overridable) age binning for the younger antenatal cohorts.
DEFAULT_AGE_BINS = [0, 25, 30, 35, 40, 200]
DEFAULT_AGE_LABELS = ["<25", "25-29", "30-34", "35-39", "40+"]

FERR_COL = "FERR"
HGB_COL = "HGB_g_L"
COVERAGE_COL = "has_xn_sample"


def parse_model(tag: str) -> tuple[str, bool]:
    """Map a raw model tag to its ``(display_label, is_finetuned)``.

    Replicates ``irondeficiency.external_validation.style.parse_model`` so this
    module stays self-contained on a validation-site VM.

    Parameters
    ----------
    tag : str
        A ``y_pred_proba_<tag>`` model identifier (e.g.
        ``ferrlessthan15_..._standard_FBC_alltimepoints`` or
        ``deepcbc_ferr15_finetuned``).

    Returns
    -------
    tuple[str, bool]
        The paper display label (``"EHR-CBC"``, ``"HD-CBC"``, ``"R-CBC"``,
        ``"Conventional"``, or the raw tag if unrecognised) and whether the
        ``_finetuned`` suffix was present.
    """
    finetuned = tag.endswith("_finetuned")
    base = tag[: -len("_finetuned")] if finetuned else tag
    if "standard_FBC" in base:
        label = "EHR-CBC"
    elif "HD_FBC" in base:
        label = "HD-CBC"
    elif base.startswith("deepcbc"):
        label = "R-CBC"
    elif base == CONVENTIONAL_TAG:
        label = "Conventional"
    else:
        label = base
    return label, finetuned


def discover_models(df: pd.DataFrame, include_conventional: bool = False) -> list[dict]:
    """Enumerate scoreable models from the ``y_pred_proba_<tag>`` columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Combined predictions frame.
    include_conventional : bool, optional
        Whether to include the ``conventional_screening`` reference. Defaults to
        ``False`` (only the six ML models are compared).

    Returns
    -------
    list[dict]
        One dict per model with keys ``tag``, ``label``, ``finetuned``,
        ``variant``, ``proba_col`` and ``pred_col``, ordered by model then
        variant (all zero-shot, then all fine-tuned) to match the paper.
    """
    models = []
    for col in df.columns:
        if not col.startswith("y_pred_proba_"):
            continue
        tag = col[len("y_pred_proba_") :]
        label, finetuned = parse_model(tag)
        if label == "Conventional" and not include_conventional:
            continue
        models.append(
            {
                "tag": tag,
                "label": label,
                "finetuned": finetuned,
                "variant": "Fine-tuned" if finetuned else "Zero-shot",
                "proba_col": col,
                "pred_col": f"y_pred_{tag}",
            }
        )

    def _sort_key(m):
        label_rank = MODEL_ORDER.index(m["label"]) if m["label"] in MODEL_ORDER else len(MODEL_ORDER)
        variant_rank = VARIANT_ORDER.index(m["variant"])
        # variant is the primary sort so all zero-shot rows precede fine-tuned.
        return (variant_rank, label_rank)

    return sorted(models, key=_sort_key)


def prepare_cohort(
    df: pd.DataFrame,
    ferritin_threshold: float = DEFAULT_FERRITIN_THRESHOLD,
    hgb_min: float = DEFAULT_HGB_MIN,
    ferr_col: str = FERR_COL,
    hgb_col: str = HGB_COL,
) -> pd.DataFrame:
    """Restrict to the NAID analysis population and attach the binary label.

    The population is rows with a ferritin label and ``HGB >= hgb_min`` g/L
    (non-anaemic); the label is ``y_true = FERR < ferritin_threshold``. Rows are
    additionally restricted to CBC-covered samples when a
    ``has_xn_sample`` column is present and carries any ``False`` values (the
    combined CSV is normally already filtered, so this is only a safeguard).

    Parameters
    ----------
    df : pandas.DataFrame
        Combined predictions frame merged with the demographic columns.
    ferritin_threshold : float, optional
        Positive-class ferritin cut-off in ug/L (default 30).
    hgb_min : float, optional
        Minimum haemoglobin in g/L defining the non-anaemic population
        (default 110).
    ferr_col, hgb_col : str, optional
        Column names for ferritin and haemoglobin.

    Returns
    -------
    pandas.DataFrame
        Copy of the cohort with an added integer ``y_true`` column.
    """
    if ferr_col not in df.columns:
        raise ValueError(f"No '{ferr_col}' column; cannot derive NAID labels.")
    if hgb_col not in df.columns:
        raise ValueError(f"No '{hgb_col}' column; cannot apply the HGB >= {hgb_min} filter.")

    out = df.copy()
    if COVERAGE_COL in out.columns and (~out[COVERAGE_COL].fillna(True).astype(bool)).any():
        out = out[out[COVERAGE_COL].fillna(False).astype(bool)].copy()

    ferr = pd.to_numeric(out[ferr_col], errors="coerce")
    hgb = pd.to_numeric(out[hgb_col], errors="coerce")
    population = ferr.notna() & hgb.notna() & (hgb >= hgb_min)
    out = out.loc[population].copy()
    out["y_true"] = (pd.to_numeric(out[ferr_col], errors="coerce") < ferritin_threshold).astype(int)
    return out


def build_group_series(df: pd.DataFrame, spec: dict) -> pd.Series:
    """Turn one ``group_config`` entry into an ordered categorical Series.

    Parameters
    ----------
    df : pandas.DataFrame
        Cohort frame containing ``spec["column_name"]``.
    spec : dict
        A single grouping dimension. Either supply ``bins`` (numeric column cut
        into intervals labelled by ``nice_categories``) or ``categories`` (raw
        values kept, in order, and renamed to ``nice_categories``). Rows outside
        the bins/categories or missing become NaN.

    Returns
    -------
    pandas.Series
        Ordered categorical Series aligned to ``df.index``; excluded rows NaN.
    """
    col = spec["column_name"]
    nice = list(spec["nice_categories"])
    series = df[col]

    if "bins" in spec:
        bins = spec["bins"]
        if len(nice) != len(bins) - 1:
            raise ValueError(
                f"'{col}': {len(nice)} labels do not match {len(bins) - 1} bins "
                f"(bins={bins})."
            )
        grouped = pd.cut(
            pd.to_numeric(series, errors="coerce"),
            bins=bins,
            labels=nice,
            include_lowest=True,
            right=False,
        )
        return pd.Categorical(grouped, categories=nice, ordered=True)

    categories = list(spec["categories"])
    if len(nice) != len(categories):
        raise ValueError(
            f"'{col}': {len(nice)} nice_categories do not match {len(categories)} "
            "categories. Provide 'categories' as an ordered list parallel to "
            "'nice_categories' (a set does not preserve order)."
        )
    mapping = {raw: label for raw, label in zip(categories, nice)}
    mapped = series.map(mapping)
    return pd.Categorical(mapped, categories=nice, ordered=True)


def _false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    neg = y_true == 0
    n_neg = int(neg.sum())
    return float((y_pred[neg] == 1).sum() / n_neg) if n_neg else np.nan


def _sensitivity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    pos = y_true == 1
    n_pos = int(pos.sum())
    return float((y_pred[pos] == 1).sum() / n_pos) if n_pos else np.nan


def _specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    fpr = _false_positive_rate(y_true, y_pred)
    return 1.0 - fpr if np.isfinite(fpr) else np.nan


def _ppv(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    pred_pos = y_pred == 1
    n_pred_pos = int(pred_pos.sum())
    return float((y_true[pred_pos] == 1).sum() / n_pred_pos) if n_pred_pos else np.nan


def _model_mask(cohort: pd.DataFrame, model: dict) -> np.ndarray:
    """Rows where this model has both a probability and a hard prediction."""
    proba_col, pred_col = model["proba_col"], model["pred_col"]
    if proba_col not in cohort.columns or pred_col not in cohort.columns:
        return np.zeros(len(cohort), dtype=bool)
    return (cohort[proba_col].notna() & cohort[pred_col].notna()).to_numpy()


def wilson_halfwidth(k: int, n: int, z: float = 1.96) -> float:
    """95% Wilson-score half-width for a proportion ``k / n``.

    Parameters
    ----------
    k : int
        Number of successes (e.g. true positives when estimating sensitivity).
    n : int
        Number of trials the rate is estimated on (e.g. ``n_pos`` for
        sensitivity, ``n_neg`` for specificity). The precision of a rate is
        governed by *this* count, not by the subgroup total.
    z : float, optional
        Normal quantile (1.96 for 95%).

    Returns
    -------
    float
        Half-width of the two-sided Wilson interval, or NaN if ``n == 0``.
    """
    if n <= 0:
        return np.nan
    p = k / n
    denom = 1.0 + z**2 / n
    return (z * np.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2))) / denom


def subgroup_size_report(
    df: pd.DataFrame,
    group_config: dict,
    ferritin_threshold: float = DEFAULT_FERRITIN_THRESHOLD,
    hgb_min: float = DEFAULT_HGB_MIN,
) -> pd.DataFrame:
    """Model-independent per-subgroup event counts and rate-precision estimate.

    Run this *before* choosing ``min_group_size``: it needs only the NAID label
    and the demographic columns (no model predictions), and reports, per
    subgroup, the total ``n``, the class split (``n_pos`` / ``n_neg``), and the
    95% CI half-width you can expect on sensitivity (driven by ``n_pos``) and
    specificity (driven by ``n_neg``). ``min_class`` -- the smaller of the two --
    is the binding constraint and the sensible column to threshold on.

    The half-widths are evaluated at the least-favourable true rate of 0.5, so
    they are prevalence-independent and represent the *best* precision you could
    hope for at that class count (a real rate near 0 or 1 is tighter). They do
    not depend on any model, only on how many labelled events land in each cell.

    Parameters
    ----------
    df : pandas.DataFrame
        Combined predictions frame merged with the demographic columns.
    group_config : dict
        Grouping dimensions (see the module docstring).
    ferritin_threshold, hgb_min : float, optional
        NAID definition.

    Returns
    -------
    pandas.DataFrame
        One row per subgroup with ``n``, ``n_pos``, ``n_neg``, ``min_class``,
        ``prevalence``, ``sens_ci_halfwidth`` and ``spec_ci_halfwidth``.
    """
    cohort = prepare_cohort(df, ferritin_threshold=ferritin_threshold, hgb_min=hgb_min)
    y_true = cohort["y_true"].to_numpy().astype(int)

    rows = []
    for dimension, spec in group_config.items():
        if spec["column_name"] not in cohort.columns:
            continue
        group_series = pd.Series(build_group_series(cohort, spec), index=cohort.index)
        for name in group_series.cat.categories:
            g = (group_series == name).to_numpy()
            n = int(g.sum())
            if n == 0:
                continue
            n_pos = int(y_true[g].sum())
            n_neg = n - n_pos
            rows.append(
                {
                    "dimension": dimension,
                    "subgroup": str(name),
                    "n": n,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "min_class": min(n_pos, n_neg),
                    "prevalence": round(n_pos / n, 3) if n else np.nan,
                    # Worst-case (true rate 0.5) 95% half-width at that class count.
                    "sens_ci_halfwidth": round(wilson_halfwidth(n_pos / 2, n_pos), 3),
                    "spec_ci_halfwidth": round(wilson_halfwidth(n_neg / 2, n_neg), 3),
                }
            )
    return pd.DataFrame(rows)


def compute_subgroup_metrics(
    cohort: pd.DataFrame,
    model: dict,
    dimension: str,
    group_series: pd.Series,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> list[dict]:
    """Per-subgroup sensitivity / specificity / PPV / AUROC for one model.

    Parameters
    ----------
    cohort : pandas.DataFrame
        NAID cohort with ``y_true`` and the model's prediction columns.
    model : dict
        A model record from :func:`discover_models`.
    dimension : str
        Display name of the grouping dimension (e.g. ``"Age"``).
    group_series : pandas.Series
        Categorical group labels aligned to ``cohort`` (NaN = excluded).
    min_group_size : int, optional
        Minimum labelled, scored rows per subgroup to report.

    Returns
    -------
    list[dict]
        One record per retained subgroup.
    """
    mask = _model_mask(cohort, model)
    valid = mask & group_series.notna().to_numpy()
    if not valid.any():
        return []

    sub = cohort.loc[valid]
    groups = group_series[valid]
    y_true = sub["y_true"].to_numpy().astype(int)
    y_pred = sub[model["pred_col"]].to_numpy().astype(int)
    y_score = sub[model["proba_col"]].to_numpy().astype(float)

    records = []
    for name in [c for c in groups.cat.categories if (groups == c).any()]:
        g = (groups == name).to_numpy()
        n = int(g.sum())
        if n < min_group_size:
            continue
        gt, gp, gs = y_true[g], y_pred[g], y_score[g]
        auroc = roc_auc_score(gt, gs) if len(np.unique(gt)) == 2 else np.nan
        records.append(
            {
                "dimension": dimension,
                "subgroup": str(name),
                "model": model["label"],
                "variant": model["variant"],
                "n": n,
                "n_pos": int(gt.sum()),
                "sensitivity": _sensitivity(gt, gp),
                "specificity": _specificity(gt, gp),
                "ppv": _ppv(gt, gp),
                "auroc": auroc,
            }
        )
    return records


def _confusion_labels(y_true: np.ndarray, y_pred: np.ndarray) -> list:
    """Two-element ``labels`` list for the confusion matrix, positive class last.

    Faithful port of ``fairlearn.metrics._base_metrics.
    _get_labels_for_confusion_matrix`` for the binary ``pos_label=None`` case
    (values restricted to a subset of {0, 1}). Forces exactly two labels even
    when only one class is present, which is how fairlearn keeps a single-class
    subgroup's TPR/FPR well-defined (0.0 or 1.0) rather than raising.
    """
    unique = list(np.unique(np.vstack((y_true, y_pred))))
    if not frozenset([0, 1]).issuperset(unique):
        raise ValueError(f"Binary labels expected (subset of {{0, 1}}); got {unique}.")
    pos_label = 1
    if len(unique) == 1:
        if unique[0] == pos_label:
            unique = [np.iinfo(np.int64).min, pos_label]
        else:
            unique.append(pos_label)
    elif len(unique) == 2 and pos_label == unique[0]:
        unique = list(reversed(unique))
    return unique


def _fairlearn_tpr_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Per-group (TPR, FPR) exactly as fairlearn's ``true/false_positive_rate``.

    Uses ``sklearn.metrics.confusion_matrix(..., normalize="true")`` over the
    two forced labels, so an all-negative subgroup yields ``TPR=0`` (not NaN)
    and an all-positive subgroup yields ``FPR=0`` -- the fairlearn convention
    the INTERVAL ``subgroup_evaluation`` stage relies on.
    """
    labels = _confusion_labels(y_true, y_pred)
    tnr, fpr, fnr, tpr = confusion_matrix(
        y_true, y_pred, labels=labels, normalize="true"
    ).ravel()
    return float(tpr), float(fpr)


def compute_fairness_gaps(
    cohort: pd.DataFrame,
    model: dict,
    dimension: str,
    group_series: pd.Series,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> dict | None:
    """TPR / FPR gaps and equalized-odds difference across subgroups.

    Only subgroups with at least ``min_group_size`` scored rows contribute, and
    at least two such subgroups must remain. Per-group TPR/FPR follow the
    fairlearn convention (:func:`_fairlearn_tpr_fpr`); each gap is the
    between-group range (max minus min), and the equalized-odds difference is the
    larger of the two ranges -- identical to
    ``fairlearn.metrics.equalized_odds_difference`` with its defaults
    (``method="between_groups"``, ``agg="worst_case"``), verified numerically.

    Returns
    -------
    dict or None
        Summary record, or ``None`` if fewer than two eligible subgroups.
    """
    mask = _model_mask(cohort, model)
    valid = mask & group_series.notna().to_numpy()
    if not valid.any():
        return None

    sub = cohort.loc[valid]
    groups = pd.Series(group_series[valid].astype(str).to_numpy(), index=sub.index)
    counts = groups.value_counts()
    keep = counts[counts >= min_group_size].index
    keep_mask = groups.isin(keep).to_numpy()
    if keep_mask.sum() == 0 or groups[keep_mask].nunique() < 2:
        return None

    y_true = sub["y_true"].to_numpy().astype(int)[keep_mask]
    y_pred = sub[model["pred_col"]].to_numpy().astype(int)[keep_mask]
    sensitive = groups.to_numpy()[keep_mask]

    tprs, fprs = [], []
    for name in np.unique(sensitive):
        g = sensitive == name
        tpr, fpr = _fairlearn_tpr_fpr(y_true[g], y_pred[g])
        tprs.append(tpr)
        fprs.append(fpr)

    # Between-group range; pandas max/min skip any NaN, as fairlearn's does.
    tpr_gap = float(pd.Series(tprs).max() - pd.Series(tprs).min())
    fpr_gap = float(pd.Series(fprs).max() - pd.Series(fprs).min())
    eod = float(np.nanmax([tpr_gap, fpr_gap]))
    driven_by = "TPR" if (np.nan_to_num(tpr_gap, nan=-1) >= np.nan_to_num(fpr_gap, nan=-1)) else "FPR"
    return {
        "dimension": dimension,
        "model": model["label"],
        "variant": model["variant"],
        "n_total": int(keep_mask.sum()),
        "n_groups": int(pd.Series(sensitive).nunique()),
        "tpr_gap": round(tpr_gap, 3),
        "fpr_gap": round(fpr_gap, 3),
        "equalized_odds_diff": round(eod, 3),
        "driven_by": driven_by,
    }


def run_fairness_analysis(
    df: pd.DataFrame,
    group_config: dict,
    ferritin_threshold: float = DEFAULT_FERRITIN_THRESHOLD,
    hgb_min: float = DEFAULT_HGB_MIN,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    include_conventional: bool = False,
    restrict_to_common_eval: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full subgroup / fairness analysis over all models and dimensions.

    Parameters
    ----------
    df : pandas.DataFrame
        Combined predictions frame merged with the demographic columns named in
        ``group_config``.
    group_config : dict
        Grouping dimensions (see the module docstring). Dimensions whose column
        is absent are skipped with a warning.
    ferritin_threshold, hgb_min : float, optional
        NAID definition (positive class ferritin cut-off; non-anaemic HGB floor).
    min_group_size : int, optional
        Minimum scored rows per subgroup.
    include_conventional : bool, optional
        Include the ``conventional_screening`` reference model.
    restrict_to_common_eval : bool, optional
        If ``True``, restrict *every* model to the rows scored by all discovered
        models (i.e. the fine-tuned held-out test set), giving a strict
        apples-to-apples comparison at the cost of sample size. Defaults to
        ``False`` -- each model is evaluated on its own scored rows, matching the
        ``validate_external`` metrics convention (zero-shot on the full cohort,
        fine-tuned on the held-out test split).

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        ``(subgroup_metrics, fairness_summary)`` tidy long-form tables.
    """
    cohort = prepare_cohort(df, ferritin_threshold=ferritin_threshold, hgb_min=hgb_min)
    models = discover_models(cohort, include_conventional=include_conventional)
    if not models:
        raise ValueError("No 'y_pred_proba_<tag>' model columns found.")

    print(f"NAID cohort: {len(cohort)} rows (HGB >= {hgb_min:g} g/L, FERR labelled), "
          f"{int(cohort['y_true'].sum())} positive (FERR < {ferritin_threshold:g}).")
    print("Models discovered:")
    for m in models:
        n_scored = int(_model_mask(cohort, m).sum())
        print(f"  - {m['label']:<8} {m['variant']:<10} (tag={m['tag']}, n_scored={n_scored})")

    if restrict_to_common_eval:
        common = np.ones(len(cohort), dtype=bool)
        for m in models:
            common &= _model_mask(cohort, m)
        cohort = cohort.loc[common].copy()
        print(f"Restricted to common evaluation set: {len(cohort)} rows scored by all models.")

    subgroup_records: list[dict] = []
    fairness_records: list[dict] = []
    for dimension, spec in group_config.items():
        if spec["column_name"] not in cohort.columns:
            print(f"[skip] dimension '{dimension}': column "
                  f"'{spec['column_name']}' not present at this site.")
            continue
        group_series = pd.Series(build_group_series(cohort, spec), index=cohort.index)
        n_labelled = int(group_series.notna().sum())
        print(f"[ok]   dimension '{dimension}': {n_labelled}/{len(cohort)} rows labelled.")
        for model in models:
            subgroup_records.extend(
                compute_subgroup_metrics(
                    cohort, model, dimension, group_series, min_group_size
                )
            )
            gaps = compute_fairness_gaps(
                cohort, model, dimension, group_series, min_group_size
            )
            if gaps is not None:
                fairness_records.append(gaps)

    subgroup_df = pd.DataFrame(subgroup_records)
    fairness_df = pd.DataFrame(fairness_records)
    return subgroup_df, fairness_df


def print_tables(subgroup_df: pd.DataFrame, fairness_df: pd.DataFrame) -> None:
    """Print both tidy tables in a screenshot-friendly fixed-width layout."""
    float_cols_sub = ["sensitivity", "specificity", "ppv", "auroc"]
    with pd.option_context(
        "display.max_rows", None, "display.width", 200, "display.max_columns", None
    ):
        print("\n" + "=" * 78)
        print("PER-SUBGROUP METRICS (NAID: FERR < threshold within HGB >= floor)")
        print("=" * 78)
        if subgroup_df.empty:
            print("(no subgroups met the minimum size)")
        else:
            disp = subgroup_df.copy()
            disp[float_cols_sub] = disp[float_cols_sub].round(3)
            for dim in disp["dimension"].unique():
                print(f"\n--- {dim} ---")
                block = disp[disp["dimension"] == dim].drop(columns=["dimension"])
                print(block.to_string(index=False))

        print("\n" + "=" * 78)
        print("FAIRNESS GAPS (across subgroups with n >= min_group_size)")
        print("=" * 78)
        if fairness_df.empty:
            print("(no dimension had >= 2 eligible subgroups)")
        else:
            print(fairness_df.to_string(index=False))


def quick_plots(
    subgroup_df: pd.DataFrame,
    fairness_df: pd.DataFrame,
    out_dir: Path | None = None,
) -> None:
    """Render rough matplotlib figures for on-VM visual inspection only.

    These are deliberately unstyled: the publication figures are rebuilt off the
    tidy tables. Saves PNGs to ``out_dir`` when given, otherwise shows them.
    """
    import matplotlib

    if out_dir is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    metric_cols = ["sensitivity", "specificity", "ppv", "auroc"]
    variant_hatch = {"Zero-shot": "", "Fine-tuned": "//"}

    for dim in subgroup_df["dimension"].unique():
        block = subgroup_df[subgroup_df["dimension"] == dim]
        subgroups = list(dict.fromkeys(block["subgroup"]))
        series = list(dict.fromkeys(zip(block["model"], block["variant"])))
        x = np.arange(len(subgroups), dtype=float)
        width = 0.8 / max(len(series), 1)

        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for ax, metric in zip(axes.ravel(), metric_cols):
            for j, (model, variant) in enumerate(series):
                sel = block[(block["model"] == model) & (block["variant"] == variant)]
                lut = dict(zip(sel["subgroup"], sel[metric]))
                vals = [lut.get(s, np.nan) for s in subgroups]
                ax.bar(
                    x + (j - (len(series) - 1) / 2) * width,
                    vals,
                    width=width,
                    label=f"{model} · {variant}",
                    hatch=variant_hatch.get(variant, ""),
                    edgecolor="white",
                )
            ax.set_xticks(x)
            ax.set_xticklabels(subgroups, rotation=0)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(metric)
        axes.ravel()[0].legend(fontsize=7, ncol=2, loc="lower left")
        fig.suptitle(f"Subgroup metrics — {dim}")
        fig.tight_layout()
        if out_dir is not None:
            fig.savefig(Path(out_dir) / f"fairness_subgroup_{dim.lower()}.png", dpi=140)
            plt.close(fig)

    if not fairness_df.empty:
        pivot = fairness_df.assign(
            model_variant=lambda d: d["model"] + "\n" + d["variant"]
        ).pivot(index="dimension", columns="model_variant", values="equalized_odds_diff")
        fig, ax = plt.subplots(figsize=(1.2 * pivot.shape[1] + 2, 0.7 * pivot.shape[0] + 2))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap="coolwarm",
            vmin=0,
            vmax=0.5,
            cbar_kws={"shrink": 0.7},
            ax=ax,
        )
        ax.set_title("Equalized-odds difference")
        ax.set_xlabel("")
        ax.set_ylabel("")
        fig.tight_layout()
        if out_dir is not None:
            fig.savefig(Path(out_dir) / "fairness_eqodds_heatmap.png", dpi=140)
            plt.close(fig)

    if out_dir is None:
        plt.show()


# --------------------------------------------------------------------------- #
# Default group config -- EDIT the column names / categories to match the site
# --------------------------------------------------------------------------- #
GROUP_CONFIG: dict = {
    "Age": {
        "column_name": "age",
        "bins": DEFAULT_AGE_BINS,
        "nice_categories": DEFAULT_AGE_LABELS,
    },
    "Ethnicity": {
        "column_name": "ethnicity",
        # Replace with the site's raw values, in the order you want them plotted.
        "categories": ["White", "Asian", "Black", "Other"],
        "nice_categories": ["White", "Asian", "Black", "Other"],
    },
    "Haemoglobinopathy": {
        "column_name": "has_hbopathy",
        "categories": [True, False],
        "nice_categories": ["yes", "no"],
    },
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--predictions-csv",
        required=True,
        help="external_validation_predictions_combined.csv from validate_external.",
    )
    p.add_argument(
        "--demographics-csv",
        default=None,
        help="Optional CSV with age/ethnicity/haemoglobinopathy to left-merge "
        "onto the predictions (on --merge-key). Omit if the predictions CSV "
        "already carries those columns.",
    )
    p.add_argument("--merge-key", default="Sample No.", help="Join key for the demographics merge.")
    p.add_argument("--ferritin-threshold", type=float, default=DEFAULT_FERRITIN_THRESHOLD)
    p.add_argument("--hgb-min", type=float, default=DEFAULT_HGB_MIN)
    p.add_argument("--min-group-size", type=int, default=DEFAULT_MIN_GROUP_SIZE)
    p.add_argument("--include-conventional", action="store_true")
    p.add_argument(
        "--restrict-to-common-eval",
        action="store_true",
        help="Evaluate every model on the rows scored by all models "
        "(the fine-tuned held-out test set) for a strict comparison.",
    )
    p.add_argument("--output-dir", default=".", help="Where to write the tidy CSVs.")
    p.add_argument("--plots", action="store_true", help="Also save rough inspection PNGs.")
    p.add_argument(
        "--group-config",
        default=None,
        help="Optional python-literal dict overriding the built-in GROUP_CONFIG.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.predictions_csv, low_memory=False)
    if args.demographics_csv:
        demo = pd.read_csv(args.demographics_csv, low_memory=False)
        df[args.merge_key] = df[args.merge_key].astype(str)
        demo[args.merge_key] = demo[args.merge_key].astype(str)
        df = df.merge(demo, on=args.merge_key, how="left")

    group_config = ast.literal_eval(args.group_config) if args.group_config else GROUP_CONFIG

    subgroup_df, fairness_df = run_fairness_analysis(
        df,
        group_config,
        ferritin_threshold=args.ferritin_threshold,
        hgb_min=args.hgb_min,
        min_group_size=args.min_group_size,
        include_conventional=args.include_conventional,
        restrict_to_common_eval=args.restrict_to_common_eval,
    )
    print_tables(subgroup_df, fairness_df)

    subgroup_df.to_csv(out_dir / "fairness_subgroup_metrics.csv", index=False)
    fairness_df.to_csv(out_dir / "fairness_gaps.csv", index=False)
    print(f"\nWrote {out_dir / 'fairness_subgroup_metrics.csv'} and "
          f"{out_dir / 'fairness_gaps.csv'}.")

    if args.plots:
        quick_plots(subgroup_df, fairness_df, out_dir=out_dir)
        print(f"Wrote inspection PNGs to {out_dir}.")


if __name__ == "__main__":
    main()

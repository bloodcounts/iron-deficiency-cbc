"""SHAP waterfall plots for the XGBoost models (EHR-CBC + HD-CBC), for debugging.

Both tabular models bundled with the package are XGBoost classifiers wrapped in
``CalibratedClassifierCV(FrozenEstimator(xgb), method="sigmoid")``. The raw
booster therefore lives *inside* the bundled pickle, and ``shap.TreeExplainer``
with the default ``feature_perturbation="tree_path_dependent"`` needs no
background dataset -- the base value is recovered from the tree cover weights.
That means a validation site can regenerate per-sample attributions purely from
the artefacts it already holds, with nothing extra transferred in.

This module is a *debugging* aid (e.g. comparing why the EHR-CBC model decides
differently on an external pregnancy cohort versus INTERVAL). Attributions are
in the uncalibrated XGBoost **margin (log-odds)** space, which is the cleaner
view for inspecting additive feature contributions. Waterfall plots label every
displayed feature with its name and value so clinical knowledge can be applied
directly; styling is otherwise left at SHAP's defaults (debugging, not
publication).

For each model we render waterfall plots for a handful of correct and a handful
of wrong predictions, balanced across the two ferritin classes:

    * true positives  (predicted ID,     FERR <  threshold)
    * true negatives  (predicted not-ID, FERR >= threshold)
    * false positives (predicted ID,     FERR >= threshold)
    * false negatives (predicted not-ID, FERR <  threshold)

with ``n_per_group`` samples drawn from each (default 5 -> 10 correct + 10
wrong). Plots land in ``<output_dir>/waterfall_plots/<model_tag>/``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

# Saving to PNG on a headless validation VM; do not override an interactive
# backend the caller may already have selected.
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from external_validation_package.feature_extract.merge_features import (  # noqa: E402
    align_to_model_features,
)
from external_validation_package.inference.predict import (  # noqa: E402
    _get_feature_names,
    _load_feature_names_fallback,
    load_model,
    unwrap_xgb as _unwrap_xgb,
)

_logger = logging.getLogger(__name__)

# Confusion-matrix cells, grouped into the "correct" and "wrong" halves the
# caller asked for. Each maps to a (predicted_positive, label_positive) pair.
_GROUPS: dict[str, tuple[int, int]] = {
    "true_positive": (1, 1),
    "true_negative": (0, 0),
    "false_positive": (1, 0),
    "false_negative": (0, 1),
}
_CORRECT_GROUPS = ("true_positive", "true_negative")
_WRONG_GROUPS = ("false_positive", "false_negative")


def _sanitize(text: object) -> str:
    """Make a Sample No. safe to use inside a filename."""
    s = str(text)
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in s)


def generate_waterfall_plots(
    df: pd.DataFrame,
    model_path: Path,
    output_dir: Path,
    *,
    model_tag: str,
    ferritin_threshold: float,
    n_per_group: int = 5,
    max_display: int = 20,
    random_state: int = 7,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Render SHAP waterfall plots for sampled correct/wrong predictions.

    Restricts to CBC-matched, ferritin-labelled rows (using the ``has_xn_sample``
    marker when present), classifies each into one of the four confusion-matrix
    cells, samples up to ``n_per_group`` rows from each, and writes one waterfall
    plot per sampled row to ``<output_dir>/waterfall_plots/<model_tag>/``.

    Parameters
    ----------
    df
        Predictions frame carrying the model feature columns, the per-model
        ``y_pred_<model_tag>`` / ``y_pred_proba_<model_tag>`` columns, a ``FERR``
        ferritin label and (ideally) the ``has_xn_sample`` marker.
    model_path
        Path to the bundled calibrated XGBoost pickle.
    output_dir
        Run output directory; the ``waterfall_plots/<model_tag>/`` tree is
        created beneath it.
    model_tag
        Short model identifier (e.g. the standard/HD key) used both to find the
        prediction columns and to name the output subfolder.
    ferritin_threshold
        Positive-class cut-off; ``y_true = FERR < ferritin_threshold``.
    n_per_group
        Samples drawn from each confusion-matrix cell (default 5).
    max_display
        Maximum number of named features shown per waterfall before the rest are
        collapsed into a single "other features" row (default 20).
    random_state
        Seed for reproducible sampling.
    logger
        Optional logger; falls back to the module logger.

    Returns
    -------
    dict or None
        Summary of what was written (counts per group, output directory), or
        ``None`` when the pass was skipped (no label, missing prediction column,
        or no eligible rows).
    """
    log = logger or _logger
    pred_col = f"y_pred_{model_tag}"
    if pred_col not in df.columns:
        log.info(
            "Waterfall plots [%s]: no %s column; skipping.", model_tag, pred_col
        )
        return None
    if "FERR" not in df.columns or not df["FERR"].notna().any():
        log.info("Waterfall plots [%s]: no ferritin label; skipping.", model_tag)
        return None

    # Restrict to CBC-matched labelled rows so all-NaN metadata-only samples
    # cannot be picked (consistent with the metrics gate).
    eligible = df
    if "has_xn_sample" in df.columns:
        eligible = eligible[eligible["has_xn_sample"]]
    eligible = eligible[eligible["FERR"].notna() & eligible[pred_col].notna()]
    if eligible.empty:
        log.info(
            "Waterfall plots [%s]: no CBC-matched labelled rows; skipping.",
            model_tag,
        )
        return None

    label = (eligible["FERR"] < ferritin_threshold).astype(int)
    pred = eligible[pred_col].astype(int)

    rng = np.random.default_rng(random_state)
    selected: dict[str, list] = {}
    for group, (want_pred, want_label) in _GROUPS.items():
        idx = eligible.index[(pred == want_pred) & (label == want_label)]
        if len(idx) == 0:
            selected[group] = []
            continue
        take = min(n_per_group, len(idx))
        selected[group] = list(rng.choice(np.asarray(idx), size=take, replace=False))

    chosen_index = [i for ids in selected.values() for i in ids]
    if not chosen_index:
        log.info(
            "Waterfall plots [%s]: no rows matched any confusion cell; skipping.",
            model_tag,
        )
        return None

    # Resolve features and the raw booster from the calibrated pickle.
    model = load_model(model_path)
    feats = _get_feature_names(model) or _load_feature_names_fallback(model_path)
    if not feats:
        log.warning(
            "Waterfall plots [%s]: could not resolve feature names; skipping.",
            model_tag,
        )
        return None
    xgb = _unwrap_xgb(model)

    import shap  # imported lazily so the package loads without shap installed

    subset = df.loc[chosen_index]
    aligned = align_to_model_features(subset, feats)
    # Keep a DataFrame so the Explanation carries feature names automatically.
    x_sel = aligned[feats].astype("float32")

    explainer = shap.TreeExplainer(xgb)  # tree_path_dependent: no background data
    explanation = explainer(x_sel)  # Explanation in margin (log-odds) space
    # Binary XGBoost gives a single-output Explanation; guard for the multi-output
    # (3D values) form and keep the positive class.
    if getattr(explanation.values, "ndim", 2) == 3:
        explanation = explanation[..., 1]
    explanation.feature_names = feats

    plots_dir = output_dir / "waterfall_plots" / model_tag
    plots_dir.mkdir(parents=True, exist_ok=True)

    proba_col = f"y_pred_proba_{model_tag}"
    pos = {i: k for k, i in enumerate(chosen_index)}  # row index -> position in x_sel
    written = 0
    counts: dict[str, int] = {}
    for group, ids in selected.items():
        counts[group] = 0
        for n, row_idx in enumerate(ids):
            k = pos[row_idx]
            row = subset.loc[row_idx]
            sample_no = _sanitize(row.get("Sample No.", row_idx))
            ferr = row.get("FERR", float("nan"))
            proba = row.get(proba_col, float("nan"))
            try:
                plt.figure()
                shap.plots.waterfall(
                    explanation[k], max_display=max_display, show=False
                )
                fig = plt.gcf()
                fig.suptitle(
                    f"{model_tag} | {group} | sample {sample_no} | "
                    f"FERR={ferr:.1f} | p={proba:.3f}",
                    fontsize=8,
                )
                fname = f"{group}_{n:02d}_sample_{sample_no}.png"
                fig.savefig(plots_dir / fname, bbox_inches="tight", dpi=150)
                plt.close(fig)
                written += 1
                counts[group] += 1
            except Exception as exc:  # never let a debug plot kill the run
                plt.close("all")
                log.warning(
                    "Waterfall plots [%s]: failed for sample %s (%s): %s",
                    model_tag, sample_no, group, exc,
                )

    log.info(
        "Waterfall plots [%s]: wrote %d plots to %s (TP=%d TN=%d FP=%d FN=%d).",
        model_tag,
        written,
        plots_dir,
        counts.get("true_positive", 0),
        counts.get("true_negative", 0),
        counts.get("false_positive", 0),
        counts.get("false_negative", 0),
    )
    return {
        "model_tag": model_tag,
        "ferritin_threshold": ferritin_threshold,
        "n_per_group": n_per_group,
        "n_written": written,
        "counts": counts,
        "n_correct": counts.get("true_positive", 0) + counts.get("true_negative", 0),
        "n_wrong": counts.get("false_positive", 0) + counts.get("false_negative", 0),
        "output_dir": str(plots_dir.resolve()),
    }

"""Global SHAP summary + dependence plots for the XGBoost models (debugging).

The companion to :mod:`external_validation_package.inference.shap_waterfall`:
where the waterfall pass explains a handful of *individual* predictions, this
pass aggregates SHAP attributions across the **whole eligible cohort**, giving
the global view of how every feature -- subject sex and all standard EHR-CBC
features -- drives the model.

As with the waterfall pass, the bundled models are XGBoost wrapped in
``CalibratedClassifierCV(FrozenEstimator(xgb))``, so ``shap.TreeExplainer`` with
the default ``feature_perturbation="tree_path_dependent"`` recovers attributions
from the booster's cover weights with **no background data and no labels**. This
makes the summary intrinsic to the model: it does not depend on the (absent)
training distribution. Attributions are in the uncalibrated XGBoost **margin
(log-odds)** space.

Outputs land in ``<output_dir>/shap_summary/<model_tag>/``:

    * ``beeswarm.png`` -- per-feature attribution spread across the cohort
      (high/low feature value colouring) for the top features.
    * ``mean_abs_bar.png`` -- global feature importance as mean |SHAP|.
    * ``dependence/<feature>.png`` -- for each top feature, its SHAP value
      against its value, coloured by subject sex (Male/Female). This reveals
      non-linear thresholds across the population and any sex-specific shift in
      how a feature drives the model.

Note: the SHAP values are computed over the *external* cohort's feature values,
so the beeswarm/dependence shapes are specific to this site; the mean|SHAP|
ranking is dominated by the model's structure but is still cohort-weighted.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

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


def _sanitize(text: object) -> str:
    """Make a feature name safe to use inside a filename."""
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(text))


def generate_shap_summary(
    df: pd.DataFrame,
    model_path: Path,
    output_dir: Path,
    *,
    model_tag: str,
    top_features: int = 12,
    max_display: int = 20,
    max_samples: int = 2000,
    color_by: str = "subject_gender",
    random_state: int = 7,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Render global SHAP summary (beeswarm + bar) and dependence plots.

    Parameters
    ----------
    df
        Predictions frame carrying the model feature columns and (ideally) the
        ``has_xn_sample`` marker used to restrict to CBC-matched rows.
    model_path
        Path to the bundled calibrated XGBoost pickle.
    output_dir
        Run output directory; ``shap_summary/<model_tag>/`` is created beneath.
    model_tag
        Short model identifier used to name the output subfolder.
    top_features
        Number of features (ranked by mean |SHAP|) for which a dependence plot
        is rendered (default 12).
    max_display
        Maximum number of features shown on the beeswarm/bar plots (default 20).
    max_samples
        Cap on the number of rows fed to the explainer for tractability; rows
        are randomly subsampled above this (default 2000).
    color_by
        Metadata column used to colour the dependence plots (default
        ``"subject_gender"`` -- Male/Female). Sourced from ``df`` (not the model
        feature matrix), so it works even when sex is not a model feature. Falls
        back to SHAP's automatically chosen interacting feature when the column
        is absent or carries no recognisable sex encoding.
    random_state
        Seed for reproducible subsampling.
    logger
        Optional logger; falls back to the module logger.

    Returns
    -------
    dict or None
        Summary of what was written (top features by mean |SHAP|, output
        paths), or ``None`` when the pass was skipped or could not run.
    """
    log = logger or _logger

    # Restrict to CBC-matched rows so all-NaN metadata-only samples cannot
    # dominate the attribution distribution (consistent with the metrics gate).
    eligible = df
    if "has_xn_sample" in df.columns:
        eligible = eligible[eligible["has_xn_sample"]]
    if eligible.empty:
        log.info("SHAP summary [%s]: no CBC-matched rows; skipping.", model_tag)
        return None

    model = load_model(model_path)
    feats = _get_feature_names(model) or _load_feature_names_fallback(model_path)
    if not feats:
        log.warning(
            "SHAP summary [%s]: could not resolve feature names; skipping.", model_tag
        )
        return None
    xgb = _unwrap_xgb(model)

    if len(eligible) > max_samples:
        eligible = eligible.sample(n=max_samples, random_state=random_state)

    aligned = align_to_model_features(eligible, feats)
    x_sel = aligned[feats].astype("float32")

    import shap  # imported lazily so the package loads without shap installed

    explainer = shap.TreeExplainer(xgb)  # tree_path_dependent: no background data
    explanation = explainer(x_sel)  # Explanation in margin (log-odds) space
    if getattr(explanation.values, "ndim", 2) == 3:
        explanation = explanation[..., 1]
    explanation.feature_names = feats

    plots_dir = output_dir / "shap_summary" / model_tag
    plots_dir.mkdir(parents=True, exist_ok=True)

    # --- Global beeswarm + mean|SHAP| bar ---
    try:
        plt.figure()
        shap.plots.beeswarm(explanation, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.suptitle(f"{model_tag}: SHAP beeswarm (n={len(x_sel)})", fontsize=9)
        fig.savefig(plots_dir / "beeswarm.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
    except Exception as exc:
        plt.close("all")
        log.warning("SHAP summary [%s]: beeswarm failed (%s).", model_tag, exc)

    try:
        plt.figure()
        shap.plots.bar(explanation, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.suptitle(f"{model_tag}: mean |SHAP| (n={len(x_sel)})", fontsize=9)
        fig.savefig(plots_dir / "mean_abs_bar.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
    except Exception as exc:
        plt.close("all")
        log.warning("SHAP summary [%s]: bar plot failed (%s).", model_tag, exc)

    # Global ranking by mean |SHAP|.
    mean_abs = np.abs(np.asarray(explanation.values)).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    ranked = [(str(feats[i]), float(mean_abs[i])) for i in order]

    # --- Per-feature dependence plots, coloured by sex ---
    # Sex is binary, so a two-colour Male/Female scatter (with a legend) is
    # clearer than SHAP's continuous colourbar. Sex is read from the metadata
    # column (which aligns positionally with x_sel) rather than the feature
    # matrix, so it works even for models that do not use sex as a feature. When
    # the column is absent we fall back to SHAP's auto-chosen interacting feature.
    dep_dir = plots_dir / "dependence"
    dep_dir.mkdir(parents=True, exist_ok=True)
    shap_values = np.asarray(explanation.values)

    sex_masks: tuple[np.ndarray, np.ndarray] | None = None
    if color_by in eligible.columns:
        from external_validation_package.inference.predict import _sex_masks

        is_f, is_m = _sex_masks(eligible[color_by])
        if bool(is_f.any()) or bool(is_m.any()):
            sex_masks = (np.asarray(is_f), np.asarray(is_m))
    if sex_masks is None:
        log.info(
            "SHAP summary [%s]: no usable '%s' column; dependence plots fall back "
            "to the auto-selected interacting feature.", model_tag, color_by,
        )

    n_dep = 0
    for feat, _imp in ranked[:top_features]:
        try:
            if sex_masks is not None:
                is_f, is_m = sex_masks
                unknown = ~(is_f | is_m)
                xv = x_sel[feat].to_numpy()
                sv = shap_values[:, feats.index(feat)]
                fig, ax = plt.subplots(figsize=(6, 4))
                if unknown.any():
                    ax.scatter(xv[unknown], sv[unknown], s=14, alpha=0.6,
                               c="lightgray", label="unknown")
                ax.scatter(xv[is_m], sv[is_m], s=14, alpha=0.75, c="#1f77b4",
                           label="Male")
                ax.scatter(xv[is_f], sv[is_f], s=14, alpha=0.75, c="#d62728",
                           label="Female")
                ax.axhline(0.0, color="0.8", linewidth=0.8, zorder=0)
                ax.set_xlabel(feat)
                ax.set_ylabel(f"SHAP value for {feat}")
                ax.set_title(f"{model_tag}: {feat}", fontsize=8)
                ax.legend(title="sex", fontsize=7)
            else:
                plt.figure()
                shap.dependence_plot(
                    feat, shap_values, x_sel, interaction_index="auto", show=False
                )
                fig = plt.gcf()
            fig.savefig(dep_dir / f"{_sanitize(feat)}.png", bbox_inches="tight", dpi=150)
            plt.close(fig)
            n_dep += 1
        except Exception as exc:
            plt.close("all")
            log.warning(
                "SHAP summary [%s]: dependence plot failed for %s (%s).",
                model_tag, feat, exc,
            )

    log.info(
        "SHAP summary [%s]: n=%d rows; wrote beeswarm + bar + %d dependence plots "
        "to %s. Top: %s",
        model_tag, len(x_sel), n_dep, plots_dir,
        ", ".join(f"{f}={v:.3g}" for f, v in ranked[:5]),
    )
    return {
        "model_tag": model_tag,
        "n_rows": int(len(x_sel)),
        "output_dir": str(plots_dir.resolve()),
        "n_dependence_plots": n_dep,
        "top_features_mean_abs_shap": [
            {"feature": f, "mean_abs_shap": v} for f, v in ranked[:top_features]
        ],
    }

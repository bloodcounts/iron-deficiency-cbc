"""XGBoost split-threshold inspection for the tabular models (debugging).

This pass is *purely model-intrinsic*: it reads the learned tree structure
straight from the booster, so it needs **no data and no labels** -- it describes
what the model *is*, independent of any cohort. For each feature it aggregates
the split points the model actually learned, weighted by ``Gain`` (how much each
split improved the training objective) and ``Cover`` (how many samples each split
touched). This anchors any clinical threshold claim (e.g. "the EHR-CBC model
splits MCV near 80 fL") in the trees themselves rather than inferring it from
local SHAP attributions, which can be noisy for correlated CBC features.

Because the bundled models are XGBoost classifiers wrapped in
``CalibratedClassifierCV(FrozenEstimator(xgb))``, the raw booster is recovered
with :func:`~external_validation_package.inference.predict.unwrap_xgb`.

Outputs land in ``<output_dir>/tree_splits/``:

    * ``<model_tag>_split_summary.csv`` -- one row per feature with the split
      count, total/mean gain and cover, and the (unweighted and gain-weighted)
      distribution of split thresholds.
    * ``<model_tag>/<feature>_splits.png`` -- a split-threshold histogram for
      each of the top features by total gain.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from external_validation_package.inference.predict import (  # noqa: E402
    _get_feature_names,
    _load_feature_names_fallback,
    load_model,
    unwrap_xgb as _unwrap_xgb,
)

_logger = logging.getLogger(__name__)

# trees_to_dataframe() names splits ``f0``, ``f1``, ... when the booster was
# trained without column names; this matches those so we can remap to real names.
_FIDX_RE = re.compile(r"^f(\d+)$")


def _sanitize(text: object) -> str:
    """Make a feature name safe to use inside a filename."""
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(text))


def generate_tree_split_summary(
    model_path: Path,
    output_dir: Path,
    *,
    model_tag: str,
    top_features: int = 15,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Summarise the split thresholds learned by an XGBoost model's trees.

    Parameters
    ----------
    model_path
        Path to the bundled calibrated XGBoost pickle.
    output_dir
        Run output directory; the ``tree_splits/`` tree is created beneath it.
    model_tag
        Short model identifier used to name the CSV and the plot subfolder.
    top_features
        Number of features (ranked by total gain) for which a split-threshold
        histogram is rendered (default 15).
    logger
        Optional logger; falls back to the module logger.

    Returns
    -------
    dict or None
        Summary of what was written (per-feature split table head, output
        paths), or ``None`` when the pass could not run.
    """
    log = logger or _logger
    try:
        model = load_model(model_path)
        xgb = _unwrap_xgb(model)
        booster = xgb.get_booster()
        trees = booster.trees_to_dataframe()
    except Exception as exc:  # debugging aid must never fail the run
        log.warning(
            "Tree splits [%s]: could not read tree structure (%s); skipping.",
            model_tag, exc,
        )
        return None

    # Keep only decision nodes (drop leaves) and ensure the columns we rely on.
    splits = trees[trees["Feature"] != "Leaf"].copy()
    if splits.empty or "Split" not in splits.columns:
        log.info("Tree splits [%s]: no decision nodes found; skipping.", model_tag)
        return None

    # Remap ``f<idx>`` placeholders to real feature names when available.
    feats = _get_feature_names(model) or _load_feature_names_fallback(model_path)
    if feats:
        def _name(f: object) -> object:
            m = _FIDX_RE.match(str(f))
            if m:
                i = int(m.group(1))
                return feats[i] if i < len(feats) else f
            return f

        splits["Feature"] = splits["Feature"].map(_name)

    splits["Gain"] = pd.to_numeric(splits.get("Gain"), errors="coerce")
    splits["Cover"] = pd.to_numeric(splits.get("Cover"), errors="coerce")
    splits["Split"] = pd.to_numeric(splits["Split"], errors="coerce")
    splits = splits.dropna(subset=["Split"])
    if splits.empty:
        log.info("Tree splits [%s]: no numeric split thresholds; skipping.", model_tag)
        return None

    def _agg(group: pd.DataFrame) -> pd.Series:
        gain = group["Gain"].fillna(0.0)
        total_gain = float(gain.sum())
        s = group["Split"]
        # Gain-weighted mean threshold: where the model "spent" its objective gain.
        wmean = float((s * gain).sum() / total_gain) if total_gain > 0 else float(s.mean())
        return pd.Series(
            {
                "n_splits": int(len(group)),
                "total_gain": total_gain,
                "mean_gain": float(gain.mean()),
                "total_cover": float(group["Cover"].fillna(0.0).sum()),
                "split_min": float(s.min()),
                "split_p25": float(s.quantile(0.25)),
                "split_median": float(s.median()),
                "split_gain_weighted_mean": wmean,
                "split_p75": float(s.quantile(0.75)),
                "split_max": float(s.max()),
            }
        )

    table = (
        splits.groupby("Feature", sort=False)
        .apply(_agg, include_groups=False)
        .sort_values("total_gain", ascending=False)
    )

    plots_dir = output_dir / "tree_splits"
    plots_dir.mkdir(parents=True, exist_ok=True)
    csv_path = plots_dir / f"{model_tag}_split_summary.csv"
    table.to_csv(csv_path)

    # Per-feature split-threshold histograms for the top features by total gain.
    hist_dir = plots_dir / model_tag
    hist_dir.mkdir(parents=True, exist_ok=True)
    n_hist = 0
    for feat in list(table.index[:top_features]):
        s = splits.loc[splits["Feature"] == feat, "Split"].to_numpy()
        if s.size == 0:
            continue
        try:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.hist(s, bins=min(30, max(5, s.size)), color="steelblue", edgecolor="white")
            wmean = float(table.loc[feat, "split_gain_weighted_mean"])
            ax.axvline(wmean, color="firebrick", linestyle="--", linewidth=1.2,
                       label=f"gain-wtd mean = {wmean:.2g}")
            ax.set_xlabel(f"{feat} split threshold")
            ax.set_ylabel("n splits")
            ax.set_title(f"{model_tag}: {feat} ({int(table.loc[feat, 'n_splits'])} splits)",
                         fontsize=8)
            ax.legend(fontsize=7)
            fig.savefig(hist_dir / f"{_sanitize(feat)}_splits.png",
                        bbox_inches="tight", dpi=150)
            plt.close(fig)
            n_hist += 1
        except Exception as exc:
            plt.close("all")
            log.warning("Tree splits [%s]: histogram failed for %s (%s).",
                        model_tag, feat, exc)

    log.info(
        "Tree splits [%s]: %d features, %d decision nodes; wrote %s + %d histograms.",
        model_tag, int(table.shape[0]), int(len(splits)), csv_path.name, n_hist,
    )
    head = table.head(top_features)
    return {
        "model_tag": model_tag,
        "n_features": int(table.shape[0]),
        "n_decision_nodes": int(len(splits)),
        "csv": str(csv_path.resolve()),
        "histograms_dir": str(hist_dir.resolve()),
        "top_features": [
            {
                "feature": str(f),
                "n_splits": int(head.loc[f, "n_splits"]),
                "total_gain": float(head.loc[f, "total_gain"]),
                "split_gain_weighted_mean": float(head.loc[f, "split_gain_weighted_mean"]),
                "split_median": float(head.loc[f, "split_median"]),
            }
            for f in head.index
        ],
    }

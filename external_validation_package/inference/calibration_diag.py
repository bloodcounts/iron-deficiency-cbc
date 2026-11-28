"""Calibration + permutation-importance diagnostics for the XGBoost models.

Two label-dependent sanity checks that, unlike SHAP, evaluate the *deployed,
calibrated* pipeline against this site's ferritin labels:

**Calibration.** An INTERVAL-trained model can keep its discrimination (AUROC)
on an external cohort while losing calibration -- its predicted probabilities no
longer match observed iron-deficiency rates. Because the operating decisions are
threshold-based, this matters as much as AUROC. We plot a reliability curve and
report the Brier score plus the calibration intercept and slope (from a logistic
recalibration of the outcome on the model's logit) overall and per requested
subgroup. A well-calibrated model has intercept ~0 and slope ~1.

**Permutation importance.** A global, correlation-robust importance measure
computed by shuffling each feature and measuring the drop in ROC-AUC on this
cohort. It complements mean |SHAP|: disagreements are informative (a feature
high in SHAP but low here is likely sharing credit with a correlated CBC
feature). Computed on the *calibrated wrapper's* ``predict_proba`` -- the thing
actually scored -- not the raw booster.

Both quantities are computed over the **external** cohort, so they describe the
model's behaviour *at this site*, not a transferable property. Outputs land in
``<output_dir>/calibration/``.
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
)

_logger = logging.getLogger(__name__)

_EPS = 1e-6


def _calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float] | None:
    """Fit ``logit(P(y=1)) = intercept + slope * logit(p)`` and return (slope, intercept).

    A perfectly calibrated model gives slope 1 and intercept 0. Returns ``None``
    if the fit cannot be performed (single class, degenerate input).
    """
    if len(np.unique(y)) < 2:
        return None
    from sklearn.linear_model import LogisticRegression

    lp = np.log(np.clip(p, _EPS, 1 - _EPS) / (1 - np.clip(p, _EPS, 1 - _EPS)))
    try:
        # Large C -> effectively unpenalised, so coefficients are the calibration
        # slope/intercept rather than shrunk estimates.
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(lp.reshape(-1, 1), y)
        return float(lr.coef_[0, 0]), float(lr.intercept_[0])
    except Exception:
        return None


def generate_calibration_and_importance(
    df: pd.DataFrame,
    model_path: Path,
    output_dir: Path,
    *,
    model_tag: str,
    ferritin_threshold: float,
    subgroup_cols: list[str] | None = None,
    n_bins: int = 10,
    n_repeats: int = 30,
    random_state: int = 7,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Compute calibration curves/metrics and permutation importance for one model.

    Parameters
    ----------
    df
        Predictions frame carrying ``y_pred_proba_<model_tag>``, the model
        feature columns, a ``FERR`` ferritin label and (ideally) the
        ``has_xn_sample`` marker.
    model_path
        Path to the bundled calibrated XGBoost pickle.
    output_dir
        Run output directory; ``calibration/`` is created beneath it.
    model_tag
        Short model identifier used to find the prediction column and name files.
    ferritin_threshold
        Positive-class cut-off; ``y_true = FERR < ferritin_threshold``.
    subgroup_cols
        Optional columns whose categories get their own reliability curve and
        Brier/slope/intercept (e.g. ``["Sex"]``). Missing columns are skipped.
    n_bins
        Bins for the reliability curve (default 10).
    n_repeats
        Permutation-importance repeats (default 30).
    random_state
        Seed for the permutation-importance shuffling.
    logger
        Optional logger; falls back to the module logger.

    Returns
    -------
    dict or None
        Summary (Brier, calibration slope/intercept overall and per subgroup,
        top permutation-importance features, output paths), or ``None`` when the
        pass was skipped (no label, missing prediction column, single class).
    """
    log = logger or _logger
    proba_col = f"y_pred_proba_{model_tag}"
    if proba_col not in df.columns:
        log.info("Calibration [%s]: no %s column; skipping.", model_tag, proba_col)
        return None
    if "FERR" not in df.columns or not df["FERR"].notna().any():
        log.info("Calibration [%s]: no ferritin label; skipping.", model_tag)
        return None

    eligible = df
    if "has_xn_sample" in df.columns:
        eligible = eligible[eligible["has_xn_sample"]]
    eligible = eligible[eligible["FERR"].notna() & eligible[proba_col].notna()]
    if eligible.empty:
        log.info("Calibration [%s]: no CBC-matched labelled rows; skipping.", model_tag)
        return None

    y = (eligible["FERR"] < ferritin_threshold).astype(int).to_numpy()
    p = eligible[proba_col].astype(float).to_numpy()
    if len(np.unique(y)) < 2:
        log.info(
            "Calibration [%s]: only one ferritin class present; skipping.", model_tag
        )
        return None

    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    out_dir = output_dir / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _calib_block(yy: np.ndarray, pp: np.ndarray) -> dict | None:
        if len(yy) < n_bins or len(np.unique(yy)) < 2:
            return None
        slope_int = _calibration_slope_intercept(yy, pp)
        return {
            "n": int(len(yy)),
            "prevalence": float(yy.mean()),
            "brier": float(brier_score_loss(yy, pp)),
            "calibration_slope": None if slope_int is None else slope_int[0],
            "calibration_intercept": None if slope_int is None else slope_int[1],
        }

    overall = _calib_block(y, p)

    # --- Reliability plot: overall + per subgroup category ---
    subgroups: dict[str, dict] = {}
    try:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "k:", label="perfect")
        frac, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", label=f"overall (Brier={overall['brier']:.3f})")
        for col in subgroup_cols or []:
            if col not in eligible.columns:
                continue
            for cat, idx in eligible.groupby(col, dropna=True).groups.items():
                m = eligible.index.isin(idx)
                blk = _calib_block(y[m], p[m])
                if blk is None:
                    continue
                subgroups[f"{col}={cat}"] = blk
                try:
                    fr, mp = calibration_curve(y[m], p[m], n_bins=n_bins,
                                               strategy="quantile")
                    ax.plot(mp, fr, "s--", alpha=0.7,
                            label=f"{col}={cat} (n={blk['n']})")
                except Exception:
                    pass
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed iron-deficiency fraction")
        slope_txt = (
            "n/a" if overall["calibration_slope"] is None
            else f"slope={overall['calibration_slope']:.2f}, "
                 f"intercept={overall['calibration_intercept']:.2f}"
        )
        ax.set_title(f"{model_tag}: reliability ({slope_txt})", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        fig.savefig(out_dir / f"{model_tag}_reliability.png", bbox_inches="tight", dpi=150)
        plt.close(fig)
    except Exception as exc:
        plt.close("all")
        log.warning("Calibration [%s]: reliability plot failed (%s).", model_tag, exc)

    # --- Permutation importance on the calibrated wrapper ---
    perm_top: list[dict] = []
    perm_csv = None
    try:
        model = load_model(model_path)
        feats = _get_feature_names(model) or _load_feature_names_fallback(model_path)
        if not feats:
            raise ValueError("could not resolve feature names")
        aligned = align_to_model_features(eligible, feats)
        x = aligned[feats]
        from sklearn.inspection import permutation_importance

        result = permutation_importance(
            model, x, y, scoring="roc_auc", n_repeats=n_repeats,
            random_state=random_state,
        )
        imp = (
            pd.DataFrame(
                {
                    "feature": feats,
                    "importance_mean": result.importances_mean,
                    "importance_std": result.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )
        perm_csv = out_dir / f"{model_tag}_permutation_importance.csv"
        imp.to_csv(perm_csv, index=False)

        top = imp.head(20)
        try:
            fig, ax = plt.subplots(figsize=(6, max(3, 0.3 * len(top))))
            ax.barh(top["feature"][::-1], top["importance_mean"][::-1],
                    xerr=top["importance_std"][::-1], color="seagreen")
            ax.set_xlabel("Mean AUROC drop when permuted")
            ax.set_title(f"{model_tag}: permutation importance (n_repeats={n_repeats})",
                         fontsize=9)
            fig.savefig(out_dir / f"{model_tag}_permutation_importance.png",
                        bbox_inches="tight", dpi=150)
            plt.close(fig)
        except Exception:
            plt.close("all")
        perm_top = [
            {
                "feature": str(r["feature"]),
                "importance_mean": float(r["importance_mean"]),
                "importance_std": float(r["importance_std"]),
            }
            for r in top.head(10).to_dict("records")
        ]
    except Exception as exc:
        log.warning(
            "Calibration [%s]: permutation importance failed (%s); "
            "calibration metrics still written.", model_tag, exc,
        )

    log.info(
        "Calibration [%s]: n=%d, Brier=%.4f, slope=%s, intercept=%s; "
        "%d subgroup block(s); permutation importance %s.",
        model_tag, overall["n"], overall["brier"],
        "n/a" if overall["calibration_slope"] is None
        else f"{overall['calibration_slope']:.2f}",
        "n/a" if overall["calibration_intercept"] is None
        else f"{overall['calibration_intercept']:.2f}",
        len(subgroups), "written" if perm_csv else "skipped",
    )
    return {
        "model_tag": model_tag,
        "ferritin_threshold": ferritin_threshold,
        "overall": overall,
        "subgroups": subgroups,
        "permutation_importance_csv": str(perm_csv.resolve()) if perm_csv else None,
        "permutation_importance_top": perm_top,
        "output_dir": str(out_dir.resolve()),
    }

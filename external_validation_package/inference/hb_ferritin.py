"""Haemoglobin-ferritin relationship metric for external validation.

This module characterises the iron status of an external validation cohort by
plotting haemoglobin against ferritin (mirroring
``irondeficiency/scripts/make_ferritin_hb_spline.py``) and by fitting a Hill
model to the relationship. The Hill fit yields **R90** -- the ferritin
concentration at which haemoglobin reaches 90% of its population plateau --
which provides a single, transferable summary of iron sufficiency in the
cohort.

The Hill model and the R90 derivation follow the reference pipeline at
https://github.com/dsimpson-clinicalai/ferritin. We use that repository's
lightweight non-linear least-squares fit (``scipy.optimize.curve_fit``) rather
than its full Bayesian variant so the metric stays self-contained within the
external-validation package's dependencies.

Analyses are always split by sex (haemoglobin levels and anaemia thresholds are
sex-specific) and additionally per category of any ``--metrics-by`` columns.

Notes
-----
No sample filtering is applied beyond dropping rows with a missing ferritin or
haemoglobin: every labelled sample contributes to the fit. (The reference
analysis additionally excluded high-inflammation samples via CRP < 5 mg/L and
WBC < 10 x10^9/L, since inflammation inflates ferritin, but that exclusion is
not applied here.) The Hill model is fitted on the full ferritin range; the
plot x-axis is capped at 120 ug/L per the reference repository's plotting
convention.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from external_validation_package.inference.predict import _sex_masks

_logger = logging.getLogger(__name__)

# Sex-specific plotting / clinical constants, mirroring make_ferritin_hb_spline.py.
# WHO anaemia thresholds (g/L) and sensible Hb axis limits per sex.
_SEX_SETTINGS = {
    "M": {"label": "Males", "anaemia_threshold": 130.0, "ymin": 100.0, "ymax": 190.0},
    "F": {"label": "Females", "anaemia_threshold": 120.0, "ymin": 90.0, "ymax": 180.0},
}

# Ferritin store bands (ug/L) shaded behind the scatter, as in the original.
_FERRITIN_BANDS = (
    (0, 15, "salmon"),
    (15, 30, "bisque"),
    (30, 120, "lightblue"),
)

_FERR_PLOT_XMAX = 120.0
_MIN_FIT_SAMPLES = 30
# Physiological ceiling (ug/L) for R90. When the Hill exponent n is small,
# R90 = K50 * 9^(1/n) is severely right-skewed and bootstrap draws can diverge
# (see the reference repo's note). We clip draws to this ceiling before taking
# percentiles so the reported interval stays interpretable; any R90 above it is
# extrapolation well beyond the iron-sufficiency range.
_R90_CEILING = 1000.0

FERR_COL = "FERR"
HGB_COL = "HGB_g_L"
SEX_COL = "subject_gender"


def hill_function(
    x: np.ndarray, y0: float, ymax: float, K50: float, n: float
) -> np.ndarray:
    """Hill equation ``y0 + (ymax - y0) * x^n / (K50^n + x^n)``.

    Parameters
    ----------
    x
        Ferritin values (ug/L).
    y0
        Haemoglobin floor as ferritin -> 0 (g/L).
    ymax
        Haemoglobin plateau as ferritin -> infinity (g/L).
    K50
        Ferritin at half-maximal haemoglobin response (ug/L).
    n
        Hill exponent (curve steepness).

    Returns
    -------
    numpy.ndarray
        Predicted haemoglobin (g/L).
    """
    x = np.asarray(x, dtype=float)
    xn = np.power(np.maximum(x, 0.0), n)
    K50n = K50**n
    return y0 + (ymax - y0) * xn / (K50n + xn)


def r90(K50: float, n: float) -> float:
    """Ferritin at 90% of the haemoglobin plateau: ``K50 * 9^(1/n)``."""
    return float(K50 * (9.0 ** (1.0 / n)))


def _fit_hill_once(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Fit the Hill model by non-linear least squares; return ``(y0, ymax, K50, n)``."""
    from scipy.optimize import curve_fit

    # Bounds are widened relative to the reference repo (which assumes g/dL) to
    # accommodate haemoglobin in g/L.
    p0 = [float(np.nanpercentile(y, 5)), float(np.nanpercentile(y, 95)), 15.0, 1.0]
    bounds = ([0.0, 0.0, 0.1, 0.1], [300.0, 300.0, 500.0, 10.0])
    popt, _ = curve_fit(
        hill_function, x, y, p0=p0, bounds=bounds, maxfev=10000
    )
    y0_, ymax_, K50_, n_ = (float(v) for v in popt)
    return y0_, ymax_, K50_, n_


def fit_hill(
    x: np.ndarray,
    y: np.ndarray,
    n_bootstrap: int = 500,
    random_state: int = 0,
) -> dict | None:
    """Fit the Hill model to ``(ferritin, haemoglobin)`` and derive R90.

    Parameters
    ----------
    x
        Ferritin values (ug/L).
    y
        Haemoglobin values (g/L), aligned to ``x``.
    n_bootstrap
        Number of resampling iterations for the R90 confidence interval. Set to
        0 to skip bootstrapping.
    random_state
        Seed for the bootstrap resampler.

    Returns
    -------
    dict | None
        Keys ``y0``, ``ymax``, ``K50``, ``n``, ``r90``, ``r90_ci_low``,
        ``r90_ci_high`` and ``n_used``. ``None`` if the fit could not be
        performed (too few samples or optimiser failure).
    """
    finite = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x, dtype=float)[finite]
    y = np.asarray(y, dtype=float)[finite]
    if x.size < _MIN_FIT_SAMPLES:
        _logger.debug(
            "Hill fit skipped: only %d usable samples (need >= %d)",
            x.size,
            _MIN_FIT_SAMPLES,
        )
        return None

    try:
        y0_, ymax_, K50_, n_ = _fit_hill_once(x, y)
    except (RuntimeError, ValueError) as exc:
        _logger.warning("Hill fit failed: %s", exc)
        return None

    r90_low = np.nan
    r90_high = np.nan
    r90_boot_median = np.nan
    if n_bootstrap and n_bootstrap > 0:
        rng = np.random.default_rng(random_state)
        boot: list[float] = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, x.size, x.size)
            try:
                _, _, K50_b, n_b = _fit_hill_once(x[idx], y[idx])
            except (RuntimeError, ValueError):
                continue
            boot.append(r90(K50_b, n_b))
        if len(boot) >= max(20, n_bootstrap // 10):
            # Clip to the physiological ceiling before summarising: a small Hill
            # exponent makes R90 diverge and would otherwise dominate the tail.
            clipped = np.clip(np.asarray(boot), 0.0, _R90_CEILING)
            r90_low, r90_high, r90_boot_median = (
                float(v) for v in np.percentile(clipped, [2.5, 97.5, 50])
            )

    r90_point = r90(K50_, n_)
    return {
        "y0": y0_,
        "ymax": ymax_,
        "K50": K50_,
        "n": n_,
        "r90": r90_point,
        "r90_bootstrap_median": r90_boot_median,
        "r90_ci_low": r90_low,
        "r90_ci_high": r90_high,
        # R90 beyond the observed ferritin range is extrapolation; flag it so
        # downstream readers do not over-interpret the point estimate.
        "r90_extrapolated": bool(r90_point > float(np.max(x))),
        "n_used": int(x.size),
    }


def _plot_hb_ferritin(
    x: np.ndarray,
    y: np.ndarray,
    sex: str,
    fit: dict | None,
    title: str,
    out_path: Path,
) -> None:
    """Render the Hb-ferritin scatter with Hill curve and R90 marker."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = _SEX_SETTINGS[sex]
    ymin, ymax = settings["ymin"], settings["ymax"]
    xmin, xmax = 0.0, _FERR_PLOT_XMAX

    fig, ax = plt.subplots(figsize=(4.0, 3.0))

    for lo, hi, colour in _FERRITIN_BANDS:
        ax.fill_between([lo, hi], ymin, ymax, color=colour, alpha=0.6, zorder=0)

    ax.scatter(x, y, s=5, color="black", alpha=0.2, edgecolors="none", zorder=2)

    if fit is not None:
        grid = np.linspace(max(xmin, 0.1), xmax, 300)
        ax.plot(
            grid,
            hill_function(grid, fit["y0"], fit["ymax"], fit["K50"], fit["n"]),
            color="C0",
            linewidth=1.8,
            label="Hill fit",
            zorder=4,
        )
        r90_val = fit["r90"]
        if np.isfinite(r90_val) and xmin <= r90_val <= xmax:
            ax.axvline(
                r90_val,
                color="grey",
                linestyle=":",
                linewidth=1.5,
                label=f"R90 = {r90_val:.0f} " + r"$\mu$g/L",
                zorder=4,
            )

    ax.hlines(
        settings["anaemia_threshold"],
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="red",
        linewidth=1.0,
        label="Anaemia threshold",
        zorder=3,
    )

    ax.annotate(
        title,
        xy=(0.95, 0.05),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
    )

    ax.set_xlabel(r"Ferritin ($\mathrm{\mu}$g/L)")
    ax.set_ylabel("Haemoglobin (g/L)")
    ax.set_xticks(np.arange(0, xmax + 1, step=15))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.legend(loc="upper right", fontsize=6, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _slug(value: str) -> str:
    """Filesystem-safe slug for a stratum/category label."""
    keep = [c if c.isalnum() else "_" for c in str(value)]
    return "".join(keep).strip("_") or "NA"


# Colours for the predicted-class scatter: predicted iron-deficient vs not.
_PRED_ID_COLOUR = "red"
_PRED_NON_ID_COLOUR = "grey"


def _plot_prediction_scatter(
    x: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    sex: str,
    anaemia_threshold: float,
    ferritin_threshold: float,
    title: str,
    out_path: Path,
) -> None:
    """Render the Hb-ferritin scatter coloured by a model's predicted class.

    Unlike :func:`_plot_hb_ferritin`, this view carries no Hill curve or
    ferritin store bands: each point is simply coloured by the model's binary
    prediction (iron-deficient vs not). A vertical line at the ferritin cut-off
    and a horizontal line at the (sex-specific) anaemia threshold make the
    decision context legible.

    Parameters
    ----------
    x
        Ferritin values (ug/L).
    y
        Haemoglobin values (g/L), aligned to ``x``.
    pred
        Binary predicted class aligned to ``x`` (1 = predicted iron-deficient).
    sex
        ``"F"`` or ``"M"``; selects the Hb axis limits.
    anaemia_threshold
        Haemoglobin anaemia cut-off (g/L) for the horizontal reference line.
    ferritin_threshold
        Ferritin cut-off (ug/L) for the vertical reference line.
    title
        Annotation drawn inside the axes.
    out_path
        Destination PNG path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = _SEX_SETTINGS[sex]
    ymin, ymax = settings["ymin"], settings["ymax"]
    xmin, xmax = 0.0, _FERR_PLOT_XMAX

    pred = np.asarray(pred)
    is_id = pred == 1
    is_non_id = pred == 0

    fig, ax = plt.subplots(figsize=(4.0, 3.0))

    ax.scatter(
        x[is_non_id],
        y[is_non_id],
        s=5,
        color=_PRED_NON_ID_COLOUR,
        alpha=0.4,
        edgecolors="none",
        label=f"Predicted non-ID (n={int(is_non_id.sum())})",
        zorder=2,
    )
    ax.scatter(
        x[is_id],
        y[is_id],
        s=5,
        color=_PRED_ID_COLOUR,
        alpha=0.4,
        edgecolors="none",
        label=f"Predicted ID (n={int(is_id.sum())})",
        zorder=3,
    )

    ax.axvline(
        ferritin_threshold,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"Ferritin = {ferritin_threshold:g} " + r"$\mu$g/L",
        zorder=4,
    )
    ax.hlines(
        anaemia_threshold,
        xmin=xmin,
        xmax=xmax,
        linestyle="--",
        color="C0",
        linewidth=1.0,
        label=f"Anaemia = {anaemia_threshold:g} g/L",
        zorder=4,
    )

    ax.annotate(
        title,
        xy=(0.95, 0.05),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1),
    )

    ax.set_xlabel(r"Ferritin ($\mathrm{\mu}$g/L)")
    ax.set_ylabel("Haemoglobin (g/L)")
    ax.set_xticks(np.arange(0, xmax + 1, step=15))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.legend(loc="upper right", fontsize=6, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_prediction_scatter(
    df: pd.DataFrame,
    output_dir: Path,
    models: list[tuple[str, str]],
    anaemia_thresh_female: float,
    anaemia_thresh_male: float,
    ferritin_threshold: float = 15.0,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Produce per-model Hb-ferritin scatters coloured by predicted class.

    For each model and each sex, plots haemoglobin against ferritin with points
    coloured by the model's binary prediction (grey = predicted non-ID, red =
    predicted iron-deficient), a vertical line at ``ferritin_threshold`` and a
    horizontal line at the sex-specific anaemia threshold. Figures land in
    ``output_dir / "prediction_scatter"``.

    The cohort mirrors the metrics passes: rows are restricted to CBC-matched
    samples (``has_xn_sample`` when present) with a finite ferritin, haemoglobin
    and model prediction.

    Parameters
    ----------
    df
        Predictions/metadata frame. Must carry ``FERR``, ``HGB_g_L``,
        ``subject_gender`` and a ``y_pred_<tag>`` column per requested model.
    output_dir
        Run output directory; a ``prediction_scatter`` subdirectory is created.
    models
        ``(tag, display_name)`` pairs; the prediction column is ``y_pred_<tag>``.
    anaemia_thresh_female, anaemia_thresh_male
        Sex-specific haemoglobin anaemia thresholds (g/L) for the reference line.
    ferritin_threshold
        Ferritin cut-off (ug/L) for the vertical reference line.
    logger
        Optional logger; falls back to the module logger.

    Returns
    -------
    dict | None
        Summary with the produced figure paths, or ``None`` when the required
        columns are absent or no figure could be produced.
    """
    log = logger or _logger
    missing = [c for c in (FERR_COL, HGB_COL, SEX_COL) if c not in df.columns]
    if missing:
        log.info(
            "Prediction scatter skipped: missing required column(s) %s.", missing
        )
        return None

    scatter_dir = output_dir / "prediction_scatter"
    scatter_dir.mkdir(parents=True, exist_ok=True)

    ferr = pd.to_numeric(df[FERR_COL], errors="coerce")
    hgb = pd.to_numeric(df[HGB_COL], errors="coerce")
    is_female, is_male = _sex_masks(df[SEX_COL])
    # Restrict to CBC-matched samples, consistent with the metrics passes.
    cbc_matched = (
        df["has_xn_sample"].astype(bool)
        if "has_xn_sample" in df.columns
        else pd.Series(True, index=df.index)
    )

    anaemia_by_sex = {"F": anaemia_thresh_female, "M": anaemia_thresh_male}
    figures: list[str] = []
    for tag, display_name in models:
        pred_col = f"y_pred_{tag}"
        if pred_col not in df.columns:
            log.info(
                "Prediction scatter [%s]: no %s column; skipping.",
                display_name, pred_col,
            )
            continue
        pred = pd.to_numeric(df[pred_col], errors="coerce")
        for sex in ("F", "M"):
            sex_mask = is_female if sex == "F" else is_male
            valid = cbc_matched & sex_mask & ferr.notna() & hgb.notna() & pred.notna()
            n_used = int(valid.sum())
            if n_used == 0:
                log.info(
                    "Prediction scatter [%s / %s]: no scored samples; skipping.",
                    display_name, sex,
                )
                continue
            settings = _SEX_SETTINGS[sex]
            title = f"{display_name} | {settings['label']}"
            out_path = scatter_dir / f"pred_scatter_{_slug(tag)}_{sex}.png"
            _plot_prediction_scatter(
                ferr[valid].to_numpy(),
                hgb[valid].to_numpy(),
                pred[valid].to_numpy().astype(int),
                sex,
                anaemia_by_sex[sex],
                ferritin_threshold,
                title,
                out_path,
            )
            log.info(
                "Prediction scatter [%s / %s]: %d samples -> %s",
                display_name, sex, n_used, out_path.name,
            )
            figures.append(str(out_path.resolve()))

    if not figures:
        log.info("Prediction scatter: no figures produced.")
        return None

    return {
        "scatter_dir": str(scatter_dir.resolve()),
        "n_figures": len(figures),
        "figures": figures,
    }


def _analyse_subset(
    df: pd.DataFrame,
    sex: str,
    stratum: str,
    category: str,
    output_dir: Path,
    n_bootstrap: int,
) -> dict | None:
    """Filter to one sex (+ optional category), fit Hill, plot, return a row."""
    is_female, is_male = _sex_masks(df[SEX_COL])
    sex_mask = is_female if sex == "F" else is_male
    sub = df[sex_mask].copy()

    n_sex = int(len(sub))
    ferr = pd.to_numeric(sub.get(FERR_COL), errors="coerce")
    hgb = pd.to_numeric(sub.get(HGB_COL), errors="coerce")

    # No inflammation/exclusion filter is applied: only rows with a missing
    # ferritin or haemoglobin are dropped, so every labelled sample contributes.
    valid = ferr.notna() & hgb.notna()
    x = ferr[valid].to_numpy()
    y = hgb[valid].to_numpy()
    n_used = int(valid.sum())

    if n_used < _MIN_FIT_SAMPLES:
        _logger.info(
            "Hb-ferritin: %s / %s=%s / %s: only %d usable samples; skipping.",
            stratum,
            stratum if category != "(all)" else "",
            category,
            sex,
            n_used,
        )
        return None

    fit = fit_hill(x, y, n_bootstrap=n_bootstrap)

    settings = _SEX_SETTINGS[sex]
    label_bits = [settings["label"]]
    if category != "(all)":
        label_bits.append(f"{stratum}={category}")
    title = " | ".join(label_bits)

    if category == "(all)":
        fname = f"hb_ferritin_hill_{sex}.png"
    else:
        fname = f"hb_ferritin_hill_{_slug(stratum)}_{_slug(category)}_{sex}.png"
    out_path = output_dir / fname
    _plot_hb_ferritin(x, y, sex, fit, title, out_path)

    row: dict = {
        "stratum": stratum,
        "category": category,
        "sex": sex,
        "n_sex": n_sex,
        "n_used": n_used,
        "anaemia_threshold": settings["anaemia_threshold"],
        "figure": str(out_path.resolve()),
    }
    if fit is not None:
        row.update(
            {
                "y0": fit["y0"],
                "ymax": fit["ymax"],
                "K50": fit["K50"],
                "hill_n": fit["n"],
                "r90": fit["r90"],
                "r90_bootstrap_median": fit["r90_bootstrap_median"],
                "r90_ci_low": fit["r90_ci_low"],
                "r90_ci_high": fit["r90_ci_high"],
                "r90_extrapolated": fit["r90_extrapolated"],
            }
        )
    return row


def generate_hb_ferritin_analysis(
    df: pd.DataFrame,
    output_dir: Path,
    by: list[str] | None = None,
    n_bootstrap: int = 500,
    logger: logging.Logger | None = None,
) -> dict | None:
    """Produce Hb-ferritin plots and Hill/R90 fits for the validation cohort.

    Always splits by sex; additionally splits by each category of every column
    in ``by`` (each further split by sex).

    Parameters
    ----------
    df
        Predictions/metadata frame containing at least ``FERR``, ``HGB_g_L``
        and ``subject_gender`` (``WBC_10_9_L`` is used for the inflammation
        filter when present).
    output_dir
        Directory for figures and the ``hb_ferritin_r90.csv`` summary.
    by
        Categorical columns to stratify on, mirroring ``--metrics-by``.
    n_bootstrap
        Bootstrap iterations for the R90 confidence interval (0 disables).
    logger
        Optional logger; falls back to the module logger.

    Returns
    -------
    dict | None
        Summary with the R90 CSV path and the produced rows, or ``None`` when
        the required columns are absent or no subset could be fitted.
    """
    log = logger or _logger
    missing = [c for c in (FERR_COL, HGB_COL, SEX_COL) if c not in df.columns]
    if missing:
        log.info(
            "Hb-ferritin analysis skipped: missing required column(s) %s.", missing
        )
        return None
    if not pd.to_numeric(df[FERR_COL], errors="coerce").notna().any():
        log.info("Hb-ferritin analysis skipped: no ferritin (FERR) values.")
        return None

    by = by or []
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    # Overall (per sex)
    for sex in ("F", "M"):
        row = _analyse_subset(
            df, sex, "(overall)", "(all)", output_dir, n_bootstrap
        )
        if row is not None:
            rows.append(row)

    # Per --metrics-by category (per sex)
    for col in by:
        if col not in df.columns:
            log.warning(
                "Hb-ferritin: stratification column %r not found; skipping.", col
            )
            continue
        for value, sub in df.groupby(col, dropna=False):
            category = "NaN" if pd.isna(value) else str(value)
            for sex in ("F", "M"):
                row = _analyse_subset(
                    sub, sex, col, category, output_dir, n_bootstrap
                )
                if row is not None:
                    rows.append(row)

    if not rows:
        log.info("Hb-ferritin analysis: no subset had enough samples to fit.")
        return None

    summary_df = pd.DataFrame(rows)
    csv_path = output_dir / "hb_ferritin_r90.csv"
    summary_df.to_csv(csv_path, index=False)

    return {
        "r90_csv": str(csv_path.resolve()),
        "n_subsets": len(rows),
        "figures": [r["figure"] for r in rows],
        "rows": rows,
    }


def format_r90_table(summary_df: pd.DataFrame) -> str:
    """Render the R90 summary as a compact fixed-precision text table."""
    cols = [
        "stratum",
        "category",
        "sex",
        "n_used",
        "y0",
        "ymax",
        "K50",
        "hill_n",
        "r90",
        "r90_ci_low",
        "r90_ci_high",
        "r90_extrapolated",
    ]
    show = summary_df[[c for c in cols if c in summary_df.columns]].copy()
    for col in ("y0", "ymax", "K50", "hill_n", "r90", "r90_ci_low", "r90_ci_high"):
        if col in show.columns:
            show[col] = show[col].map(
                lambda v: "  n/a" if pd.isna(v) else f"{v:.2f}"
            )
    return show.to_string(index=False)

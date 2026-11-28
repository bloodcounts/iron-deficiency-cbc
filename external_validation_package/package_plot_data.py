"""package_plot_data.py

De-identified plot-data exporter for the outputs of ``validate_external.py``.

``validate_external`` writes patient-level prediction CSVs (chiefly
``external_validation_predictions_combined.csv``, which dumps the whole scored
frame: ``Sample No.``, true ``FERR``, raw CBC features and every model's
per-patient probability) alongside aggregate ``metrics*.csv`` tables. Those
patient-level files must not leave site.

This script reads the on-site combined predictions CSV and re-derives, **as
aggregate arrays/scalars only**, everything needed to later overlay multiple
sites x multiple models on four figures (ROC, PR, decision curve, AUPRC-lift)
plus tables (standard metrics, matched-sensitivity, and copies of the aggregate
metrics CSVs). It writes only those aggregates to an export folder; no
patient-level file is ever copied. Every long-form CSV carries a ``site``
column so several sites' exports concatenate trivially for the combined plots.

Scenario: NAID-in-pregnancy. Non-anaemic cohort (HGB at/above the sex-specific
anaemia threshold, default 110 g/L for women), positive class ``FERR < 30``,
restricted to CBC-matched (``has_xn_sample``) rows.

NaN handling (important):
    * ``FERR`` NaN -> row is *dropped* from the labelled set, never treated as a
      negative (``NaN < 30`` is ``False`` in numpy, which would silently mislabel
      missing ferritin as iron-replete). This mirrors the label encoding used in
      the analysis notebook and in ``inference/metrics.py``.
    * Each model's ``y_pred_proba_<tag>`` is masked to its own non-NaN rows, so a
      model that did not score some samples is evaluated only where it did.
    * Conventional screening's ``y_pred_conventional_screening`` NaNs are dropped
      when deriving its operating point / net benefit.
    * The NAID cohort mask (``non_anaemic_mask``) already excludes rows with a
      missing HGB or sex.

Usage
-----
    python -m external_validation_package.package_plot_data \\
        --run-dir outs/antenatal/ --site-label barts

Privacy note: with the default settings the ROC/PR ``threshold`` columns contain
the raw per-patient predicted probabilities (that is what sklearn's ``roc_curve``
/ ``precision_recall_curve`` return). The ``fpr``/``tpr``/``precision``/``recall``
coordinates are aggregate fractions and are safe. Use ``--round-thresholds N`` to
coarsen the threshold columns before egress; the manifest flags this explicitly.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from external_validation_package.inference.metrics import (
    XN_SAMPLE_COVERAGE_COL,
    _discover_model_tags,
    _restrict_to_covered,
)
from external_validation_package.inference.predict import (
    CONVENTIONAL_SCREENING_TAG,
    non_anaemic_mask,
)

logger = logging.getLogger("package_plot_data")

SCENARIO = "naid_pregnancy"

# Source files under the run dir that are patient-level and must never be copied
# into the export. Listed in the manifest so an egress reviewer can confirm they
# stayed on site. Globs are matched against the run dir.
PATIENT_LEVEL_EXCLUDES = (
    "external_validation_predictions_combined.csv",
    "external_validation_predictions_*.csv",
    "latents_deepcbc.csv",
    "finetuned_models/experiments/*/test_predictions.csv",
    "prediction_scatter/*",
    "waterfall_plots/*",
    "shap_summary/*",
    "hb_ferritin_hill_*.png",
)

# Aggregate metrics CSVs written by validate_external that are already
# de-identified and safe to copy verbatim into the export.
METRICS_CSV_NAMES = (
    "metrics.csv",
    "metrics_naid.csv",
    "metrics_ferr30.csv",
    "metrics_naid_ferr30.csv",
    "metrics_confident.csv",
    "metrics_finetuned.csv",
)


# ---------------------------------------------------------------------------
# Metric primitives (self-contained; sklearn under the hood)
# ---------------------------------------------------------------------------

def _round_maybe(values: np.ndarray, ndigits: Optional[int]) -> np.ndarray:
    return values if ndigits is None else np.round(values, ndigits)


def standard_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Flat dict of standard binary-classification metrics at a fixed operating
    point. ``y_score`` (when given) adds the threshold-independent AUROC, AUPRC
    and Brier score. All inputs must already be NaN-free and equal length."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def _safe(num: int, den: int) -> float:
        return num / den if den else np.nan

    out: Dict[str, float] = {
        "sensitivity": _safe(tp, tp + fn),
        "specificity": _safe(tn, tn + fp),
        "ppv": _safe(tp, tp + fp),
        "npv": _safe(tn, tn + fn),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred))
        if len(np.unique(y_true)) == 2
        else np.nan,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) == 2 else np.nan,
        "prevalence": float(y_true.mean()),
        "n": int(len(y_true)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    if y_score is not None and 0 < y_true.sum() < len(y_true):
        out["auroc"] = float(roc_auc_score(y_true, y_score))
        out["auprc"] = float(average_precision_score(y_true, y_score))
        out["brier"] = float(brier_score_loss(y_true, y_score))
    else:
        out["auroc"] = np.nan
        out["auprc"] = np.nan
        out["brier"] = np.nan
    return out


def _net_benefit(tp: int, fp: int, n: int, pt: float) -> float:
    if pt <= 0 or pt >= 1:
        return np.nan
    return tp / n - (fp / n) * (pt / (1 - pt))


def threshold_at_specificity(
    y_true: np.ndarray, y_score: np.ndarray, target_specificity: float
) -> float:
    """Score threshold achieving ``target_specificity`` via linear interpolation
    on the empirical ROC curve. NOTE (leakage): the threshold is chosen and then
    evaluated on the same set here, so the matched sensitivity is optimistically
    biased -- flagged in the manifest."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    spec = 1 - fpr
    # roc_curve prepends a non-finite (inf) sentinel threshold for the (0,0)
    # endpoint; drop it so np.interp clamps to a real probability instead of
    # returning inf when the target specificity sits at the top of the curve.
    finite = np.isfinite(thr)
    spec, thr = spec[finite], thr[finite]
    order = np.argsort(spec)
    return float(np.interp(target_specificity, spec[order], thr[order]))


# ---------------------------------------------------------------------------
# Cohort assembly
# ---------------------------------------------------------------------------

class CohortError(RuntimeError):
    """Raised when the cohort cannot be formed or is too small to export."""


def build_cohort(
    df: pd.DataFrame,
    ferritin_threshold: float,
    anaemia_thresh_f: float,
    anaemia_thresh_m: float,
    min_cell: int,
) -> pd.DataFrame:
    """Restrict to CBC-matched, non-anaemic, ferritin-labelled rows and attach a
    ``y_true`` column. Raises :class:`CohortError` on small cells / missing cols.

    ``y_true`` follows the notebook encoding: 1 when ``FERR < threshold``, 0 when
    ``FERR >= threshold``; rows with a missing ``FERR`` are dropped beforehand so
    a NaN ferritin is never coerced to a negative.
    """
    covered = _restrict_to_covered(df)  # no-op if has_xn_sample absent

    if not {"HGB_g_L", "subject_gender"}.issubset(covered.columns):
        raise CohortError(
            "NAID cohort needs 'HGB_g_L' and 'subject_gender' columns in the "
            "predictions CSV; found "
            f"{sorted(set(('HGB_g_L', 'subject_gender')) & set(covered.columns))}."
        )
    if "FERR" not in covered.columns:
        raise CohortError("Predictions CSV has no 'FERR' column; cannot derive labels.")

    non_anaemic = non_anaemic_mask(
        covered, hgb_low_female=anaemia_thresh_f, hgb_low_male=anaemia_thresh_m
    )
    cohort = covered[non_anaemic].copy()

    # Drop unlabelled rows BEFORE thresholding: NaN < threshold is False in numpy,
    # which would mislabel missing ferritin as iron-replete (a negative).
    ferr = pd.to_numeric(cohort["FERR"], errors="coerce")
    cohort = cohort[ferr.notna()].copy()
    cohort["y_true"] = (pd.to_numeric(cohort["FERR"], errors="coerce") < ferritin_threshold).astype(int)

    n_labelled = len(cohort)
    n_pos = int(cohort["y_true"].sum())
    if n_labelled < min_cell or n_pos < min_cell or (n_labelled - n_pos) < min_cell:
        raise CohortError(
            f"NAID cohort too small to export safely: n={n_labelled}, "
            f"positives={n_pos}, negatives={n_labelled - n_pos} (min-cell={min_cell}). "
            "Nothing was written."
        )
    return cohort


def _model_score(cohort: pd.DataFrame, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, y_score) for one probabilistic model, masked to the rows
    where that model produced a non-NaN probability."""
    proba = pd.to_numeric(cohort[f"y_pred_proba_{tag}"], errors="coerce")
    mask = proba.notna().to_numpy()
    return cohort["y_true"].to_numpy()[mask], proba.to_numpy()[mask]


def _operating_threshold(cohort: pd.DataFrame, tag: str) -> Optional[float]:
    thr_col = f"used_threshold_{tag}"
    if thr_col in cohort.columns:
        vals = pd.to_numeric(cohort[thr_col], errors="coerce").dropna()
        if len(vals):
            return float(vals.iloc[0])
    return None


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def package(
    run_dir: Path,
    predictions_csv: Path,
    out_dir: Path,
    site_label: str,
    ferritin_threshold: float,
    anaemia_thresh_f: float,
    anaemia_thresh_m: float,
    pt_grid: np.ndarray,
    min_cell: int,
    round_thresholds: Optional[int],
) -> Dict:
    df = pd.read_csv(predictions_csv)
    cohort = build_cohort(
        df, ferritin_threshold, anaemia_thresh_f, anaemia_thresh_m, min_cell
    )
    y_true = cohort["y_true"].to_numpy()
    n = len(cohort)
    n_pos = int(y_true.sum())
    prevalence = n_pos / n

    tags = _discover_model_tags(list(cohort.columns))
    if not tags:
        raise CohortError("No 'y_pred_proba_<tag>' model columns found in predictions CSV.")

    # Conventional-screening comparator (binary), masked to non-NaN rows.
    cs_col = f"y_pred_{CONVENTIONAL_SCREENING_TAG}"
    cs_specificity: Optional[float] = None
    cs_pred_full: Optional[np.ndarray] = None
    cs_true_full: Optional[np.ndarray] = None
    if cs_col in cohort.columns:
        cs_raw = pd.to_numeric(cohort[cs_col], errors="coerce")
        cs_mask = cs_raw.notna().to_numpy()
        if cs_mask.sum() >= min_cell:
            cs_true_full = y_true[cs_mask]
            cs_pred_full = cs_raw.to_numpy()[cs_mask].astype(int)
            tn, fp, fn, tp = confusion_matrix(cs_true_full, cs_pred_full, labels=[0, 1]).ravel()
            cs_specificity = tn / (tn + fp) if (tn + fp) else None

    roc_rows: List[dict] = []
    pr_rows: List[dict] = []
    dca_rows: List[dict] = []
    lift_rows: List[dict] = []
    std_rows: List[dict] = []
    matched_rows: List[dict] = []
    suppressed: List[str] = []
    json_by_model: Dict[str, dict] = {}

    def _tag_rows(series: str, grid_key: str, xs, ys, extra=None):
        for x, y in zip(xs, ys):
            row = {"site": site_label, "scenario": SCENARIO, "series": series,
                   grid_key: float(x), "net_benefit": float(y)}
            if extra:
                row.update(extra)
            dca_rows.append(row)

    # Decision-curve reference strategies (aggregate).
    for pt in pt_grid:
        dca_rows.append({"site": site_label, "scenario": SCENARIO, "series": "treat_none",
                         "pt": float(pt), "net_benefit": 0.0})
        dca_rows.append({"site": site_label, "scenario": SCENARIO, "series": "treat_all",
                         "pt": float(pt), "net_benefit": float(_net_benefit(n_pos, n - n_pos, n, pt))})
    if cs_pred_full is not None:
        cs_tp = int(np.sum((cs_pred_full == 1) & (cs_true_full == 1)))
        cs_fp = int(np.sum((cs_pred_full == 1) & (cs_true_full == 0)))
        cs_n = len(cs_true_full)
        for pt in pt_grid:
            dca_rows.append({"site": site_label, "scenario": SCENARIO,
                             "series": CONVENTIONAL_SCREENING_TAG, "pt": float(pt),
                             "net_benefit": float(_net_benefit(cs_tp, cs_fp, cs_n, pt))})

    for tag in tags:
        yt, ys = _model_score(cohort, tag)
        n_tag = len(yt)
        n_pos_tag = int(yt.sum())
        if n_tag < min_cell or not (0 < n_pos_tag < n_tag):
            suppressed.append(f"{tag} (n={n_tag}, positives={n_pos_tag})")
            continue

        model_json: Dict[str, object] = {}

        # ROC
        fpr, tpr, roc_thr = roc_curve(yt, ys)
        roc_thr = _round_maybe(roc_thr, round_thresholds)
        auroc = float(roc_auc_score(yt, ys))
        for f, t, th in zip(fpr, tpr, roc_thr):
            roc_rows.append({"site": site_label, "scenario": SCENARIO, "model": tag,
                             "fpr": float(f), "tpr": float(t), "threshold": float(th)})
        model_json["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                             "threshold": roc_thr.tolist(), "auroc": auroc}

        # PR
        precision, recall, pr_thr = precision_recall_curve(yt, ys)
        # precision_recall_curve returns len(thr) == len(precision) - 1; pad the
        # last point (recall 0 / precision 1) with NaN threshold so columns align.
        pr_thr_full = np.append(_round_maybe(pr_thr, round_thresholds), np.nan)
        auprc = float(average_precision_score(yt, ys))
        for p, r, th in zip(precision, recall, pr_thr_full):
            pr_rows.append({"site": site_label, "scenario": SCENARIO, "model": tag,
                            "recall": float(r), "precision": float(p), "threshold": float(th)})
        model_json["pr"] = {"precision": precision.tolist(), "recall": recall.tolist(),
                            "threshold": pr_thr_full.tolist(), "auprc": auprc}

        # AUPRC-lift
        prev_tag = n_pos_tag / n_tag
        lift = {"auprc": auprc, "prevalence": prev_tag,
                "auprc_lift": auprc / prev_tag if prev_tag > 0 else np.nan,
                "n": n_tag, "n_positive": n_pos_tag}
        lift_rows.append({"site": site_label, "scenario": SCENARIO, "model": tag, **lift})
        model_json["auprc_lift"] = lift

        # Standard metrics at the model's operating threshold.
        op_thr = _operating_threshold(cohort, tag)
        pred_col = f"y_pred_{tag}"
        if pred_col in cohort.columns:
            yp_series = pd.to_numeric(cohort.loc[cohort[f"y_pred_proba_{tag}"].notna(), pred_col],
                                      errors="coerce")
            valid = yp_series.notna().to_numpy()
            sm = standard_metrics(yt[valid], yp_series.to_numpy()[valid].astype(int), ys[valid])
            sm_thr = op_thr
        elif op_thr is not None:
            yp = (ys >= op_thr).astype(int)
            sm = standard_metrics(yt, yp, ys)
            sm_thr = op_thr
        else:
            sm = standard_metrics(yt, (ys >= 0.5).astype(int), ys)
            sm_thr = 0.5
        std_rows.append({"site": site_label, "scenario": SCENARIO, "model": tag,
                         "threshold": sm_thr, **sm})
        model_json["standard_metrics"] = {**sm, "threshold": sm_thr}

        # Matched sensitivity at conventional-screening specificity.
        if cs_specificity is not None:
            m_thr = threshold_at_specificity(yt, ys, cs_specificity)
            m_pred = (ys >= m_thr).astype(int)
            msm = standard_metrics(yt, m_pred, ys)
            matched_rows.append({
                "site": site_label, "scenario": SCENARIO, "model": tag,
                "matched_on": "conventional_screening_specificity",
                "target_specificity": cs_specificity,
                "threshold": float(m_thr) if round_thresholds is None
                else round(float(m_thr), round_thresholds),
                **{k: msm[k] for k in ("sensitivity", "specificity", "ppv", "npv",
                                       "n", "tp", "fp", "tn", "fn")},
            })
            model_json["matched_sensitivity"] = matched_rows[-1]

        # Decision curve for this model (score thresholded at pt).
        for pt in pt_grid:
            pred = (ys >= pt).astype(int)
            tp = int(np.sum((pred == 1) & (yt == 1)))
            fp = int(np.sum((pred == 1) & (yt == 0)))
            dca_rows.append({"site": site_label, "scenario": SCENARIO, "series": tag,
                             "pt": float(pt), "net_benefit": float(_net_benefit(tp, fp, n_tag, pt))})

        json_by_model[tag] = model_json

    # --- write outputs -----------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(roc_rows).to_csv(out_dir / "roc_curves.csv", index=False)
    pd.DataFrame(pr_rows).to_csv(out_dir / "pr_curves.csv", index=False)
    pd.DataFrame(dca_rows).to_csv(out_dir / "decision_curve.csv", index=False)
    pd.DataFrame(lift_rows).to_csv(out_dir / "auprc_lift.csv", index=False)
    pd.DataFrame(std_rows).to_csv(out_dir / "standard_metrics.csv", index=False)
    pd.DataFrame(matched_rows).to_csv(out_dir / "matched_sensitivity.csv", index=False)
    (out_dir / "plot_data.json").write_text(json.dumps(json_by_model, indent=2, default=_json_default))

    # Copy already-de-identified aggregate metrics tables.
    metrics_dir = out_dir / "metrics_tables"
    metrics_dir.mkdir(exist_ok=True)
    copied = []
    for name in METRICS_CSV_NAMES:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, metrics_dir / name)
            copied.append(name)

    manifest = {
        "site_label": site_label,
        "scenario": SCENARIO,
        "scenario_definition": {
            "cohort": "non-anaemic (NAID), CBC-matched (has_xn_sample) rows",
            "positive_class": f"FERR < {ferritin_threshold:g}",
            "anaemia_thresh_female_g_L": anaemia_thresh_f,
            "anaemia_thresh_male_g_L": anaemia_thresh_m,
        },
        "cohort_counts": {"n": n, "positives": n_pos, "prevalence": prevalence},
        "conventional_screening": {
            "available": cs_specificity is not None,
            "specificity_on_cohort": cs_specificity,
        },
        "models": list(json_by_model.keys()),
        "suppressed_models": suppressed,
        "min_cell": min_cell,
        "round_thresholds": round_thresholds,
        "source_run_dir": str(run_dir.resolve()),
        "source_predictions_csv": str(predictions_csv.resolve()),
        "metrics_tables_copied": copied,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "privacy": {
            "warning": (
                "roc_curves.csv / pr_curves.csv 'threshold' columns contain raw "
                "per-patient predicted probabilities unless --round-thresholds was "
                "used. fpr/tpr/precision/recall are aggregate fractions and safe. "
                "Matched-sensitivity is optimistically biased (threshold chosen and "
                "evaluated on the same set)."
            ),
            "patient_level_files_excluded": list(PATIENT_LEVEL_EXCLUDES),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default))
    return manifest


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_summary(out_dir: Path, run_dir: Path, manifest: Dict) -> None:
    print("\n=== package_plot_data: export summary (review before egress) ===")
    print(f"Site           : {manifest['site_label']}")
    print(f"Scenario       : {manifest['scenario']} "
          f"({manifest['scenario_definition']['positive_class']}, non-anaemic)")
    cc = manifest["cohort_counts"]
    print(f"Cohort         : n={cc['n']}, positives={cc['positives']}, "
          f"prevalence={cc['prevalence']:.1%}")
    print(f"Models         : {', '.join(manifest['models']) or '(none)'}")
    if manifest["suppressed_models"]:
        print(f"Suppressed     : {', '.join(manifest['suppressed_models'])}")
    print(f"\nWILL EXPORT (aggregate only) -> {out_dir}")
    for f in sorted(out_dir.rglob("*")):
        if f.is_file():
            print(f"    {f.relative_to(out_dir)}")
    print("\nWILL NOT EXPORT (patient-level, stay on site):")
    for pat in manifest["privacy"]["patient_level_files_excluded"]:
        print(f"    {pat}")
    if manifest["round_thresholds"] is None:
        print("\n[!] ROC/PR 'threshold' columns hold raw per-patient probabilities. "
              "Re-run with --round-thresholds N to coarsen them.")
    print("================================================================\n")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    p.add_argument("--run-dir", required=True, type=Path,
                   help="A completed validate_external output directory.")
    p.add_argument("--site-label", required=True,
                   help="Site name stamped into every output row and the manifest.")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Export directory (default: <run-dir>/plot_data_export).")
    p.add_argument("--predictions-csv", type=Path, default=None,
                   help="Override the combined predictions CSV path.")
    p.add_argument("--ferritin-threshold", type=float, default=30.0)
    p.add_argument("--anaemia-thresh-f", type=float, default=110.0)
    p.add_argument("--anaemia-thresh-m", type=float, default=130.0)
    p.add_argument("--pt-min", type=float, default=0.01)
    p.add_argument("--pt-max", type=float, default=0.50)
    p.add_argument("--pt-step", type=float, default=0.01)
    p.add_argument("--min-cell", type=int, default=10,
                   help="Refuse to export a cohort/model with fewer labelled samples "
                        "or fewer positives/negatives than this.")
    p.add_argument("--round-thresholds", type=int, default=None,
                   help="Decimal places to round exported ROC/PR threshold columns "
                        "(default: raw). Use to neutralise per-patient probabilities.")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    run_dir: Path = args.run_dir
    predictions_csv = args.predictions_csv or run_dir / "external_validation_predictions_combined.csv"
    out_dir = args.out_dir or run_dir / "plot_data_export"
    if not predictions_csv.exists():
        p.error(f"Predictions CSV not found: {predictions_csv}")

    pt_grid = np.arange(args.pt_min, args.pt_max + args.pt_step / 2, args.pt_step)

    try:
        manifest = package(
            run_dir=run_dir,
            predictions_csv=predictions_csv,
            out_dir=out_dir,
            site_label=args.site_label,
            ferritin_threshold=args.ferritin_threshold,
            anaemia_thresh_f=args.anaemia_thresh_f,
            anaemia_thresh_m=args.anaemia_thresh_m,
            pt_grid=pt_grid,
            min_cell=args.min_cell,
            round_thresholds=args.round_thresholds,
        )
    except CohortError as exc:
        logger.error("%s", exc)
        return 1

    _print_summary(out_dir, run_dir, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

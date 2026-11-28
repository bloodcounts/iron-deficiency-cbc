"""Regenerate the external-validation figures and summary tables for the paper.

Reads the de-identified per-site exports produced on-site by
``external_validation_package/validate_external.py`` + ``package_plot_data.py``
(under ``external_validation_results/{Barts,UCLH}/plot_data_export/``) plus the
two on-site-derived sweep tables in ``external_validation_results/aggregate_inputs/``,
and writes the five external-validation figures (ROC, PR, decision curve,
matched-sensitivity, learning curve) in the repo's paper style along with two
summary CSV tables.

This is the in-repo, DVC-wired successor to the off-repo ``render_*`` scripts
shipped in ``external_validation_results/IronDeficiency_analysis_package/code/``.

Usage
-----
    python -m irondeficiency.scripts.external_validation_panel
"""

from __future__ import annotations

import argparse
from pathlib import Path

from irondeficiency.external_validation.decision_curve import plot_decision_curve
from irondeficiency.external_validation.learning_curve import plot_learning_curve
from irondeficiency.external_validation.loaders import (
    load_all_sites,
    load_cohort_counts,
    load_conventional,
    load_sweep,
    load_sweep_zeroshot,
)
from irondeficiency.external_validation.matched_sensitivity import plot_matched_sensitivity
from irondeficiency.external_validation.roc_pr import plot_pr, plot_roc
from irondeficiency.external_validation.tables import (
    build_combined_metrics,
    build_operating_points,
)
from irondeficiency.figures import init_paper_figures

DEFAULT_BASE_DIR = "external_validation_results"
FIG_DIR = "outs/figures/external_validation"
CSV_DIR = "outs/csv_outs/external_validation"


def main(args: argparse.Namespace) -> None:
    base = Path(args.base_dir)
    agg = base / "aggregate_inputs"
    fig_dir = Path(FIG_DIR)
    csv_dir = Path(CSV_DIR)
    csv_dir.mkdir(parents=True, exist_ok=True)

    # Paper style with manual tight_layout (these multi-panel figures call
    # fig.tight_layout(); see irondeficiency.figures.init_paper_figures).
    init_paper_figures(use_tight_layout=True)

    # --- load aggregate exports -------------------------------------------
    roc = load_all_sites(base, "roc_curves.csv")
    pr = load_all_sites(base, "pr_curves.csv")
    dca = load_all_sites(base, "decision_curve.csv")
    matched = load_all_sites(base, "matched_sensitivity.csv")
    standard = load_all_sites(base, "standard_metrics.csv")
    conv = load_conventional(base)
    cohort_counts = load_cohort_counts(base)
    sweep = load_sweep(agg)
    zeroshot = load_sweep_zeroshot(agg)

    # --- figures ----------------------------------------------------------
    plot_roc(roc, conv, cohort_counts, fig_dir)
    plot_pr(pr, conv, cohort_counts, fig_dir)
    plot_decision_curve(dca, fig_dir)
    plot_matched_sensitivity(matched, conv, fig_dir)
    plot_learning_curve(sweep, zeroshot, fig_dir)

    # --- summary tables ---------------------------------------------------
    build_combined_metrics(standard).to_csv(csv_dir / "combined_metrics.csv", index=False)
    build_operating_points(standard, matched, conv).to_csv(
        csv_dir / "operating_points.csv", index=False
    )

    print(f"External-validation panel written to {fig_dir}/ and {csv_dir}/")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--base-dir",
        default=DEFAULT_BASE_DIR,
        help="Root of the external-validation results tree "
        f"(default: {DEFAULT_BASE_DIR}).",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())

"""Regenerate the external-validation subgroup / fairness figures for the paper.

The external-validation counterpart of the INTERVAL ``subgroup_evaluation``
stage. Reads the per-site fairness tables produced on-site by
``external_validation_package/fairness_evaluation.py`` (under
``external_validation_results/<Site>/fairness_export/``) and writes, per site
and dimension, a 2x2 panel of sensitivity / specificity / PPV / ROC AUC across
subgroups, plus a combined equalized-odds heatmap and the two pooled tables.

Also renders the per-ancestry haematology summary that accompanies those panels
in the supplementary (haemoglobin, MCV and MCH by ancestry and iron status),
from ``external_validation_results/<Site>/ancestry_summary_export/``, as both a
pooled CSV and a LaTeX table.

The site tables cannot be recomputed here: they summarise patient-level data
that never leaves the secure VMs.

Usage
-----
    python -m irondeficiency.scripts.external_validation_fairness
"""

from __future__ import annotations

import argparse
from pathlib import Path

from irondeficiency.external_validation.ancestry_summary import (
    check_totals,
    latex_table,
    load_all_summaries,
)
from irondeficiency.external_validation.fairness import (
    load_all_fairness,
    ordered_dimensions,
    plot_fairness_heatmap,
    plot_legend,
    plot_subgroup_dimension,
)
from irondeficiency.figures import init_paper_figures

DEFAULT_BASE_DIR = "external_validation_results"
FIG_DIR = "outs/figures/external_validation_fairness"
CSV_DIR = "outs/csv_outs/external_validation_fairness"
TABLE_DIR = "outs/tables/external_validation_fairness"


def main(args: argparse.Namespace) -> None:
    base = Path(args.base_dir)
    fig_dir, csv_dir, table_dir = Path(FIG_DIR), Path(CSV_DIR), Path(TABLE_DIR)
    for directory in (fig_dir, csv_dir, table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # These figures call fig.tight_layout() (and seaborn draws the heatmap), so
    # constrained layout is disabled; see irondeficiency.figures.
    init_paper_figures(use_tight_layout=True)

    sub, gaps = load_all_fairness(base, args.sites)
    sites = list(sub["site"].unique())
    print(f"Loaded fairness tables for {len(sites)} site(s): {', '.join(sites)}")

    for site in sites:
        for dimension in ordered_dimensions(sub[sub["site"] == site]):
            dest = plot_subgroup_dimension(sub, site, dimension, fig_dir)
            if dest is not None:
                print(f"  wrote {dest.name}")
    print(f"  wrote {plot_legend(fig_dir).name}")
    print(f"  wrote {plot_fairness_heatmap(gaps, fig_dir).name}")

    sub.to_csv(csv_dir / "subgroup_metrics.csv", index=False)
    gaps.to_csv(csv_dir / "fairness_gaps.csv", index=False)

    summary = load_all_summaries(base, args.sites)
    # The per-ancestry n against each block's Overall row is the tables' only
    # internal redundancy, and the only automatic guard on the Barts
    # transcription; a mismatch means a mistyped or dropped row, so fail loudly.
    problems = check_totals(summary)
    if problems:
        raise ValueError(
            "Ancestry summary totals do not reconcile:\n  " + "\n  ".join(problems)
        )
    summary.to_csv(csv_dir / "ancestry_summary.csv", index=False)
    (table_dir / "ancestry_summary.tex").write_text(latex_table(summary))
    print(
        f"  ancestry summary: {len(summary)} rows across "
        f"{summary['site'].nunique()} site(s), totals reconcile"
    )

    print(
        f"External-validation fairness panel written to {fig_dir}/, "
        f"{csv_dir}/ and {table_dir}/"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--base-dir",
        default=DEFAULT_BASE_DIR,
        help=f"Root of the external-validation results tree (default: {DEFAULT_BASE_DIR}).",
    )
    p.add_argument(
        "--sites",
        nargs="*",
        default=None,
        help="Site directory names. Defaults to every site with a fairness_export/.",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())

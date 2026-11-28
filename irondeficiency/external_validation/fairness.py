"""Subgroup / fairness figures for the external-validation cohorts.

Mirrors the INTERVAL ``subgroup_evaluation`` DVC stage (2x2 sensitivity /
specificity / PPV / ROC AUC bars per dimension, plus an equalised-odds heatmap)
for the Barts and UCLH cohorts, in the external-validation panel's visual
convention: colour = model, hatched and translucent = zero-shot, solid =
fine-tuned.

The site keys below name input directories and output filenames only; the
figures themselves are labelled "Cluster A"/"Cluster B" via
:func:`irondeficiency.external_validation.style.site_label`, matching the
manuscript, which names each trust once in the Methods and not thereafter.

The inputs are the tidy tables produced on-site by
``external_validation_package/fairness_evaluation.py``, which never leaves the
secure VMs. Each site returns them in whatever form it can:

``<base>/<Site>/fairness_export/subgroup_metrics.csv`` + ``fairness_gaps.csv``
    Tidy CSVs (Barts: transcribed from screenshots, since that VM cannot export
    files).
``<base>/<Site>/fairness_export/<anything>.txt``
    The captured stdout of ``fairness_evaluation.print_tables`` (UCLH, which can
    export text). Parsed by :func:`parse_fairness_report`.

Both paths yield the same two frames, so downstream code is site-agnostic.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from irondeficiency.external_validation.style import (
    EXT_MODEL_COLORS,
    MODEL_ORDER,
    VARIANTS,
    leg_label,
    site_label,
)
from irondeficiency.figures import save_figure
from irondeficiency.paper_style import (
    FAIRNESS_HEATMAP_CMAP,
    FAIRNESS_HEATMAP_VMAX,
    FAIRNESS_HEATMAP_VMIN,
    check_heatmap_scale,
)

# Dimensions in plotting order; any dimension not listed is appended in the
# order it appears in the data.
DIMENSION_ORDER = ["Age", "Ancestry", "Haemoglobinopathy"]

SUBGROUP_COLUMNS = [
    "dimension",
    "subgroup",
    "model",
    "variant",
    "n",
    "n_pos",
    "sensitivity",
    "specificity",
    "ppv",
    "auroc",
]
GAP_COLUMNS = [
    "dimension",
    "model",
    "variant",
    "n_total",
    "n_groups",
    "tpr_gap",
    "fpr_gap",
    "equalized_odds_diff",
    "driven_by",
]

# Trailing fields of a printed row, i.e. everything after the free-text leading
# column (``subgroup`` may contain spaces, e.g. "Asian (Other)").
_SUBGROUP_TAIL = SUBGROUP_COLUMNS[2:]
_GAP_TAIL = GAP_COLUMNS[1:]

_SUB_HEADER = "PER-SUBGROUP METRICS"
_GAP_HEADER = "FAIRNESS GAPS"
_DIM_RE = re.compile(r"^---\s+(.*?)\s+---$")
_COHORT_RE = re.compile(
    r"NAID cohort:\s*([\d,]+)\s*rows.*?([\d,]+)\s*positive", re.IGNORECASE
)


def _to_number(token: str) -> float:
    """Parse one printed numeric cell, mapping pandas' NaN spellings to NaN."""
    if token.lower() in {"nan", "none", "<na>", "na"}:
        return np.nan
    return float(token)


def _split_row(line: str, tail: list[str]) -> dict | None:
    """Split a printed row into ``{leading_column: str, **tail_fields}``.

    ``DataFrame.to_string`` right-aligns columns and separates them with runs of
    spaces, but the leading column's own values may contain spaces. The tail has
    a known, fixed width and none of its fields contain spaces, so the row is
    parsed from the right: the last ``len(tail)`` tokens are the tail fields and
    whatever remains is the leading column.

    Returns ``None`` for lines that do not have enough tokens to be a data row.
    """
    tokens = line.split()
    if len(tokens) <= len(tail):
        return None
    head, tail_tokens = tokens[: -len(tail)], tokens[-len(tail) :]
    row: dict = {}
    for name, token in zip(tail, tail_tokens):
        row[name] = token if name in {"model", "variant", "driven_by"} else _to_number(token)
    for name in ("n", "n_pos", "n_total", "n_groups"):
        if name in row and pd.notna(row[name]):
            row[name] = int(row[name])
    row["_head"] = " ".join(head)
    return row


def parse_fairness_report(text: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Parse the stdout of ``fairness_evaluation.print_tables``.

    Parameters
    ----------
    text:
        Captured output containing the ``PER-SUBGROUP METRICS`` and
        ``FAIRNESS GAPS`` blocks. Any surrounding text (the cohort/model
        discovery preamble, shell noise) is ignored, except that the
        ``NAID cohort:`` line is read into the returned manifest when present.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, dict]
        ``(subgroup_metrics, fairness_gaps, manifest)`` with the same columns as
        the frames returned by ``fairness_evaluation.run_fairness_analysis``.
        The manifest carries ``cohort_n`` / ``cohort_pos`` when the preamble was
        included in *text*.
    """
    section: str | None = None
    dimension: str | None = None
    sub_rows: list[dict] = []
    gap_rows: list[dict] = []
    manifest: dict = {}

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or set(line.strip()) <= {"="}:
            continue

        cohort = _COHORT_RE.search(line)
        if cohort:
            manifest["cohort_n"] = int(cohort.group(1).replace(",", ""))
            manifest["cohort_pos"] = int(cohort.group(2).replace(",", ""))
            continue
        if _SUB_HEADER in line:
            section, dimension = "subgroup", None
            continue
        if _GAP_HEADER in line:
            section = "gaps"
            continue
        if section is None:
            continue

        dim_match = _DIM_RE.match(line.strip())
        if dim_match:
            dimension = dim_match.group(1)
            continue

        stripped = line.split()
        if not stripped:
            continue
        # Skip each block's header row and the "no subgroups met..." notes.
        if stripped[0] in {"subgroup", "dimension"} or line.strip().startswith("("):
            continue

        if section == "subgroup":
            row = _split_row(line, _SUBGROUP_TAIL)
            if row is None or dimension is None:
                continue
            row["subgroup"], row["dimension"] = row.pop("_head"), dimension
            sub_rows.append(row)
        else:
            row = _split_row(line, _GAP_TAIL)
            if row is None:
                continue
            row["dimension"] = row.pop("_head")
            gap_rows.append(row)

    sub = pd.DataFrame(sub_rows, columns=SUBGROUP_COLUMNS)
    gaps = pd.DataFrame(gap_rows, columns=GAP_COLUMNS)
    return sub, gaps, manifest


def load_site_fairness(base: Path, site: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one site's fairness tables, from CSVs or from a printed-report TXT.

    Parameters
    ----------
    base:
        Root ``external_validation_results`` directory.
    site:
        Site directory name (e.g. ``"Barts"``).

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        ``(subgroup_metrics, fairness_gaps)``, each stamped with a ``site``
        column.

    Raises
    ------
    FileNotFoundError
        If the site has neither the CSV pair nor a ``.txt`` report.
    """
    export = Path(base) / site / "fairness_export"
    sub_csv, gap_csv = export / "subgroup_metrics.csv", export / "fairness_gaps.csv"

    if sub_csv.exists() and gap_csv.exists():
        sub, gaps = pd.read_csv(sub_csv), pd.read_csv(gap_csv)
    else:
        reports = sorted(export.glob("*.txt"))
        if not reports:
            raise FileNotFoundError(
                f"No fairness tables for site {site!r}: expected {sub_csv.name} + "
                f"{gap_csv.name}, or a printed-report *.txt, under {export}/"
            )
        sub, gaps, _ = parse_fairness_report(reports[0].read_text())

    for frame in (sub, gaps):
        frame["site"] = site
    return sub, gaps


def discover_sites(base: Path, sites: list[str] | None = None) -> list[str]:
    """Site directories under *base* that carry a ``fairness_export/``.

    Sites are returned in ``style.SITE_ORDER`` where known, then alphabetically.
    Restricting to what is actually present lets the stage run with one site now
    and pick up the second when its export lands.
    """
    from irondeficiency.external_validation.style import SITE_ORDER

    if sites:
        return sites
    found = [p.parent.name for p in Path(base).glob("*/fairness_export")]
    ranked = sorted(
        found,
        key=lambda s: (SITE_ORDER.index(s) if s in SITE_ORDER else len(SITE_ORDER), s),
    )
    return ranked


def load_all_fairness(
    base: Path, sites: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate :func:`load_site_fairness` across *sites*."""
    sites = discover_sites(base, sites)
    if not sites:
        raise FileNotFoundError(f"No */fairness_export/ directories under {base}/")
    subs, gaps = zip(*(load_site_fairness(base, s) for s in sites))
    return (
        pd.concat(subs, ignore_index=True),
        pd.concat(gaps, ignore_index=True),
    )


def ordered_dimensions(df: pd.DataFrame) -> list[str]:
    """Dimensions present in *df*, canonical ones first."""
    present = list(pd.unique(df["dimension"]))
    known = [d for d in DIMENSION_ORDER if d in present]
    return known + [d for d in present if d not in known]


def _ordered_subgroups(dim_df: pd.DataFrame) -> list[str]:
    """Subgroup axis order: first appearance, which preserves the on-site
    categorical order (``<25, 25-29, ...``) rather than sorting alphabetically."""
    return list(pd.unique(dim_df["subgroup"]))


def plot_subgroup_dimension(
    sub: pd.DataFrame, site: str, dimension: str, fig_dir: Path
) -> Path | None:
    """Save ``fig_subgroup_<site>_<dimension>.pdf`` (+ svg) for one site.

    A 2x2 grid of sensitivity / specificity / PPV / ROC AUC, with one bar per
    model x variant within each subgroup. Subgroups a model did not score (it
    fell below the site's minimum group size) are left blank rather than zero.

    Parameters
    ----------
    sub:
        Combined per-subgroup metrics table.
    site, dimension:
        Site and dimension to plot.
    fig_dir:
        Output directory.

    Returns
    -------
    pathlib.Path or None
        The written PDF path, or ``None`` if there was nothing to plot.
    """
    dim_df = sub[(sub["site"] == site) & (sub["dimension"] == dimension)]
    if dim_df.empty:
        return None

    groups = _ordered_subgroups(dim_df)
    metrics = [
        ("sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
        ("ppv", "PPV"),
        ("auroc", "ROC AUC"),
    ]
    series = [(m, v) for v in VARIANTS for m in MODEL_ORDER]
    n_series = len(series)
    width = 0.13
    x = np.arange(len(groups), dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    for ax, (col, title) in zip(axes.ravel(), metrics):
        for k, (model, variant) in enumerate(series):
            vals = []
            for g in groups:
                cell = dim_df[
                    (dim_df["subgroup"] == g)
                    & (dim_df["model"] == model)
                    & (dim_df["variant"] == variant)
                ]
                vals.append(cell[col].iloc[0] if len(cell) else np.nan)
            ax.bar(
                x + (k - (n_series - 1) / 2) * width,
                vals,
                width=width,
                color=EXT_MODEL_COLORS[model],
                alpha=1.0 if variant == "Fine-tuned" else 0.45,
                hatch=None if variant == "Fine-tuned" else "///",
                edgecolor="white",
                lw=0.4,
            )

        if col == "auroc":
            # Cohort size per subgroup, taken from the widest-coverage model so
            # the annotation describes the site's cohort rather than one model's
            # scored subset (coverage varies a lot: R-CBC needs an XN sample and
            # fine-tuned models only score the held-out test split).
            for idx, g in enumerate(groups):
                cell = dim_df[dim_df["subgroup"] == g]
                if cell.empty:
                    continue
                top = cell[col].astype(float)
                y = min(float(top.max()) + 0.03, 1.03) if top.notna().any() else 0.03
                ax.text(
                    x[idx], y, f"n={int(cell['n'].max())}",
                    ha="center", va="bottom", fontsize=5.4,
                )

        ax.set_xticks(x)
        # Many subgroups (e.g. eight ancestries) collide when centred, so rotate
        # them; few enough to fit are wrapped and left horizontal.
        if len(groups) > 6:
            ax.set_xticklabels(groups, fontsize=6, rotation=30, ha="right")
        else:
            ax.set_xticklabels([textwrap.fill(str(g), 12) for g in groups], fontsize=6)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel(title)
        ax.tick_params(axis="x", which="both", top=False, bottom=False, length=0)
    for ax in axes[1]:
        ax.set_xlabel(dimension)

    # No per-figure legend: the panels share one standalone legend written by
    # plot_legend(), to be composited alongside them.
    fig.suptitle(f"{site_label(site)} — {dimension}", fontsize=9)
    fig.tight_layout()

    dest = Path(fig_dir) / f"fig_subgroup_{site}_{dimension.lower()}.pdf"
    save_figure(fig, dest, svg=True)
    return dest


def _series_handles() -> list[Patch]:
    """One legend patch per model x variant, styled exactly as the bars are."""
    return [
        Patch(
            facecolor=EXT_MODEL_COLORS[model],
            alpha=1.0 if variant == "Fine-tuned" else 0.45,
            hatch=None if variant == "Fine-tuned" else "///",
            edgecolor="white",
            lw=0.4,
            label=leg_label(model, variant),
        )
        for variant in VARIANTS
        for model in MODEL_ORDER
    ]


def plot_legend(fig_dir: Path) -> Path:
    """Save the shared ``fig_legend.pdf`` (+ svg) for the subgroup panels.

    A standalone legend in the style of ``ML_results_panel``'s: one entry per
    model x variant, each drawn with the same colour, hatch and alpha as the
    corresponding bars, so a single legend serves every subgroup figure when the
    panels are composited.
    """
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    ax.legend(
        handles=_series_handles(),
        loc="center",
        frameon=True,
        framealpha=1,
        facecolor="white",
        fontsize=7,
    )
    ax.axis("off")

    dest = Path(fig_dir) / "fig_legend.pdf"
    save_figure(fig, dest, svg=True)
    return dest


def plot_fairness_heatmap(gaps: pd.DataFrame, fig_dir: Path) -> Path:
    """Save ``fig_fairness_heatmap.pdf`` (+ svg): equalised-odds difference.

    One panel per site, rows = dimension, columns = model x variant. Blank cells
    are dimensions a model could not be scored on (fewer than two subgroups
    survived the site's minimum group size).
    """
    sites = [s for s in pd.unique(gaps["site"])]
    columns = pd.MultiIndex.from_tuples(
        [(m, v) for v in VARIANTS for m in MODEL_ORDER], names=["model", "variant"]
    )
    dims = ordered_dimensions(gaps)

    fig, axes = plt.subplots(
        1, len(sites), figsize=(3.9 * len(sites), 2.2), squeeze=False, sharey=True
    )
    check_heatmap_scale(gaps["equalized_odds_diff"], "External validation fairness heatmap")
    for ax, site in zip(axes[0], sites):
        g = gaps[gaps["site"] == site]
        grid = (
            g.pivot_table(
                index="dimension", columns=["model", "variant"],
                values="equalized_odds_diff", aggfunc="first",
            )
            .reindex(index=dims)
            .reindex(columns=columns)
        )
        sns.heatmap(
            grid, annot=True, fmt=".3f", cmap=FAIRNESS_HEATMAP_CMAP,
            vmin=FAIRNESS_HEATMAP_VMIN, vmax=FAIRNESS_HEATMAP_VMAX,
            ax=ax, cbar=False, annot_kws={"fontsize": 6},
            linewidths=0.5, linecolor="white",
        )
        ax.set_title(site_label(site), fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(
            [f"{m}\n{v}" for m, v in columns], fontsize=5.6, rotation=0,
        )
        ax.tick_params(axis="both", which="both", length=0)
    axes[0][0].set_ylabel("")
    fig.suptitle("Equalised odds difference", fontsize=9)
    fig.tight_layout()

    dest = Path(fig_dir) / "fig_fairness_heatmap.pdf"
    save_figure(fig, dest, svg=True)
    return dest

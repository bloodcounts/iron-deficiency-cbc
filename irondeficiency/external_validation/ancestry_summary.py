"""Per-ancestry haematology summary tables for the external-validation cohorts.

The demographic counterpart of :mod:`irondeficiency.external_validation.fairness`:
where that module reports how the models *perform* within each ancestry group,
this one reports what the groups themselves look like -- haemoglobin, MCV and
MCH by ancestry and iron status. It is the context a reader needs to interpret
the fairness panels, since a model's subgroup performance and the subgroup's
underlying red-cell indices are not independent.

Like the fairness tables, these summaries are produced on-site and cannot be
recomputed here. Each site returns them in whatever form it can:

``<base>/<Site>/ancestry_summary_export/ancestry_summary.csv``
    Barts transcribed from screenshots (that VM cannot export files); UCLH
    exported directly. Both land in the same schema.

The rendered LaTeX is pasted into the manuscript rather than ``\\input``: the
Springer Nature template forbids including other .tex files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Renamed on load: the on-site column headers carry their units inline and a
# non-ASCII "±", neither of which survives contact with LaTeX or attribute access.
COLUMN_MAP = {
    "Group": "group",
    "Ancestry": "ancestry",
    "N": "n",
    "HGB (g/L) Mean ± SD": "hgb_mean_sd",
    "HGB (g/L) Median (IQR)": "hgb_median_iqr",
    "MCV (fL) Mean ± SD": "mcv_mean_sd",
    "MCV (fL) Median (IQR)": "mcv_median_iqr",
    "MCH (pg) Mean ± SD": "mch_mean_sd",
    "MCH (pg) Median (IQR)": "mch_median_iqr",
}

# The row that aggregates the others, and so is excluded from the totals check.
OVERALL = "Overall"

# Iron-status rows in display order.
GROUP_ORDER = ["Iron deficient", "Iron replete"]

MEASURES = [
    ("hgb", r"Haemoglobin (\si{\gram\per\litre})"),
    ("mcv", r"MCV (\si{\femto\litre})"),
    ("mch", r"MCH (\si{\pico\gram})"),
]


def load_site_summary(base: Path, site: str) -> pd.DataFrame:
    """Load one site's per-ancestry summary table.

    Parameters
    ----------
    base:
        Root ``external_validation_results`` directory.
    site:
        Site directory name (e.g. ``"Barts"``).

    Returns
    -------
    pandas.DataFrame
        Tidy frame with the columns of :data:`COLUMN_MAP` plus ``site``. ``n`` is
        an integer: the on-site tables print thousands separators, so "1,464"
        would otherwise load as a string.

    Raises
    ------
    FileNotFoundError
        If the site has no ``ancestry_summary_export/ancestry_summary.csv``.
    """
    path = Path(base) / site / "ancestry_summary_export" / "ancestry_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"No ancestry summary for site {site!r}: expected {path}")

    df = pd.read_csv(path, index_col=0)
    missing = set(COLUMN_MAP) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    df = df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]
    df["n"] = df["n"].astype(str).str.replace(",", "", regex=False).astype(int)
    df["site"] = site
    return df.reset_index(drop=True)


def discover_sites(base: Path, sites: list[str] | None = None) -> list[str]:
    """Site directories under *base* that carry an ``ancestry_summary_export/``.

    Ordered by ``style.SITE_ORDER`` where known, then alphabetically, so the
    stage runs with whichever sites have reported so far.
    """
    from irondeficiency.external_validation.style import SITE_ORDER

    if sites:
        return sites
    found = [p.parent.name for p in Path(base).glob("*/ancestry_summary_export")]
    return sorted(
        found,
        key=lambda s: (SITE_ORDER.index(s) if s in SITE_ORDER else len(SITE_ORDER), s),
    )


def load_all_summaries(base: Path, sites: list[str] | None = None) -> pd.DataFrame:
    """Concatenate :func:`load_site_summary` across *sites*."""
    sites = discover_sites(base, sites)
    if not sites:
        raise FileNotFoundError(f"No */ancestry_summary_export/ directories under {base}/")
    return pd.concat(
        [load_site_summary(base, s) for s in sites], ignore_index=True
    )


def check_totals(df: pd.DataFrame) -> list[str]:
    """Check each site/group's per-ancestry ``n`` against its ``Overall`` row.

    The tables' one piece of internal redundancy, and the only automatic guard
    on the Barts transcription. A mismatch means a row was mistyped or dropped.

    Returns
    -------
    list[str]
        One message per failing site/group; empty when every total reconciles.
    """
    problems = []
    for (site, group), block in df.groupby(["site", "group"], sort=False):
        overall = block[block["ancestry"] == OVERALL]["n"]
        parts = block[block["ancestry"] != OVERALL]["n"]
        if overall.empty:
            problems.append(f"{site}/{group}: no {OVERALL} row to check against")
            continue
        if int(parts.sum()) != int(overall.iloc[0]):
            problems.append(
                f"{site}/{group}: ancestry rows sum to {int(parts.sum())} "
                f"but {OVERALL} says {int(overall.iloc[0])}"
            )
    return problems


def _tex_escape_stat(value: str) -> str:
    """Render one printed statistic as LaTeX.

    The on-site tables use "mean ± SD" and en-dashed IQR ranges, both of which
    need maths mode or a macro to typeset; percent signs would start a comment.
    """
    text = str(value).strip()
    text = text.replace("±", r"$\pm$")
    # En dash inside "(a-b)" IQRs: keep it, but as an explicit range dash.
    text = text.replace("–", "--")
    return text.replace("%", r"\%")


N_COLUMNS = 2 + 2 * len(MEASURES)


def _site_block(df: pd.DataFrame, site: str) -> list[str]:
    """The LaTeX body rows for one site, iron-deficient block then replete.

    Site and iron status are carried by a spanning header row above each block
    rather than by two repeated columns. With six statistic columns the table is
    already at the page's width limit, and two columns of near-constant text
    would push it well past what ``\\resizebox`` can absorb legibly.
    """
    from irondeficiency.external_validation.style import site_label

    rows: list[str] = []
    for group in GROUP_ORDER:
        block = df[(df["site"] == site) & (df["group"] == group)]
        if block.empty:
            continue
        rows.append(
            rf"\multicolumn{{{N_COLUMNS}}}{{@{{}}l}}{{\textbf{{{site_label(site)}"
            rf" --- {group.lower()}}}}} \\"
        )
        for _, row in block.iterrows():
            ancestry = (
                rf"\textit{{{row['ancestry']}}}"
                if row["ancestry"] == OVERALL
                else rf"\quad {row['ancestry']}"
            )
            cells = [
                _tex_escape_stat(row[f"{m}_{stat}"])
                for m, _ in MEASURES
                for stat in ("mean_sd", "median_iqr")
            ]
            rows.append(
                f"{ancestry} & \\num{{{row['n']}}} & " + " & ".join(cells) + r" \\"
            )
        rows.append(r"\addlinespace")
    return rows


def latex_table(df: pd.DataFrame) -> str:
    """Render the combined per-ancestry summary as a LaTeX table body.

    Returns
    -------
    str
        A complete ``tabular`` environment (booktabs, matching the manuscript's
        other supplementary tables), ready to paste inside a ``tableorg``. The
        caption is written by hand in the manuscript, since it has to state the
        cohort definition, which these tables do not themselves carry.
    """
    header_top = (
        r"Ancestry & $n$ & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{title}}}" for _, title in MEASURES)
        + r" \\"
    )
    cmids = " ".join(
        rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(MEASURES))
    )
    header_sub = (
        r" & & "
        + " & ".join([r"Mean $\pm$ SD & Median (IQR)"] * len(MEASURES))
        + r" \\"
    )

    lines = [
        r"\begin{tabular}{l r r r r r r r}",
        r"\toprule",
        header_top,
        cmids,
        header_sub,
        r"\midrule",
    ]
    for site in df["site"].drop_duplicates():
        lines += _site_block(df, site)
    # The last block already closed with \addlinespace; drop it before the rule.
    if lines[-1] == r"\addlinespace":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"

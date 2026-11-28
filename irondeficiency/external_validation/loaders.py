"""Load and concatenate the per-site external-validation exports.

Replaces the hard-coded Mac ``BASE`` path in the off-repo render scripts with a
repo-relative base directory. Each site's aggregate CSVs live under
``<base>/<Site>/plot_data_export/``; the two on-site-derived sweep tables live
under ``<base>/aggregate_inputs/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from irondeficiency.external_validation.style import SITE_ORDER, parse_model


def _plot_data_export(base: Path, site: str) -> Path:
    return Path(base) / site / "plot_data_export"


def load_all_sites(base: Path, name: str, sites: list[str] | None = None) -> pd.DataFrame:
    """Concatenate ``plot_data_export/<name>`` across sites.

    Each site's frame is stamped with a ``site`` column (the capitalised
    directory name in *sites*). When the frame carries a ``model`` column, a
    ``label`` (paper display name) and ``finetuned`` (bool) column are added via
    :func:`~irondeficiency.external_validation.style.parse_model`.

    Parameters
    ----------
    base:
        Root ``external_validation_results`` directory.
    name:
        CSV file name inside each site's ``plot_data_export/`` (e.g.
        ``"roc_curves.csv"``).
    sites:
        Site directory names; defaults to
        :data:`~irondeficiency.external_validation.style.SITE_ORDER`.
    """
    sites = sites or SITE_ORDER
    frames = []
    for site in sites:
        df = pd.read_csv(_plot_data_export(base, site) / name)
        df["site"] = site
        if "model" in df.columns:
            parsed = df["model"].apply(parse_model)
            df["label"] = [lab for lab, _ in parsed]
            df["finetuned"] = [ft for _, ft in parsed]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_cohort_counts(base: Path, sites: list[str] | None = None) -> dict[str, dict]:
    """Per-site ``{site: {"n": int, "prev": float}}`` from each ``manifest.json``."""
    sites = sites or SITE_ORDER
    out: dict[str, dict] = {}
    for site in sites:
        manifest = json.loads((_plot_data_export(base, site) / "manifest.json").read_text())
        cc = manifest["cohort_counts"]
        out[site] = {"n": cc["n"], "prev": cc["prevalence"]}
    return out


def load_conventional(base: Path, sites: list[str] | None = None) -> pd.DataFrame:
    """Conventional-screening operating point per site.

    Reads the ``conventional_screening`` row of each site's
    ``metrics_tables/metrics_naid_ferr30.csv`` and returns a frame with
    ``site, n, sensitivity, specificity, ppv, npv, prevalence``.
    """
    sites = sites or SITE_ORDER
    rows = []
    for site in sites:
        mt = pd.read_csv(_plot_data_export(base, site) / "metrics_tables" / "metrics_naid_ferr30.csv")
        c = mt[mt["model"] == "conventional_screening"].iloc[0]
        rows.append(
            {
                "site": site,
                "n": c["n"],
                "sensitivity": c["sensitivity"],
                "specificity": c["specificity"],
                "ppv": c["ppv"],
                "npv": c["npv"],
                "prevalence": c["prevalence"],
            }
        )
    return pd.DataFrame(rows)


def load_sweep(agg_dir: Path) -> pd.DataFrame:
    """Fine-tune training-size sweep (``aggregate_inputs/sweep_learning_curve.csv``)."""
    return pd.read_csv(Path(agg_dir) / "sweep_learning_curve.csv")


def load_sweep_zeroshot(agg_dir: Path) -> pd.DataFrame:
    """Zero-shot reference lifts (``aggregate_inputs/sweep_zeroshot_reference.csv``)."""
    return pd.read_csv(Path(agg_dir) / "sweep_zeroshot_reference.csv")

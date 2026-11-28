"""Decision-curve (net-benefit) analysis for the external-validation cohorts.

Ported from the off-repo ``render_decision_curve.py``: a 2x2 grid with rows =
zero-shot / fine-tuned and columns = sites. Each cell overlays test-all
(dashed grey), test-none (zero line), conventional screening (dotted black) and
the three model curves, with reference threshold-probability gridlines at
0.05/0.10/0.20 annotated by their FP:TP ratio.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from irondeficiency.external_validation.style import (
    CONV_COLOR,
    EXT_MODEL_COLORS,
    MODEL_ORDER,
    SITE_ORDER,
    TREAT_ALL_COLOR,
    VARIANTS,
    leg_label,
    parse_model,
    site_label,
)
from irondeficiency.figures import save_figure

REF_PTS = [0.05, 0.10, 0.20]


def _series_info(series: str) -> tuple[str | None, str | None]:
    """Map a ``decision_curve.csv`` series to ``(label, variant)``."""
    if series == "treat_all":
        return ("Test all", None)
    if series == "treat_none":
        return ("Test none", None)
    if series == "conventional_screening":
        return ("Conventional", "Screening")
    lab, ft = parse_model(series)
    return (lab, "Fine-tuned" if ft else "Zero-shot")


def _fp_per_tp(pt: float) -> float:
    return (1 - pt) / pt


def plot_decision_curve(dca: pd.DataFrame, fig_dir: Path) -> None:
    """Save ``fig_decision_curve.pdf`` (+ svg)."""
    dca = dca.copy()
    dca[["dlabel", "dvariant"]] = dca["series"].apply(lambda s: pd.Series(_series_info(s)))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), sharex=True, sharey=True)
    for j, site in enumerate(SITE_ORDER):
        d_all = dca[(dca.site == site) & (dca.series == "treat_all")].sort_values("pt")
        d_conv = dca[
            (dca.site == site) & (dca.series == "conventional_screening")
        ].sort_values("pt")
        for i, variant in enumerate(VARIANTS):
            ax = axes[i, j]
            for pt in REF_PTS:
                ax.axvline(pt, color="0.8", lw=0.7, ls="-", zorder=0)
            ax.axhline(0, color="0.5", lw=0.9, ls="-", zorder=1)
            ax.plot(d_all.pt, d_all.net_benefit, color=TREAT_ALL_COLOR, lw=1.1, ls="--", zorder=1)
            for m in MODEL_ORDER:
                c = EXT_MODEL_COLORS[m]
                sub = dca[
                    (dca.site == site) & (dca.dlabel == m) & (dca.dvariant == variant)
                ].sort_values("pt")
                ax.plot(sub.pt, sub.net_benefit, color=c, lw=1.8, label=leg_label(m))
            ax.plot(
                d_conv.pt, d_conv.net_benefit, color=CONV_COLOR, lw=1.4, ls=":",
                label="Conventional screening",
            )
            ax.set_xlim(0, 0.5)
            ax.set_ylim(-0.05, 0.21)
            if i == 0:
                ax.set_title(site_label(site), fontsize=8, loc="center")
            if j == 0:
                ax.set_ylabel(f"{variant}\n\nNet benefit", fontsize=7.5)
            if i == 1:
                ax.set_xlabel("Threshold probability $p_t$")
            if i == 0:
                for pt in REF_PTS:
                    ax.text(
                        pt + 0.006, 0.202, f"{_fp_per_tp(pt):.0f}:1", fontsize=5.2,
                        color="0.5", ha="left", va="top", rotation=90,
                    )

    # test-all / test-none labels placed clear of the glyphs (as in the shipped
    # figure): "test none" just above the zero line at the left edge; "test all"
    # anchored on its declining diagonal with a short leader up-left.
    for i in range(2):
        for j, site in enumerate(SITE_ORDER):
            ax = axes[i, j]
            d_all = dca[(dca.site == site) & (dca.series == "treat_all")].sort_values("pt")
            ax.text(0.008, 0.006, "test none", fontsize=6, color="0.45", va="bottom", ha="left")
            ya = 0.135
            xa = float(np.interp(ya, d_all.net_benefit[::-1], d_all.pt[::-1]))
            ax.annotate(
                "test all", xy=(xa, ya), xytext=(xa + 0.10, ya + 0.03), fontsize=6,
                color="0.5", va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5),
            )

    h, l = axes[1, 0].get_legend_handles_labels()
    axes[0, 1].legend(h, l, loc="upper right", fontsize=6, frameon=False)
    fig.tight_layout()
    save_figure(fig, Path(fig_dir) / "fig_decision_curve.pdf", svg=True)

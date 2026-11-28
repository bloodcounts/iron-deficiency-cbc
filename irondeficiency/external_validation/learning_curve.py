"""Fine-tuning learning curves (AP-lift vs training-set size).

Ported from the off-repo ``render_learning_curve.py``, but reading the sweep and
zero-shot-reference tables from ``aggregate_inputs/`` instead of the inline dicts
the original hard-coded. Per site, each model's fine-tuned AP-lift is plotted
against fine-tuning set size (log x) with a +/-SD band, and its zero-shot
(transferred) lift is drawn as a horizontal dashed reference.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from irondeficiency.external_validation.style import (
    EXT_MODEL_COLORS,
    MODEL_ORDER,
    SITE_ORDER,
    leg_label,
    site_label,
)
from irondeficiency.figures import save_figure


def plot_learning_curve(
    sweep: pd.DataFrame, zeroshot: pd.DataFrame, fig_dir: Path
) -> None:
    """Save ``fig_learning_curve.pdf`` (+ svg)."""
    zs_lift = {
        (r.site, r.model): r.lift for r in zeroshot.itertuples(index=False)
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, site in zip(axes, SITE_ORDER):
        for m in MODEL_ORDER:
            c = EXT_MODEL_COLORS[m]
            g = sweep[(sweep.site == site) & (sweep.model == m)].sort_values("n_train")
            zs = zs_lift[(site, m)]
            ax.axhline(zs, color=c, lw=1.0, ls=(0, (4, 2)), alpha=0.55, zorder=1)
            ax.fill_between(
                g.n_train, g.ap_lift - g.ap_lift_sd, g.ap_lift + g.ap_lift_sd,
                color=c, alpha=0.15, lw=0, zorder=2,
            )
            ax.plot(
                g.n_train, g.ap_lift, "-o", color=c, ms=3.2, lw=1.6, zorder=3,
                label=leg_label(m),
            )
        ax.set_xscale("log")
        ax.set_xlabel("Fine-tuning set size (samples)")
        ax.set_title(site_label(site), fontsize=8, fontweight="bold")
        ax.grid(True, which="major", axis="both", color="0.9", lw=0.5, zorder=0)
    axes[0].set_ylabel("AP lift  (average precision / prevalence)")
    hleg = [
        Line2D([], [], color=EXT_MODEL_COLORS[m], marker="o", ms=3.2, lw=1.6, label=leg_label(m))
        for m in MODEL_ORDER
    ]
    hleg += [
        Line2D([], [], color="0.4", lw=1.0, ls=(0, (4, 2)), label="Zero-shot (transferred)"),
        Line2D([], [], color="0.4", marker="o", ms=3.2, lw=1.6, label="Fine-tuned (local)"),
    ]
    axes[0].legend(
        handles=hleg, loc="upper right", fontsize=5.8, frameon=False, ncol=1,
        handletextpad=0.5, labelspacing=0.3,
    )
    fig.tight_layout()
    save_figure(fig, Path(fig_dir) / "fig_learning_curve.pdf", svg=True)

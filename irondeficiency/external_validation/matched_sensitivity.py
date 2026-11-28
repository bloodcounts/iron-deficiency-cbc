"""Sensitivity at conventional-screening specificity (point estimates).

Ported from the off-repo ``render_matched_sensitivity.py``: per-site grouped bars
of each model's sensitivity when its threshold is matched to the conventional-
screening specificity, with zero-shot (hatched, translucent) vs fine-tuned (solid)
bars and a dashed conventional-screening reference line.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from irondeficiency.external_validation.style import (
    CONV_COLOR,
    EXT_MODEL_COLORS,
    MODEL_ORDER,
    SITE_ORDER,
    VARIANTS,
    leg_label,
    site_label,
)
from irondeficiency.figures import save_figure


def plot_matched_sensitivity(ms: pd.DataFrame, conv: pd.DataFrame, fig_dir: Path) -> None:
    """Save ``fig_matched_sensitivity.pdf`` (+ svg)."""
    ms = ms.copy()
    ms["variant"] = np.where(ms["finetuned"], "Fine-tuned", "Zero-shot")

    xpos = np.arange(len(MODEL_ORDER))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, site in zip(axes, SITE_ORDER):
        cc = conv[conv.site == site].iloc[0]
        for k, variant in enumerate(VARIANTS):
            vals = []
            for m in MODEL_ORDER:
                sub = ms[(ms.site == site) & (ms.label == m) & (ms.variant == variant)]
                vals.append(sub.sensitivity.iloc[0] if len(sub) else np.nan)
            offs = (k - 0.5) * width
            ax.bar(
                xpos + offs, vals, width,
                color=[EXT_MODEL_COLORS[m] for m in MODEL_ORDER],
                alpha=1.0 if variant == "Fine-tuned" else 0.45,
                edgecolor="white", lw=0.6,
                hatch=None if variant == "Fine-tuned" else "///",
            )
            for xb, v in zip(xpos + offs, vals):
                if pd.notna(v):
                    ax.text(xb, v + 0.012, f"{v:.0%}", ha="center", va="bottom", fontsize=5.6)
        ax.axhline(cc.sensitivity, color=CONV_COLOR, lw=1.2, ls="--", zorder=5)
        ax.text(
            3.28, cc.sensitivity + 0.014, f"conventional {cc.sensitivity:.0%}",
            color=CONV_COLOR, fontsize=6, va="bottom", ha="right",
        )
        ax.set_title(site_label(site), fontsize=8, loc="center")
        ax.set_xticks(xpos)
        ax.set_xticklabels(
            [leg_label(m).replace(" (DeepCBC)", "\n(DeepCBC)") for m in MODEL_ORDER],
            fontsize=7,
        )
        ax.set_ylim(0, 0.85)
        ax.set_xlim(-0.6, 3.3)
    axes[0].set_ylabel("Sensitivity at conventional-screening specificity")
    hleg = [
        Patch(facecolor="0.5", alpha=0.45, hatch="///", edgecolor="white", label="Zero-shot"),
        Patch(facecolor="0.5", edgecolor="white", label="Fine-tuned"),
    ]
    axes[0].legend(handles=hleg, loc="upper left", fontsize=6, frameon=False)
    fig.tight_layout()
    save_figure(fig, Path(fig_dir) / "fig_matched_sensitivity.pdf", svg=True)

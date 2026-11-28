"""Per-site ROC and PR panels for the external-validation cohorts.

Ported from the off-repo ``render_roc_pr.py``: a 1x2 (per-site) panel per figure,
each model drawn in its colour with solid = zero-shot / dashed = fine-tuned, the
conventional-screening operating point as a black star, and a chance/prevalence
reference. Geometry is preserved from the shipped figures; the paper style
(applied by the calling script) supplies fonts, palette and output settings.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from irondeficiency.external_validation.style import (
    CONV_COLOR,
    EXT_MODEL_COLORS,
    MODEL_ORDER,
    SITE_ORDER,
    VARIANT_LS,
    VARIANTS,
    leg_label,
    site_label,
)
from irondeficiency.figures import save_figure


def _variant_legend_handles():
    """Two compact legend blocks: colour = model, line style = variant."""
    model_h = [
        Line2D([], [], color=EXT_MODEL_COLORS[m], lw=1.8, label=leg_label(m))
        for m in MODEL_ORDER
    ]
    var_h = [
        Line2D([], [], color="0.35", lw=1.6, ls=VARIANT_LS[v], label=v) for v in VARIANTS
    ]
    return model_h, var_h


def _conv_handle():
    return Line2D(
        [], [], color=CONV_COLOR, marker="*", ms=10, lw=0, mec="white", mew=0.5,
        label="Conventional screening",
    )


def plot_roc(roc, conv, cohort_counts, fig_dir: Path) -> None:
    """Save ``fig_roc.pdf`` (+ svg): per-site ROC curves for all models/variants."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharex=True, sharey=True)
    for ax, site in zip(axes, SITE_ORDER):
        for m in MODEL_ORDER:
            c = EXT_MODEL_COLORS[m]
            for variant in VARIANTS:
                ft = variant == "Fine-tuned"
                sub = roc[
                    (roc.site == site) & (roc.label == m) & (roc.finetuned == ft)
                ].sort_values("fpr")
                ax.plot(
                    sub.fpr, sub.tpr, color=c, ls=VARIANT_LS[variant],
                    lw=1.7 if not ft else 1.5, alpha=0.95 if not ft else 0.9,
                )
        cc = conv[conv.site == site].iloc[0]
        ax.plot(
            1 - cc.specificity, cc.sensitivity, "*", color=CONV_COLOR, ms=12,
            mec="white", mew=0.6, zorder=6,
        )
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=":", zorder=0)
        ax.set_title(f"{site_label(site)}  (n={cohort_counts[site]['n']:,})", fontsize=8)
        ax.set_xlabel("False positive rate (1 − specificity)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
    axes[0].set_ylabel("True positive rate (sensitivity)")
    model_h, var_h = _variant_legend_handles()
    axes[0].legend(
        handles=model_h + var_h + [_conv_handle()], loc="lower right", fontsize=6,
        frameon=False, labelspacing=0.3, handletextpad=0.6,
    )
    fig.tight_layout()
    save_figure(fig, Path(fig_dir) / "fig_roc.pdf", svg=True)


def plot_pr(pr, conv, cohort_counts, fig_dir: Path) -> None:
    """Save ``fig_pr.pdf`` (+ svg): per-site precision-recall curves."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharex=True, sharey=True)
    for ax, site in zip(axes, SITE_ORDER):
        for m in MODEL_ORDER:
            c = EXT_MODEL_COLORS[m]
            for variant in VARIANTS:
                ft = variant == "Fine-tuned"
                sub = pr[
                    (pr.site == site) & (pr.label == m) & (pr.finetuned == ft)
                ].sort_values("recall")
                ax.plot(
                    sub.recall, sub.precision, color=c, ls=VARIANT_LS[variant],
                    lw=1.7 if not ft else 1.5, alpha=0.95 if not ft else 0.9,
                )
        cc = conv[conv.site == site].iloc[0]
        prev = cohort_counts[site]["prev"]
        ax.axhline(prev, color="0.55", lw=0.9, ls=":", zorder=0)
        ax.plot(
            cc.sensitivity, cc.ppv, "*", color=CONV_COLOR, ms=12, mec="white",
            mew=0.6, zorder=6,
        )
        ax.text(
            0.5, prev + 0.012, f"prevalence {prev:.0%} (no skill)", fontsize=5.8,
            color="0.5", va="bottom", ha="center",
        )
        ax.set_title(f"{site_label(site)}  (n={cohort_counts[site]['n']:,})", fontsize=8)
        ax.set_xlabel("Recall (sensitivity)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Precision (PPV)")
    model_h, var_h = _variant_legend_handles()
    axes[0].legend(
        handles=model_h + var_h + [_conv_handle()], loc="upper right", fontsize=6,
        frameon=False, labelspacing=0.3, handletextpad=0.6,
    )
    fig.tight_layout()
    save_figure(fig, Path(fig_dir) / "fig_pr.pdf", svg=True)

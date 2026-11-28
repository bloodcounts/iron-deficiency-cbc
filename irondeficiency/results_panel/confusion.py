"""Severity-aware confusion-matrix figures.

Extracted behaviour-preserving from the three identical single-run
confusion-heatmap blocks in ``ML_results_panel.main`` (raw / HD / EHR). Each
block built a one-axes figure, drew the severity-aware confusion matrix, tight-
laid-out and saved both a PDF and an SVG. The calls are reproduced exactly so
the saved figures are identical.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from irondeficiency.ml_model_evaluation import (
    plot_confusion_matrix_with_severity_single_run,
)


def save_severity_confusion(df, savename: str, fig_path: str):
    """Draw and save a single-run severity confusion matrix for *df*.

    Builds a fresh one-axes figure, plots the severity-aware confusion matrix
    from ``y_true`` / ``y_pred`` / ``ferritin``, tight-lays-out, then saves
    ``fig_path + savename + ".pdf"`` and ``... + ".svg"``.

    Parameters
    ----------
    df : pandas.DataFrame
        Per-sample predictions with ``y_true``, ``y_pred`` and ``ferritin``.
    savename : str
        Filename stem (without extension) under *fig_path*.
    fig_path : str
        Output directory prefix (trailing slash included by the caller).

    Returns
    -------
    matplotlib.figure.Figure
        The saved figure.
    """
    fig_confusion, ax_confusion = plt.subplots()  # figsize=(6, 4))
    plot_confusion_matrix_with_severity_single_run(
        df["y_true"],
        df["y_pred"],
        df["ferritin"],
        ax=ax_confusion,
        # title=model_names[i],
        # title="",
    )
    fig_confusion.tight_layout()
    fig_confusion.savefig(fig_path + savename + ".pdf")
    fig_confusion.savefig(fig_path + savename + ".svg")
    return fig_confusion

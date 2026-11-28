"""Per-trial-arm ROC / PR / calibration curve grids.

Extracted behaviour-preserving from the three near-identical nested loops in
``ML_results_panel.main`` (``test_{roc,pr,cal}_by_trial_arm``). The only
differences between the three were the scikit-learn display class, its colour
keyword, the axis labels, and the output filename — all parameterised here.
The per-curve calls are reproduced exactly so the resulting SVGs are identical.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

# The trial arms shown on the top (male) and bottom (female) rows.
TRIAL_ARMS_TOP = ["M08", "M10", "M12"]
TRIAL_ARMS_BOTTOM = ["F12", "F14", "F16"]


def _plot_one_curve(curve_type, y_true, y_pred_proba, ax, name, color, marker):
    """Dispatch to the right sklearn display, preserving each call's exact kwargs."""
    if curve_type == "roc":
        RocCurveDisplay.from_predictions(
            y_true,
            y_pred_proba,
            ax=ax,
            name=name,
            curve_kwargs={"color": color},
        )
    elif curve_type == "pr":
        PrecisionRecallDisplay.from_predictions(
            y_true,
            y_pred_proba,
            ax=ax,
            name=name,
            color=color,
        )
    elif curve_type == "calibration":
        CalibrationDisplay.from_predictions(
            y_true,
            y_pred_proba,
            ax=ax,
            name=name,
            color=color,
            marker=marker,
            strategy="uniform",
            n_bins=10,
        )
    else:
        raise ValueError(f"Unknown curve_type {curve_type!r}")


def plot_curves_by_trial_arm(
    model_names,
    df_list,
    seaborn_colors,
    markers,
    *,
    curve_type: str,
    xlabel: str,
    ylabel: str,
    savename: str,
    fig_path: str,
):
    """Build and save a 2×3 grid of per-trial-arm curves.

    Top row = male trial arms, bottom row = female. For each cell, every model's
    curve is overlaid (skipping arms with no samples), legends are removed, and
    common axis labels are added via ``fig.text``. Saves an SVG to
    ``fig_path + savename`` with ``bbox_inches="tight"``.

    Parameters mirror the former inline variables (``model_names``, ``df_list``,
    ``seaborn_colors``, ``markers``); *curve_type* is one of ``"roc"``,
    ``"pr"``, ``"calibration"``.
    """
    fig, axs = plt.subplots(2, 3, figsize=(6, 4))

    for row, arms in enumerate((TRIAL_ARMS_TOP, TRIAL_ARMS_BOTTOM)):
        for i, trial_arm in enumerate(arms):
            for j, (model_name, df) in enumerate(zip(model_names, df_list)):
                # Filter dataframe for current trial arm
                mask = df["subject_trial_arm"] == trial_arm
                if mask.any():  # Only plot if there are samples for this trial arm
                    y_true = df[mask]["y_true"].values
                    y_pred_proba = df[mask]["y_pred_proba"].values
                    _plot_one_curve(
                        curve_type,
                        y_true,
                        y_pred_proba,
                        axs[row, i],
                        model_name,
                        seaborn_colors[j],
                        markers[j],
                    )
            axs[row, i].set_title(trial_arm)
            # Remove x and y labels for each subplot
            axs[row, i].set_xlabel("")
            axs[row, i].set_ylabel("")

    # Set common labels
    fig.text(0.5, 0.0, xlabel, ha="center")
    fig.text(-0.01, 0.5, ylabel, va="center", rotation="vertical")

    # Remove all legends
    for ax in axs.flat:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    fig.tight_layout()
    fig.savefig(fig_path + savename, bbox_inches="tight")
    return fig

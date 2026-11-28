"""Per-model error-type ferritin boxplot data.

Extracted behaviour-preserving from the nested ``make_boxplot_df`` in
``ML_results_panel.main``. Builds the long dataframe that backs the
correct/incorrect ferritin boxplot, labelling each sample by error type.
The concat order (true negatives, all incorrect, true positives) is preserved
exactly so the resulting boxplot is identical.
"""

from __future__ import annotations

import pandas as pd


def make_boxplot_df(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Return *df* annotated with an ``error_type`` column for the ferritin boxplot.

    The frame is split into true negatives, all misclassified samples (labelled
    ``"Incorrect"``), and true positives, then concatenated in that order with a
    ``model_name`` column added. False-positive/false-negative subframes are
    computed exactly as in the original (kept for parity even though only the
    combined ``"Incorrect"`` group is plotted).

    Parameters
    ----------
    df : pandas.DataFrame
        Per-sample predictions with ``y_true``, ``y_pred`` and ``ferritin``.
    model_name : str
        Label written into the ``model_name`` column.

    Returns
    -------
    pandas.DataFrame
        Concatenation of the true-negative, incorrect and true-positive rows.
    """
    y_true = df["y_true"].values
    y_pred_proba = df["y_pred_proba"].values
    y_pred = df["y_pred"].values
    ferritins = df["ferritin"].values

    wrong_label_mask = y_true != y_pred
    wrong_df = df[wrong_label_mask]
    wrong_df["error_type"] = "Incorrect"

    wrong_pos_label_mask = (y_true == 0) & (y_pred == 1)
    wrong_neg_label_mask = (y_true == 1) & (y_pred == 0)
    correct_pos_label_mask = (y_true == 1) & (y_pred == 1)
    correct_neg_label_mask = (y_true == 0) & (y_pred == 0)
    correct_neg_df = df[correct_neg_label_mask]
    correct_neg_df["error_type"] = "True Negative"
    wrong_neg_df = df[wrong_neg_label_mask]
    wrong_neg_df["error_type"] = "False Negative"
    wrong_pos_df = df[wrong_pos_label_mask]
    wrong_pos_df["error_type"] = "False Positive"
    correct_pos_df = df[correct_pos_label_mask]
    correct_pos_df["error_type"] = "True Positive"

    # boxplot_df = pd.concat([correct_neg_df, wrong_pos_df, wrong_neg_df, correct_pos_df])
    boxplot_df = pd.concat([correct_neg_df, wrong_df, correct_pos_df])
    boxplot_df["model_name"] = model_name
    return boxplot_df

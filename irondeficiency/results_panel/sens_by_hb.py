"""Per-haemoglobin-bin discrimination metrics.

Extracted behaviour-preserving from the metric-computation loop in
``ML_results_panel.main`` that backs the "sensitivity by haemoglobin" line plot.
Only the computation is extracted (it returns the tidy results dataframe); the
plotting stays in the caller. The binning, sample-size guard, metric calls and
silent ``except`` are reproduced exactly so the numbers are identical.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

# Common clinical haemoglobin thresholds (g/L) and their labels.
HB_BINS = [0, 120, 130, 140, 150, 160, 170, 1000]
HB_LABELS = ["$<$120", "120-130", "130-140", "140-150", "150-160", "160-170", "$>$170"]

# Minimum samples in a haemoglobin bin before metrics are computed.
MIN_GROUP_SIZE = 20


def compute_sens_by_hb(model_names, df_list, sex, seaborn_colors) -> pd.DataFrame:
    """Compute per-model, per-haemoglobin-bin discrimination metrics.

    For each model, the test set is restricted to *sex*, binned by haemoglobin
    (``HB_BINS`` / ``HB_LABELS``), and AUC / sensitivity / precision computed per
    bin (bins with fewer than ``MIN_GROUP_SIZE`` samples are skipped, as are bins
    where a metric raises — e.g. a single class present).

    Parameters
    ----------
    model_names : list[str]
        Model labels, aligned with *df_list* and *seaborn_colors*.
    df_list : list[pandas.DataFrame]
        Per-model prediction frames with ``subject_gender``, ``HGB_g_L``,
        ``y_true``, ``y_pred`` and ``y_pred_proba``.
    sex : str
        ``"M"`` or ``"F"`` — restricts each frame to that ``subject_gender``.
    seaborn_colors : list
        Per-model colours, carried through into the ``Color`` column.

    Returns
    -------
    pandas.DataFrame
        One row per (model, haemoglobin bin) with the computed metrics and the
        sample/iron-deficient counts.
    """
    all_results = []

    for i, (model_name, df) in enumerate(zip(model_names, df_list)):
        df = df.copy()
        df = df[df["subject_gender"] == sex]
        df["hb"] = df["HGB_g_L"]

        # Create haemoglobin groups
        df["hb_group"] = pd.cut(df["hb"], bins=HB_BINS, labels=HB_LABELS, right=False)

        # Calculate metrics for each haemoglobin group
        for hb_group in HB_LABELS:
            group_df = df[df["hb_group"] == hb_group]

            # Skip if not enough samples
            if len(group_df) < MIN_GROUP_SIZE:
                continue

            y_true = group_df["y_true"].values
            y_pred_proba = group_df["y_pred_proba"].values
            y_pred = group_df["y_pred"].values

            # Calculate metrics
            try:
                auc = roc_auc_score(y_true, y_pred_proba)
                sens = recall_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred)

                all_results.append(
                    {
                        "Model": model_name,
                        "haemoglobin Group": hb_group,
                        "AUC": auc,
                        "Sensitivity": sens,
                        "Precision": prec,
                        "Sample Size": len(group_df),
                        "Iron Deficient Count": sum(y_true),
                        "Color": seaborn_colors[i],
                    }
                )
            except:
                # Skip if metrics can't be calculated (e.g., only one class present)
                continue

    return pd.DataFrame(all_results)

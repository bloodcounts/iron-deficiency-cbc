"""Summary tables for the external-validation panel.

Regenerates the two aggregate tables shipped in the analysis package
(``combined_metrics.csv`` and ``external_validation_operating_points.csv``)
purely from the per-site ``standard_metrics.csv`` / ``matched_sensitivity.csv``
exports plus the conventional-screening operating point, so they stay a single
reproducible output of the pipeline rather than a hand-carried artifact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from irondeficiency.external_validation.style import MODEL_ORDER, SITE_ORDER, leg_label

# "Fine-tuned" is listed before "Zero-shot" in combined_metrics; the reverse in
# operating_points -- each table keeps the ordering of its shipped counterpart.
_SITE_RANK = {s: i for i, s in enumerate(SITE_ORDER)}
_MODEL_RANK = {m: i for i, m in enumerate(MODEL_ORDER)}


def _variant(finetuned: pd.Series) -> np.ndarray:
    return np.where(finetuned, "Fine-tuned", "Zero-shot")


def build_combined_metrics(standard_metrics: pd.DataFrame) -> pd.DataFrame:
    """Reshape per-site ``standard_metrics`` into the combined-metrics table.

    Adds the ``variant`` (zero-shot / fine-tuned) and ``auprc_lift``
    (``auprc / prevalence``) columns and selects the reporting columns in order.
    """
    df = standard_metrics.copy()
    df["variant"] = _variant(df["finetuned"])
    df["auprc_lift"] = df["auprc"] / df["prevalence"]

    cols = [
        "site", "label", "variant", "n", "prevalence", "auroc", "auprc",
        "auprc_lift", "sensitivity", "specificity", "ppv", "npv", "f1",
        "balanced_accuracy", "mcc", "brier", "threshold",
    ]
    out = df[cols].copy()
    out["_s"] = out["site"].map(_SITE_RANK)
    out["_v"] = out["variant"].map({"Fine-tuned": 0, "Zero-shot": 1})
    out["_m"] = out["label"].map(_MODEL_RANK)
    out = out.sort_values(["_s", "_v", "_m"]).drop(columns=["_s", "_v", "_m"])
    return out.reset_index(drop=True)


def build_operating_points(
    standard_metrics: pd.DataFrame,
    matched_sensitivity: pd.DataFrame,
    conventional: pd.DataFrame,
) -> pd.DataFrame:
    """Build the operating-point summary (models + conventional screening).

    Joins each model/variant's discrimination and operating point from
    *standard_metrics* with its sensitivity-at-conventional-specificity from
    *matched_sensitivity*, then appends one conventional-screening row per site.
    """
    sm = standard_metrics.copy()
    sm["variant"] = _variant(sm["finetuned"])
    sm["auprc_lift"] = sm["auprc"] / sm["prevalence"]

    ms = matched_sensitivity.copy()
    ms["variant"] = _variant(ms["finetuned"])
    ms = ms[["site", "label", "variant", "sensitivity"]].rename(
        columns={"sensitivity": "sens_at_conv_spec"}
    )

    merged = sm.merge(ms, on=["site", "label", "variant"], how="left")
    model_rows = pd.DataFrame(
        {
            "Site": merged["site"],
            "Model": merged["label"].map(leg_label),
            "Variant": merged["variant"],
            "n": merged["n"],
            "AUROC": merged["auroc"],
            "AP": merged["auprc"],
            "AP_lift": merged["auprc_lift"],
            "Sensitivity": merged["sensitivity"],
            "Specificity": merged["specificity"],
            "PPV": merged["ppv"],
            "NPV": merged["npv"],
            "Sens_at_conv_spec": merged["sens_at_conv_spec"],
        }
    )
    model_rows["_s"] = model_rows["Site"].map(_SITE_RANK)
    model_rows["_v"] = model_rows["Variant"].map({"Zero-shot": 0, "Fine-tuned": 1})
    model_rows["_m"] = merged["label"].map(_MODEL_RANK)

    conv_rows = []
    for c in conventional.itertuples(index=False):
        conv_rows.append(
            {
                "Site": c.site,
                "Model": "Conventional screening",
                "Variant": "—",
                "n": c.n,
                "AUROC": np.nan,
                "AP": np.nan,
                "AP_lift": np.nan,
                "Sensitivity": c.sensitivity,
                "Specificity": c.specificity,
                "PPV": c.ppv,
                "NPV": c.npv,
                "Sens_at_conv_spec": np.nan,
                "_s": _SITE_RANK[c.site],
                "_v": 2,  # conventional row sorts after both model variants
                "_m": 0,
            }
        )
    conv_df = pd.DataFrame(conv_rows)

    out = pd.concat([model_rows, conv_df], ignore_index=True)
    out = out.sort_values(["_s", "_v", "_m"]).drop(columns=["_s", "_v", "_m"])
    return out.reset_index(drop=True)

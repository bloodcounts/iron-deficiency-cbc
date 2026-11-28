import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from fairlearn.metrics import MetricFrame, equalized_odds_difference
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from irondeficiency.io import read_crypt
from irondeficiency.metrics import positive_predictive_value, sensitivity, specificity
from irondeficiency.ml_model_evaluation import (
    find_best_sensspec_threshold,
    sigmoid_calibration,
)
from irondeficiency.paper_style import (
    FAIRNESS_HEATMAP_CMAP,
    FAIRNESS_HEATMAP_VMAX,
    FAIRNESS_HEATMAP_VMIN,
    WONG_COLORS,
    apply_paper_style,
    check_heatmap_scale,
    get_figsize,
)

MODEL_NAMES = [
    "EHR-CBC\n(XGBoost)",
    "EHR-CBC\nw/ RET-He\n(XGBoost)",
    "HD-CBC\n(XGBoost)",
    "R-CBC\n(DeepCBC)",
]
MODEL_COLORS = {
    "EHR-CBC\n(XGBoost)": WONG_COLORS[0],  # blue
    "EHR-CBC\nw/ RET-He\n(XGBoost)": WONG_COLORS[5],  # sky blue
    "HD-CBC\n(XGBoost)": WONG_COLORS[2],  # bluish green
    "R-CBC\n(DeepCBC)": WONG_COLORS[4],  # vermillion
}
AGE_BINS = [17, 30, 40, 50, 60, 71]
AGE_LABELS = ["18--30", "31--40", "41--50", "51--60", "61--70"]
CRP_BINS = [0, 1, 3, 10, float("inf")]
CRP_LABELS = [r"$<1$", "1--3", "3--10", r"$>10$"]
SEX_MENO_ORDER = ["M", "F - pre-menopausal", "F - post-menopausal"]
ETHNICITY_ORDER = ["white", "non-white"]
MEDICATION_STATUS_ORDER = ["No", "Yes\n(on medication)"]
COMORBIDITY_STATUS_ORDER = ["no", "yes"]
MIN_GROUP_SIZE = 20
DIMENSION_LABELS = {
    "age": "Age",
    "ethnicity": "Ethnicity",
    "crp": "CRP",
    "diabetes": "Diabetes",
    "sex_menopause": "Sex",
    "comorbidities": "Comorbidities",
}
PREDICTIONS_DIR = "outs/model_predictions"


def ordered_subgroups_for_dimension(dimension):
    """Full axis order for subgroup plots (NAID mode: includes bins with n=0)."""
    if dimension == "sex_menopause":
        return list(SEX_MENO_ORDER)
    if dimension == "ethnicity":
        return list(ETHNICITY_ORDER)
    if dimension == "age":
        return list(AGE_LABELS)
    if dimension == "crp":
        return list(CRP_LABELS)
    if dimension == "diabetes":
        return list(MEDICATION_STATUS_ORDER)
    if dimension == "comorbidities":
        return list(COMORBIDITY_STATUS_ORDER)
    raise ValueError(f"Unknown dimension: {dimension}")


def subgroup_valid_counts(df, group_col):
    """Rows per subgroup with complete labels and predictions."""
    sub = df.dropna(subset=[group_col, "y_true", "y_pred", "y_pred_proba"])
    return sub[group_col].value_counts()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--naid", action="store_true")
    return parser.parse_args()


def read_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def categorise_binary_medication(x, yes_label="Yes\n(on medication)", no_label="No"):
    if pd.isna(x) or x == 999:
        return np.nan
    return yes_label if x == 1 else no_label if x == 2 else np.nan


def load_predictions(out_dir):
    standard_path = (
        f"{PREDICTIONS_DIR}/"
        "ferrlessthan15_alltimepoints_predictions_xgboost_standard_FBC_alltimepoints.csv"
    )
    rethe_path = (
        f"{PREDICTIONS_DIR}/"
        "ferrlessthan15_alltimepoints_predictions_xgboost_standard_FBC_RetHe_alltimepoints.csv"
    )
    hd_path = (
        f"{PREDICTIONS_DIR}/"
        "ferrlessthan15_alltimepoints_predictions_xgboost_HD_FBC_uncorr_alltimepoints.csv"
    )
    raw_test_path = f"{out_dir}/deltadahl_ferritin_results/250501_test_predictions.csv"
    raw_val_path = f"{out_dir}/deltadahl_ferritin_results/250501_val_predictions.csv"

    standard_df = pd.read_csv(standard_path, low_memory=False)
    rethe_df = pd.read_csv(rethe_path, low_memory=False)
    hd_df = pd.read_csv(hd_path, low_memory=False)
    raw_df = pd.read_csv(raw_test_path).rename(
        columns={
            "Prediction Probability": "y_pred_proba",
            "True Class": "y_true",
            "Predicted Class": "y_pred",
        }
    )
    raw_val_df = pd.read_csv(raw_val_path).rename(
        columns={
            "Prediction Probability": "y_pred_proba",
            "True Class": "y_true",
            "Predicted Class": "y_pred",
        }
    )

    # Align test cohorts between the three model outputs by sample ID intersection.
    common_samples = (
        set(standard_df["Sample No."].unique())
        .intersection(set(rethe_df["Sample No."].unique()))
        .intersection(set(hd_df["Sample No."].unique()))
        .intersection(set(raw_df["Sample No."].unique()))
    )
    standard_df = standard_df[standard_df["Sample No."].isin(common_samples)].copy()
    rethe_df = rethe_df[rethe_df["Sample No."].isin(common_samples)].copy()
    hd_df = hd_df[hd_df["Sample No."].isin(common_samples)].copy()
    raw_df = raw_df[raw_df["Sample No."].isin(common_samples)].copy()

    # Calibrate R-CBC model with validation predictions and update threshold.
    _, calibrate_fn = sigmoid_calibration(
        raw_val_df["y_pred_proba"].values, raw_val_df["y_true"].values
    )
    raw_val_df["y_calibrated_proba"] = calibrate_fn(raw_val_df["y_pred_proba"].values)
    raw_df["y_pred_proba"] = calibrate_fn(raw_df["y_pred_proba"].values)
    threshold = find_best_sensspec_threshold(
        raw_val_df["y_true"].values, raw_val_df["y_calibrated_proba"].values
    )
    raw_df["y_pred"] = (raw_df["y_pred_proba"] > threshold).astype(int)

    standard_df["subject_gender"] = standard_df["subject_gender"].map({0: "M", 1: "F"})
    rethe_df["subject_gender"] = rethe_df["subject_gender"].map({0: "M", 1: "F"})
    hd_df["subject_gender"] = hd_df["subject_gender"].map({0: "M", 1: "F"})

    return standard_df, hd_df, raw_df, rethe_df


def add_covariates(dfs, out_dir, interval_export_path):
    df_long = read_crypt(
        f"{out_dir}/data/INTERVAL_preprocessed_decrypted_long.crypt"
    )
    med_headers = pd.read_csv(interval_export_path, nrows=0, encoding="latin-1").columns.tolist()
    med_cols = sorted([c for c in med_headers if c.startswith("med_")])
    print(f"Using medication columns for comorbidities ({len(med_cols)}): {med_cols}")
    meds = pd.read_csv(
        interval_export_path,
        usecols=["identifier", "wt_bl", "ht_bl", *med_cols],
        encoding="latin-1",
    ).rename(columns={"identifier": "subject_ID"})
    meds["diabetes_status"] = meds["med_gluc_24m"].apply(
        lambda x: categorise_binary_medication(
            x, yes_label="Yes\n(on medication)", no_label="No"
        )
    )
    meds_binary = meds[med_cols].apply(lambda col: col.map(categorise_binary_medication))
    any_yes = meds_binary.eq("Yes\n(on medication)").any(axis=1)
    any_no = meds_binary.eq("No").any(axis=1)
    meds["BMI_derived"] = meds["wt_bl"] / (meds["ht_bl"] ** 2)
    bmi_positive = meds["BMI_derived"] >= 30
    bmi_negative = meds["BMI_derived"] < 30
    comorbidities_status = pd.Series(np.nan, index=meds.index, dtype="object")
    comorbidities_status[any_no | bmi_negative] = "no"
    comorbidities_status[any_yes | bmi_positive] = "yes"
    meds["comorbidities_status"] = comorbidities_status
    meds = meds[["subject_ID", "diabetes_status", "comorbidities_status"]]

    enriched = []
    for df in dfs:
        merged = df.merge(df_long, on="Sample No.", how="left")
        # Harmonize subject ID naming after merge; prediction files may or may not
        # already contain subject_ID, which can produce suffixes.
        if "subject_ID" not in merged.columns:
            if "subject_ID_x" in merged.columns and "subject_ID_y" in merged.columns:
                merged["subject_ID"] = merged["subject_ID_x"].combine_first(
                    merged["subject_ID_y"]
                )
            elif "subject_ID_y" in merged.columns:
                merged["subject_ID"] = merged["subject_ID_y"]
            elif "subject_ID_x" in merged.columns:
                merged["subject_ID"] = merged["subject_ID_x"]
            else:
                raise KeyError(
                    "subject_ID not found after merging with long table. "
                    "Expected subject_ID in either predictions or decrypted long data."
                )
        merged = merged.merge(meds, on="subject_ID", how="left")
        enriched.append(merged)
    return enriched


def resolve_merged_column(df, base_name):
    """Resolve a column name after pandas merge left suffix conflicts (_x/_y)."""
    if base_name in df.columns:
        return df[base_name]
    x_name = f"{base_name}_x"
    y_name = f"{base_name}_y"
    if x_name in df.columns and y_name in df.columns:
        return df[x_name].combine_first(df[y_name])
    if y_name in df.columns:
        return df[y_name]
    if x_name in df.columns:
        return df[x_name]
    raise KeyError(
        f"{base_name} not found in dataframe. Checked {base_name}, {x_name}, {y_name}."
    )


def add_group_columns(df):
    out = df.copy()

    age_series = resolve_merged_column(out, "FBC_subject_age")
    crp_series = resolve_merged_column(out, "CRP")
    ethnicity_series = resolve_merged_column(out, "subject_ethnicity")
    sex_meno_series = resolve_merged_column(out, "sex_meno_class")

    out["age_group"] = pd.cut(
        age_series,
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )
    out["crp_group"] = pd.cut(
        crp_series,
        bins=CRP_BINS,
        labels=CRP_LABELS,
        include_lowest=True,
        right=False,
    )
    ethnicity_raw = (
        ethnicity_series.astype(str).str.strip().str.lower().replace("nan", np.nan)
    )
    ethnicity_raw = ethnicity_raw.replace(
        {
            "white british": "white",
            "white - british": "white",
            "not disclosed": np.nan,
            "unknown": np.nan,
        }
    )
    out["ethnicity_group"] = ethnicity_raw.where(
        ethnicity_raw.isin(ETHNICITY_ORDER), np.nan
    )
    out["ethnicity_group"] = pd.Categorical(
        out["ethnicity_group"], categories=ETHNICITY_ORDER, ordered=True
    )
    out["sex_group"] = pd.Categorical(
        sex_meno_series, categories=SEX_MENO_ORDER, ordered=True
    )
    return out


def compute_metrics(df, group_col, dimension_name, model_name):
    records = []
    fairness_record = {
        "model": model_name,
        "dimension": dimension_name,
        "equalized_odds_diff": np.nan,
        "n_groups": 0,
        "n_total": 0,
    }

    sub = df.dropna(subset=[group_col, "y_true", "y_pred", "y_pred_proba"]).copy()
    if sub.empty:
        return records, fairness_record

    counts = sub[group_col].value_counts()
    keep_groups = counts[counts >= MIN_GROUP_SIZE].index
    sub = sub[sub[group_col].isin(keep_groups)].copy()
    if sub.empty:
        return records, fairness_record

    # observed=True: skip categorical levels with no rows (after NAID filter some bins
    # may be empty; observed=False would still yield empty groups and break sklearn).
    for group_name, g in sub.groupby(group_col, observed=True):
        if g.empty:
            continue
        y_true = g["y_true"].values.astype(int)
        y_pred = g["y_pred"].values.astype(int)
        y_score = g["y_pred_proba"].values.astype(float)
        if len(np.unique(y_true)) < 2:
            auc = np.nan
        else:
            auc = roc_auc_score(y_true, y_score)
        records.append(
            {
                "model": model_name,
                "dimension": dimension_name,
                "subgroup": str(group_name),
                "sensitivity": sensitivity(y_true, y_pred),
                "specificity": specificity(y_true, y_pred),
                "ppv": positive_predictive_value(y_true, y_pred),
                "auc": auc,
                "f1": f1_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "n_samples": len(g),
                "n_positive": int(np.sum(y_true)),
            }
        )

    if sub[group_col].nunique() >= 2:
        y_true_all = sub["y_true"].astype(int).values
        y_pred_all = sub["y_pred"].astype(int).values
        sensitive = sub[group_col].astype(str).values
        fairness_record = {
            "model": model_name,
            "dimension": dimension_name,
            "equalized_odds_diff": equalized_odds_difference(
                y_true_all, y_pred_all, sensitive_features=sensitive
            ),
            "n_groups": int(sub[group_col].nunique()),
            "n_total": int(len(sub)),
        }

    return records, fairness_record


def false_positive_rate(y_true, y_pred):
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else np.nan


def compute_fairness_report(df, group_col, dimension_name, model_name):
    sub = df.dropna(subset=[group_col, "y_true", "y_pred"]).copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    counts = sub[group_col].value_counts()
    keep_groups = counts[counts >= MIN_GROUP_SIZE].index
    sub = sub[sub[group_col].isin(keep_groups)].copy()
    if sub.empty or sub[group_col].nunique() < 2:
        return pd.DataFrame(), pd.DataFrame()

    y_true_all = sub["y_true"].astype(int).values
    y_pred_all = sub["y_pred"].astype(int).values
    sensitive = sub[group_col].astype(str).values

    metric_frame = MetricFrame(
        metrics={
            "prevalence": lambda yt, yp: np.mean(yt),
            "selection_rate": lambda yt, yp: np.mean(yp),
            "tpr": recall_score,
            "fpr": false_positive_rate,
        },
        y_true=y_true_all,
        y_pred=y_pred_all,
        sensitive_features=sensitive,
    )

    by_group = metric_frame.by_group.copy()
    by_group["n"] = pd.Series(sensitive).value_counts().reindex(by_group.index)
    by_group = by_group.reset_index().rename(columns={"sensitive_feature_0": "subgroup"})
    by_group["model"] = model_name
    by_group["dimension"] = dimension_name
    by_group = by_group[
        [
            "model",
            "dimension",
            "subgroup",
            "n",
            "prevalence",
            "selection_rate",
            "tpr",
            "fpr",
        ]
    ]
    numeric_cols = ["prevalence", "selection_rate", "tpr", "fpr"]
    by_group[numeric_cols] = by_group[numeric_cols].round(3)
    by_group["n"] = by_group["n"].astype(int)

    tpr_gap = float(metric_frame.by_group["tpr"].max() - metric_frame.by_group["tpr"].min())
    fpr_gap = float(metric_frame.by_group["fpr"].max() - metric_frame.by_group["fpr"].min())
    eod = float(equalized_odds_difference(y_true_all, y_pred_all, sensitive_features=sensitive))

    summary = pd.DataFrame(
        [
            {
                "model": model_name,
                "dimension": dimension_name,
                "n_total": int(len(sub)),
                "n_groups": int(sub[group_col].nunique()),
                "tpr_gap": round(tpr_gap, 3),
                "fpr_gap": round(fpr_gap, 3),
                "equalized_odds_diff": round(eod, 3),
                "driven_by": "TPR" if tpr_gap >= fpr_gap else "FPR",
            }
        ]
    )
    return by_group, summary


def plot_dimension(
    metrics_df,
    dimension,
    fig_dir,
    *,
    reference_counts=None,
    naid_full_subgroup_axis=False,
):
    dim_df = metrics_df[metrics_df["dimension"] == dimension].copy()
    if dim_df.empty:
        return

    metric_cols = ["sensitivity", "specificity", "ppv", "auc"]
    metric_titles = ["Sensitivity", "Specificity", "PPV", "ROC AUC"]

    if naid_full_subgroup_axis and reference_counts is not None:
        groups = ordered_subgroups_for_dimension(dimension)
        counts = reference_counts.reindex(groups, fill_value=0).astype(int)
        empty_slot = counts == 0
    else:
        empty_slot = None
        if dimension == "sex_menopause":
            groups = [g for g in SEX_MENO_ORDER if g in set(dim_df["subgroup"].tolist())]
        elif dimension == "ethnicity":
            groups = [g for g in ETHNICITY_ORDER if g in set(dim_df["subgroup"].tolist())]
        elif dimension == "age":
            groups = [g for g in AGE_LABELS if g in set(dim_df["subgroup"].tolist())]
        elif dimension == "crp":
            groups = [g for g in CRP_LABELS if g in set(dim_df["subgroup"].tolist())]
        else:
            groups = sorted(dim_df["subgroup"].unique().tolist())
    n_models = len(MODEL_NAMES)
    bar_width = 0.17
    offset_step = 0.21
    group_spacing = 1.08
    x = np.arange(len(groups), dtype=float) * group_spacing

    fig, axes = plt.subplots(2, 2, figsize=get_figsize(1.0, 0.55, "double"))
    axes = axes.ravel()

    for i, (metric_col, metric_title) in enumerate(zip(metric_cols, metric_titles)):
        ax = axes[i]
        for j, model_name in enumerate(MODEL_NAMES):
            model_df = dim_df[dim_df["model"] == model_name].set_index("subgroup")
            vals = []
            for idx, g in enumerate(groups):
                if empty_slot is not None and bool(empty_slot.iloc[idx]):
                    vals.append(0.0)
                elif g in model_df.index:
                    vals.append(model_df.loc[g, metric_col])
                else:
                    vals.append(np.nan)
            ax.bar(
                x + (j - (n_models - 1) / 2) * offset_step,
                vals,
                width=bar_width,
                color=MODEL_COLORS[model_name],
                alpha=0.95,
            )

        if metric_col == "auc":
            # One horizontal sample-size annotation per subgroup.
            subgroup_ns = (
                dim_df.drop_duplicates(subset=["subgroup"])
                .set_index("subgroup")["n_samples"]
                .to_dict()
            )
            for idx, g in enumerate(groups):
                if empty_slot is not None and bool(empty_slot.iloc[idx]):
                    ax.text(
                        x[idx],
                        0.03,
                        "n=0",
                        ha="center",
                        va="bottom",
                        fontsize=6,
                        rotation=0,
                    )
                    continue
                subgroup_vals = (
                    dim_df.loc[dim_df["subgroup"] == g, metric_col].astype(float).values
                )
                finite_vals = subgroup_vals[np.isfinite(subgroup_vals)]
                if finite_vals.size == 0:
                    continue
                n_val = subgroup_ns.get(g, np.nan)
                if not np.isfinite(n_val):
                    continue
                ax.text(
                    x[idx],
                    min(float(np.max(finite_vals)) + 0.02, 1.03),
                    f"n={int(n_val)}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    rotation=0,
                )

        ax.set_xticks(x)
        wrapped_labels = [textwrap.fill(str(g), width=12) for g in groups]
        ax.set_xticklabels(wrapped_labels, rotation=0, ha="center")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(metric_title)
        if i >= 2:
            ax.set_xlabel(DIMENSION_LABELS.get(dimension, dimension.title()))
        ax.tick_params(axis="x", which="both", top=False, bottom=False, length=0)

    # constrained_layout (enabled by apply_paper_style) manages spacing; calling
    # tight_layout alongside it raises a conflict warning, so it is omitted here.
    fig.savefig(fig_dir / f"subgroup_{dimension}.pdf")
    fig.savefig(fig_dir / f"subgroup_{dimension}.svg")
    plt.close(fig)


def plot_fairness_heatmap(fairness_df, fig_dir):
    if fairness_df.empty:
        return

    fairness_df = fairness_df.copy()
    fairness_df["dimension"] = fairness_df["dimension"].map(DIMENSION_LABELS).fillna(
        fairness_df["dimension"]
    )

    eq = fairness_df.pivot(
        index="dimension", columns="model", values="equalized_odds_diff"
    ).reindex(columns=MODEL_NAMES)
    fig, ax = plt.subplots(1, 1, figsize=get_figsize(1.0, 0.32, "double"))
    check_heatmap_scale(eq.to_numpy(), "INTERVAL fairness heatmap")
    sns.heatmap(
        eq, annot=True, fmt=".3f", cmap=FAIRNESS_HEATMAP_CMAP,
        vmin=FAIRNESS_HEATMAP_VMIN, vmax=FAIRNESS_HEATMAP_VMAX, ax=ax, cbar=False,
    )
    ax.set_title("Equalised Odds Difference")
    ax.set_ylabel("")
    ax.set_xlabel("Model")
    ax.tick_params(
        axis="both",
        which="both",
        top=False,
        bottom=False,
        left=False,
        right=False,
        length=0,
    )
    # constrained_layout (enabled by apply_paper_style) manages spacing; calling
    # tight_layout alongside it raises a conflict warning, so it is omitted here.
    fig.savefig(fig_dir / "fairness_heatmap.pdf")
    fig.savefig(fig_dir / "fairness_heatmap.svg")
    plt.close(fig)


def main():
    args = parse_args()
    params = read_params()
    out_dir = params["out_dir"]
    interval_export_path = params["interval_export"]

    fig_dir = (
        Path("outs/figures/results_figures_final_NAID")
        if args.naid
        else Path("outs/figures/results_figures_final")
    )
    csv_dir = (
        Path("outs/csv_outs/results_final_NAID")
        if args.naid
        else Path("outs/csv_outs/results_final")
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    apply_paper_style()

    standard_df, hd_df, raw_df, rethe_df = load_predictions(out_dir)
    standard_df, hd_df, raw_df, rethe_df = add_covariates(
        [standard_df, hd_df, raw_df, rethe_df], out_dir, interval_export_path
    )

    if args.naid:
        # After add_covariates, HGB_pred can be HGB_pred_x/HGB_pred_y when both
        # prediction CSVs and df_long carry the column (ML_results_panel avoids
        # this for standard/hd by filtering before merging those frames with df_long).
        standard_df = standard_df[resolve_merged_column(standard_df, "HGB_pred") == 0].copy()
        hd_df = hd_df[resolve_merged_column(hd_df, "HGB_pred") == 0].copy()
        raw_df = raw_df[resolve_merged_column(raw_df, "HGB_pred") == 0].copy()
        rethe_df = rethe_df[resolve_merged_column(rethe_df, "HGB_pred") == 0].copy()

    # Runtime diagnostic to help tune CRP bins if needed.
    print("CRP summary:", raw_df["CRP"].describe())
    print("CRP binned counts:")
    print(
        pd.cut(raw_df["CRP"], bins=CRP_BINS, labels=CRP_LABELS, include_lowest=True, right=False)
        .value_counts(dropna=False)
        .sort_index()
    )

    dfs = [add_group_columns(df) for df in [standard_df, rethe_df, hd_df, raw_df]]
    group_map = {
        "age": "age_group",
        # "ethnicity": "ethnicity_group",  # excluded: low subgroup counts
        "crp": "crp_group",
        # "diabetes": "diabetes_status",  # excluded: low subgroup counts
        "sex_menopause": "sex_group",
        "comorbidities": "comorbidities_status",
    }

    all_metric_records = []
    all_fairness_records = []
    all_fairness_group_rows = []
    all_fairness_summary_rows = []
    for model_name, df in zip(MODEL_NAMES, dfs):
        for dim_name, group_col in group_map.items():
            records, fairness = compute_metrics(df, group_col, dim_name, model_name)
            all_metric_records.extend(records)
            all_fairness_records.append(fairness)
            fairness_groups, fairness_summary = compute_fairness_report(
                df, group_col, dim_name, model_name
            )
            if not fairness_groups.empty:
                all_fairness_group_rows.append(fairness_groups)
            if not fairness_summary.empty:
                all_fairness_summary_rows.append(fairness_summary)

    metrics_df = pd.DataFrame(all_metric_records)
    fairness_df = pd.DataFrame(all_fairness_records)
    fairness_group_df = (
        pd.concat(all_fairness_group_rows, ignore_index=True)
        if all_fairness_group_rows
        else pd.DataFrame()
    )
    fairness_summary_df = (
        pd.concat(all_fairness_summary_rows, ignore_index=True)
        if all_fairness_summary_rows
        else pd.DataFrame()
    )
    metrics_df.to_csv(csv_dir / "subgroup_metrics.csv", index=False)
    fairness_df.to_csv(csv_dir / "fairness_metrics.csv", index=False)
    if not fairness_group_df.empty:
        fairness_group_df.to_csv(csv_dir / "fairness_report_by_group.csv", index=False)
        fairness_group_latex = fairness_group_df.rename(
            columns={
                "model": "Model",
                "dimension": "Dimension",
                "subgroup": "Subgroup",
                "n": "n",
                "prevalence": "Prevalence",
                "selection_rate": "Selection rate",
                "tpr": "TPR",
                "fpr": "FPR",
            }
        )
        fairness_group_latex["Dimension"] = fairness_group_latex["Dimension"].map(
            DIMENSION_LABELS
        ).fillna(fairness_group_latex["Dimension"])
        fairness_group_latex.to_latex(
            csv_dir / "fairness_report_by_group.tex",
            index=False,
            float_format="%.3f",
        )
    if not fairness_summary_df.empty:
        fairness_summary_df.to_csv(csv_dir / "fairness_report_summary.csv", index=False)
        fairness_summary_latex = fairness_summary_df.rename(
            columns={
                "model": "Model",
                "dimension": "Dimension",
                "n_total": "n total",
                "n_groups": "n groups",
                "tpr_gap": "TPR gap",
                "fpr_gap": "FPR gap",
                "equalized_odds_diff": "Equalised odds diff",
                "driven_by": "Driven by",
            }
        )
        fairness_summary_latex["Dimension"] = fairness_summary_latex["Dimension"].map(
            DIMENSION_LABELS
        ).fillna(fairness_summary_latex["Dimension"])
        fairness_summary_latex.to_latex(
            csv_dir / "fairness_report_summary.tex",
            index=False,
            float_format="%.3f",
        )

    for dim_name, group_col in group_map.items():
        ref_counts = subgroup_valid_counts(dfs[0], group_col)
        plot_dimension(
            metrics_df,
            dim_name,
            fig_dir,
            reference_counts=ref_counts,
            naid_full_subgroup_axis=args.naid,
        )
    plot_fairness_heatmap(fairness_df, fig_dir)


if __name__ == "__main__":
    main()

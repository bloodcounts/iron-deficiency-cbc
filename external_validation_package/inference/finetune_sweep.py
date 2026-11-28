"""Training-set-size sweep for the ``--finetune`` path.

The bundled models are fine-tuned on a *three-way* split (see
:func:`external_validation_package.inference.finetune.three_way_split`): a fixed
held-out **test** set, a fixed **val** set (calibration + operating threshold +
XGBoost early stopping) and an 80% **train pool**. To study data-efficiency we
sweep nested subsets of that pool (10%, 20%, ... of the persons) over several
subsample seeds, re-fitting each model on every subset while keeping test/val
fixed, and report **test**-set metrics per experiment. The end product is one
"AUPRC vs. number of training samples" curve per model, with a mean line and an
across-seed band.

This module holds the reusable, testable pieces -- grid/seed parsing, the nested
sweep driver (:func:`run_size_sweep`, which is model-agnostic via an
``experiment_fn`` callback), the tidy/summary CSV writers and the plotting. The
site-specific glue (loading the bundled models, fine-tuning the DeepCBC latent
probe, exporting bundles) lives in ``validate_external`` and is passed in as the
``experiment_fn`` closure.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from external_validation_package.inference.finetune import stratified_nested_order

_logger = logging.getLogger(__name__)

#: Minimum samples in a training subset for an experiment to run (mirrors the
#: existing ``len(cohort) < 10`` guard in ``validate_external``).
MIN_TRAIN_SAMPLES = 10


def parse_train_sizes(spec: str) -> list[float]:
    """Parse a comma-separated fraction grid (e.g. ``"0.1,0.2,1.0"``) -> sorted list.

    Each value must lie in ``(0, 1]``. Duplicates are dropped; the result is sorted
    ascending so the sweep runs small -> large.
    """
    fracs: list[float] = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if not (0.0 < v <= 1.0):
            raise ValueError(
                f"train-size fraction {v!r} out of range; expected (0, 1]."
            )
        fracs.append(v)
    if not fracs:
        raise ValueError("no valid train-size fractions parsed")
    return sorted(set(fracs))


def derive_seeds(base_seed: int, n: int) -> list[int]:
    """Deterministic list of ``n`` subsample seeds derived from ``base_seed``.

    The first is ``base_seed`` itself (the *primary* seed, whose full-pool models
    are exported / surfaced downstream); the rest are spaced apart so the subsample
    orderings differ.
    """
    n = max(1, int(n))
    return [int(base_seed) + 1000 * i for i in range(n)]


def run_size_sweep(
    pool_df: pd.DataFrame,
    y_pool: pd.Series,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    fractions: list[float],
    seeds: list[int],
    experiment_fn,
    group_col: str | None = None,
    min_train_samples: int = MIN_TRAIN_SAMPLES,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Drive the nested training-size sweep and return one tidy metrics frame.

    For each subsample ``seed`` the train pool is ordered once into nested
    prevalence-stable units (persons when ``group_col`` is set, else rows); each
    ``frac`` takes a prefix of those units. Guarded subsets (too small or
    single-class) are skipped with a warning so the curve simply omits that point.

    Parameters
    ----------
    pool_df, y_pool
        The 80% train pool and its aligned binary labels (indexed like ``pool_df``).
    val_df, test_df
        The fixed validation and test frames (identical across every experiment).
    fractions
        Ascending fractions of the pool to sweep (from :func:`parse_train_sizes`).
    seeds
        Subsample seeds (from :func:`derive_seeds`); ``seeds[0]`` is primary.
    experiment_fn
        Callable ``(train_df, val_df, test_df, *, frac, seed, n_train,
        n_train_persons, is_primary_full) -> pd.DataFrame`` that fine-tunes every
        model on ``train_df``, scores them on ``test_df`` and returns the
        per-model metrics rows (already carrying the sweep keys, e.g. via
        :func:`external_validation_package.inference.metrics.sweep_metrics_row`).
        ``is_primary_full`` flags the canonical experiment (primary seed, frac=1.0)
        so the closure can additionally export/surface those models.
    group_col
        Person-grouping column, or ``None`` for row-level subsets.
    min_train_samples
        Minimum training rows for an experiment to run.
    logger
        Optional logger.

    Returns
    -------
    pandas.DataFrame
        Concatenated per-experiment metrics rows (empty if nothing ran).
    """
    log = logger or _logger
    y_pool = pd.Series(np.asarray(y_pool).astype(int), index=pool_df.index)
    primary_seed = seeds[0] if seeds else None
    rows: list[pd.DataFrame] = []

    for seed in seeds:
        order = stratified_nested_order(
            pool_df, y_pool, seed=seed, group_col=group_col
        )
        n_units = len(order)
        for frac in fractions:
            k = max(1, int(round(frac * n_units)))
            k = min(k, n_units)
            train_idx = np.concatenate(order[:k])
            train_df = pool_df.loc[train_idx]
            y_tr = y_pool.loc[train_idx]
            n_train = len(train_df)
            if (
                n_train < min_train_samples
                or y_tr.nunique() < 2
                or int(y_tr.value_counts().min()) < 2
            ):
                log.warning(
                    "Sweep skip: frac=%.2f seed=%d -> %d train rows (%d pos) is too "
                    "small or single-class; omitting this point.",
                    frac, seed, n_train, int(y_tr.sum()),
                )
                continue
            is_primary_full = (seed == primary_seed) and np.isclose(frac, 1.0)
            frac_rows = experiment_fn(
                train_df, val_df, test_df,
                frac=float(frac), seed=int(seed),
                n_train=int(n_train), n_train_persons=int(k),
                is_primary_full=bool(is_primary_full),
            )
            if frac_rows is not None and not frac_rows.empty:
                rows.append(frac_rows)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def summarize_sweep(
    sweep_metrics: pd.DataFrame, *, metrics: tuple[str, ...] = ("auprc", "auroc")
) -> pd.DataFrame:
    """Aggregate the tidy sweep frame across seeds -> mean/min/max/std per size.

    Grouped by ``(model, train_frac)`` (stable across seeds even when per-person
    fractions give slightly different row counts). ``n_train`` is averaged.
    """
    if sweep_metrics.empty:
        return pd.DataFrame()
    out_rows: list[dict] = []
    for (model, frac), blk in sweep_metrics.groupby(["model", "train_frac"]):
        row: dict = {
            "model": model,
            "train_frac": float(frac),
            "n_train": float(blk["n_train"].mean()),
            "n_train_persons": float(blk["n_train_persons"].mean()),
            "n_seeds": int(len(blk)),
        }
        for m in metrics:
            if m in blk.columns:
                vals = pd.to_numeric(blk[m], errors="coerce").dropna()
                row[f"{m}_mean"] = float(vals.mean()) if not vals.empty else np.nan
                row[f"{m}_min"] = float(vals.min()) if not vals.empty else np.nan
                row[f"{m}_max"] = float(vals.max()) if not vals.empty else np.nan
                row[f"{m}_std"] = float(vals.std(ddof=0)) if not vals.empty else np.nan
        out_rows.append(row)
    return (
        pd.DataFrame(out_rows)
        .sort_values(["model", "train_frac"])
        .reset_index(drop=True)
    )


def plot_auprc_vs_size(
    sweep_metrics: pd.DataFrame | str | Path,
    out_dir: Path,
    *,
    metric: str = "auprc",
    band: str = "minmax",
    logger: logging.Logger | None = None,
) -> list[Path]:
    """One ``<metric>`` vs. number-of-training-samples PNG per model.

    x = ``n_train`` (mean across seeds per fraction), y = mean ``metric`` on the
    held-out test set, shaded band = min--max (``band="minmax"``) or +/-1 SD
    (``band="sd"``) across seeds. Mirrors the ``Agg`` + ``savefig`` plotting style
    used elsewhere in the package.

    Returns the list of written PNG paths.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    log = logger or _logger
    if isinstance(sweep_metrics, (str, Path)):
        sweep_metrics = pd.read_csv(sweep_metrics)
    if sweep_metrics.empty or metric not in sweep_metrics.columns:
        log.warning("plot_auprc_vs_size: nothing to plot (empty or no %r).", metric)
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for model, g in sweep_metrics.groupby("model"):
        by_size = g.groupby("train_frac")
        xs, means, los, his = [], [], [], []
        for _, blk in by_size:
            vals = pd.to_numeric(blk[metric], errors="coerce").dropna()
            if vals.empty:
                continue
            xs.append(float(blk["n_train"].mean()))
            mean = float(vals.mean())
            means.append(mean)
            if band == "sd":
                sd = float(vals.std(ddof=0))
                los.append(mean - sd)
                his.append(mean + sd)
            else:
                los.append(float(vals.min()))
                his.append(float(vals.max()))
        if not xs:
            continue
        order = np.argsort(xs)
        xs = np.asarray(xs)[order]
        means = np.asarray(means)[order]
        los = np.asarray(los)[order]
        his = np.asarray(his)[order]

        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ax.fill_between(xs, los, his, alpha=0.2, color="tab:blue",
                        label=("min-max" if band != "sd" else "+/-1 SD"))
        ax.plot(xs, means, marker="o", color="tab:blue", label=f"mean {metric.upper()}")
        ax.set_xlabel("number of training samples")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{model}: {metric.upper()} vs. training-set size (held-out test)")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(model))
        path = out_dir / f"{metric}_vs_trainsize_{safe}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
        log.info("Wrote training-size curve: %s", path)

    return written


def run_finetune_pipeline(
    cohort: pd.DataFrame,
    final_df: pd.DataFrame,
    *,
    ferritin_threshold: float,
    xgb_models: list[tuple[str, Path]],
    output_dir: Path,
    finetune_output_dir: Path,
    test_frac: float,
    val_frac: float,
    train_sizes: str,
    sweep_seeds: int,
    base_seed: int,
    group_col_override: str | None,
    extra_estimators: int,
    learning_rate: float,
    early_stopping_rounds: int | None,
    eval_metric: str,
    metrics_by: list[str] | None,
    deepcbc: dict | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """End-to-end person-grouped three-way-split training-size sweep.

    Fine-tunes the XGBoost models (and, when available, the DeepCBC latent probe)
    across nested training-subset sizes and seeds, scoring each experiment on the
    fixed held-out **test** set. Exports per-experiment bundles + predictions, the
    canonical (primary-seed, full-pool) deployable bundles, the whole-cohort
    transport calibration, tidy/summary metrics CSVs, and one AUPRC-vs-size plot per
    model. Merges the canonical test predictions onto ``final_df``.

    Returns a dict with ``final_df`` (merged), ``finetuning_summary``,
    ``local_finetuned_tags``, ``local_finetuned_xgb_models``,
    ``transfer_calibration``, ``transfer_calibration_path``, ``metrics_pass``
    (for ``metrics_passes['finetuned_test']`` or ``None``), and artifact paths.
    """
    from external_validation_package.inference.finetune import (
        calibrate_on_full_cohort,
        find_best_sensspec_threshold,
        finetune_xgb_model,
        resolve_group_col,
        save_finetuned_bundle,
        save_transfer_calibration,
        three_way_split,
    )
    from external_validation_package.inference.metrics import (
        compute_stratified_metrics,
        format_metrics_table,
        sweep_metrics_row,
    )
    from external_validation_package.inference.predict import (
        _get_feature_names,
        load_model,
        run_model_predictions,
    )

    log = logger or _logger
    finetune_output_dir = Path(finetune_output_dir)
    output_dir = Path(output_dir)
    sweep_dir = finetune_output_dir / "experiments"

    y_cohort = (cohort["FERR"] < ferritin_threshold).astype(int)
    group_col = resolve_group_col(cohort, group_col_override, logger=log)
    if group_col is None:
        log.warning(
            "No person_id/PERSON_ID column found (and none supplied via "
            "--finetune-group-col); using a ROW-LEVEL split. Repeat measurements "
            "from one person may span train/val/test."
        )
    test_df, val_df, pool_df = three_way_split(
        cohort, y_cohort, test_frac=test_frac, val_frac=val_frac,
        seed=base_seed, group_col=group_col, logger=log,
    )
    y_pool = (pool_df["FERR"] < ferritin_threshold).astype(int)
    fractions = parse_train_sizes(train_sizes)
    seeds = derive_seeds(base_seed, sweep_seeds)

    # --- Resolve DeepCBC latents once (encoder is not re-run per experiment) ---
    latents_df = base_probe = probe_median = None
    probe_fns = None
    if deepcbc is not None and deepcbc.get("probe_bundle_path") is not None:
        try:
            from external_validation_package.inference.deepcbc_probe import (
                apply_probe,
                build_features,
                finetune_probe,
                load_probe_bundle,
                save_probe_bundle,
                sigmoid_calibration,
            )

            latents_df = deepcbc["resolve_latents_fn"](cohort)
            if latents_df is None or latents_df.empty:
                raise RuntimeError("no DeepCBC latents available for the cohort")
            base_probe = load_probe_bundle(deepcbc["probe_bundle_path"])
            probe_median = base_probe.get("hgb_median")
            probe_fns = dict(
                apply_probe=apply_probe, build_features=build_features,
                finetune_probe=finetune_probe, save_probe_bundle=save_probe_bundle,
                sigmoid_calibration=sigmoid_calibration,
            )
        except Exception as exc:  # probe sweep is optional; XGB still runs
            log.warning(
                "Skipping DeepCBC probe fine-tuning (%s); the XGBoost models are "
                "still swept.", exc,
            )
            latents_df = None

    def _probe_xy(frame: pd.DataFrame):
        sub = latents_df[
            latents_df["Sample No."].astype(str).isin(frame["Sample No."].astype(str))
        ]
        X, sn = probe_fns["build_features"](sub, frame, hgb_median=probe_median)
        ferr = frame.set_index(frame["Sample No."].astype(str))["FERR"]
        y = (
            ferr.reindex([str(s) for s in sn]).to_numpy() < ferritin_threshold
        ).astype(int)
        return X, sn, y

    # Outer accumulators populated by the experiment closure.
    ft_models: dict[str, dict] = {}
    local_finetuned_tags: list[str] = []
    local_finetuned_xgb_models: list[tuple[str, Path]] = []
    transfer_calibration: dict[str, dict] = {}
    canonical: dict = {"xgb": [], "probe": None, "test_scored": None}
    probe_tag = "deepcbc_ferr15_finetuned"

    def experiment_fn(train_df, val_df_, test_df_, *, frac, seed, n_train,
                      n_train_persons, is_primary_full):
        test_scored = test_df_.copy()
        test_scored["Sample No."] = test_scored["Sample No."].astype(str)
        exp_slug = f"trainfrac{frac:.2f}_n{n_train}_seed{seed}"

        for ft_key, ft_model_path in xgb_models:
            base_model = load_model(ft_model_path)
            features = _get_feature_names(base_model)
            try:
                cal, threshold, ft_stats = finetune_xgb_model(
                    base_model, features, train_df, val_df_, ferritin_threshold,
                    n_extra_estimators=extra_estimators, learning_rate=learning_rate,
                    seed=seed,
                    early_stopping_rounds=(early_stopping_rounds or None),
                    eval_metric=eval_metric, logger=log,
                )
            except Exception as exc:
                log.warning("Fine-tuning [%s] failed (%s); skipping.", ft_key, exc)
                continue
            ft_tag = f"{ft_key}_finetuned"
            prov = {
                "base_model": ft_key, "ferritin_threshold": ferritin_threshold,
                "train_frac": frac, "seed": seed, "n_train": n_train,
                "n_train_persons": n_train_persons, "stats": ft_stats,
            }
            exp_pkl, _ = save_finetuned_bundle(
                sweep_dir / ft_tag / exp_slug, ft_tag, cal, features, threshold,
                provenance=prov,
            )
            test_scored = run_model_predictions(
                test_scored, exp_pkl, float(threshold), logger=log
            )
            if is_primary_full:
                cpkl, csidecar = save_finetuned_bundle(
                    finetune_output_dir, ft_tag, cal, features, threshold,
                    provenance={**prov, "canonical": True},
                )
                canonical["xgb"].append((ft_tag, cpkl))
                local_finetuned_xgb_models.append((ft_tag, cpkl))
                ft_models[ft_tag] = {
                    "base_model": ft_key, "bundle_pkl": str(cpkl.resolve()),
                    "bundle_sidecar": str(csidecar.resolve()),
                    "threshold": float(threshold), "stats": ft_stats,
                }

        if latents_df is not None:
            try:
                X_tr, _, y_tr = _probe_xy(train_df)
                X_va, _, y_va = _probe_xy(val_df_)
                X_te, sn_te, _ = _probe_xy(test_df_)
                if len(y_tr) < 10 or len(np.unique(y_tr)) < 2:
                    raise RuntimeError(f"probe train too small (n={len(y_tr)})")
                new_probe = probe_fns["finetune_probe"](
                    base_probe, X_tr, y_tr, X_va, y_va, seed=seed, logger=log
                )
                probe_fns["save_probe_bundle"](
                    sweep_dir / probe_tag / exp_slug / f"{probe_tag}.pkl",
                    new_probe, tag=probe_tag,
                )
                proba_te, ypred_te = probe_fns["apply_probe"](X_te, new_probe)
                probe_scored = pd.DataFrame({
                    "Sample No.": [str(s) for s in sn_te],
                    f"y_pred_proba_{probe_tag}": proba_te,
                    f"y_pred_{probe_tag}": ypred_te,
                    f"used_threshold_{probe_tag}": new_probe["threshold"],
                }).drop_duplicates(subset="Sample No.", keep="last")
                test_scored = test_scored.merge(
                    probe_scored, on="Sample No.", how="left"
                )
                if is_primary_full:
                    pb_pkl, pb_sidecar = probe_fns["save_probe_bundle"](
                        finetune_output_dir / f"{probe_tag}.pkl", new_probe,
                        tag=probe_tag,
                    )
                    canonical["probe"] = new_probe
                    ft_models[probe_tag] = {
                        "base_model": "deepcbc_ferr15",
                        "bundle_pkl": str(pb_pkl.resolve()),
                        "bundle_sidecar": str(pb_sidecar.resolve()),
                        "threshold": float(new_probe["threshold"]),
                        "stats": new_probe.get("provenance", {}),
                    }
            except Exception as exc:
                log.warning("Fine-tuning [deepcbc] failed (%s); skipping.", exc)

        exp_out = sweep_dir / exp_slug
        exp_out.mkdir(parents=True, exist_ok=True)
        test_scored.to_csv(exp_out / "test_predictions.csv", index=False)
        if is_primary_full:
            canonical["test_scored"] = test_scored.copy()

        return sweep_metrics_row(
            test_scored, ferritin_threshold, n_train=n_train,
            n_train_persons=n_train_persons, train_frac=frac, seed=seed,
        )

    log.info(
        "Sweeping fine-tuning: sizes=%s x seeds=%s on %d pool / %d val / %d test "
        "rows (group_col=%s).",
        fractions, seeds, len(pool_df), len(val_df), len(test_df), group_col,
    )
    sweep_metrics = run_size_sweep(
        pool_df, y_pool, val_df, test_df,
        fractions=fractions, seeds=seeds, experiment_fn=experiment_fn,
        group_col=group_col, logger=log,
    )

    # --- Whole-cohort transport calibration (unchanged intent: uses ALL data) ---
    for base_key, base_path in xgb_models:
        try:
            bm = load_model(base_path)
            transfer_calibration[base_key] = calibrate_on_full_cohort(
                bm, _get_feature_names(bm), cohort, ferritin_threshold, logger=log
            )
        except Exception as exc:
            log.warning("Full-cohort calibration [%s] failed (%s).", base_key, exc)
    for ft_tag, cpkl in canonical["xgb"]:
        try:
            fm = load_model(Path(cpkl))
            transfer_calibration[ft_tag] = calibrate_on_full_cohort(
                fm, _get_feature_names(fm), cohort, ferritin_threshold, logger=log
            )
        except Exception as exc:
            log.warning("Full-cohort calibration [%s] failed (%s).", ft_tag, exc)
    if latents_df is not None and probe_fns is not None:
        try:
            X_full, sn_full = probe_fns["build_features"](
                latents_df, cohort, hgb_median=probe_median
            )
            ferr_full = cohort.set_index(cohort["Sample No."].astype(str))["FERR"]
            y_full = (
                pd.to_numeric(
                    ferr_full.reindex([str(s) for s in sn_full]), errors="coerce"
                ).to_numpy() < ferritin_threshold
            ).astype(int)
            probe_targets = [("deepcbc_ferr15", base_probe)]
            if canonical["probe"] is not None:
                probe_targets.append((probe_tag, canonical["probe"]))
            for pc_tag, probe_obj in probe_targets:
                if len(np.unique(y_full)) < 2:
                    break
                proba_full, _ = probe_fns["apply_probe"](X_full, probe_obj)
                (a_cal, b_cal), cal_fn = probe_fns["sigmoid_calibration"](
                    proba_full, y_full
                )
                thr_cal = find_best_sensspec_threshold(
                    y_full, cal_fn(proba_full), logger=log
                )
                transfer_calibration[pc_tag] = {
                    "calibration_a": float(a_cal), "calibration_b": float(b_cal),
                    "threshold": float(thr_cal), "n_samples": int(len(y_full)),
                    "n_positives": int(y_full.sum()),
                    "p_raw": "apply_probe(X, bundle)[0]",
                    "apply": (
                        "p_cal = 1.0 / (1.0 + exp(-(calibration_a * p_raw + "
                        "calibration_b))); y_pred = int(p_cal >= threshold)"
                    ),
                }
        except Exception as exc:
            log.warning("Full-cohort probe calibration failed (%s).", exc)

    transfer_calibration_path = None
    if transfer_calibration:
        cal_path = save_transfer_calibration(finetune_output_dir, transfer_calibration)
        transfer_calibration_path = str(cal_path.resolve())

    # --- Sweep metrics CSVs + plots ---
    sweep_csv = summary_csv = None
    plot_paths: list[str] = []
    if not sweep_metrics.empty:
        sweep_csv = str((finetune_output_dir / "metrics_finetune_sweep.csv").resolve())
        finetune_output_dir.mkdir(parents=True, exist_ok=True)
        sweep_metrics.to_csv(finetune_output_dir / "metrics_finetune_sweep.csv",
                             index=False)
        summary = summarize_sweep(sweep_metrics)
        if not summary.empty:
            summary_csv = str(
                (finetune_output_dir / "metrics_finetune_sweep_summary.csv").resolve()
            )
            summary.to_csv(
                finetune_output_dir / "metrics_finetune_sweep_summary.csv", index=False
            )
        plot_paths = [
            str(p) for p in plot_auprc_vs_size(
                sweep_metrics, finetune_output_dir / "plots", logger=log
            )
        ]

    # --- Canonical (full-pool) held-out test metrics + merge onto final_df ---
    metrics_pass = None
    ft_metrics_csv = None
    test_scored = canonical["test_scored"]
    if ft_models and test_scored is not None:
        ft_metrics_df = compute_stratified_metrics(
            test_scored, ferritin_threshold, by=metrics_by
        )
        if not ft_metrics_df.empty:
            ft_metrics_csv = str((output_dir / "metrics_finetuned.csv").resolve())
            ft_metrics_df.to_csv(output_dir / "metrics_finetuned.csv", index=False)
            print(
                f"\n--- Fine-tuned vs base metrics (held-out test, full pool, "
                f"FERR < {ferritin_threshold:g}) ---"
            )
            print(format_metrics_table(ft_metrics_df))
            print()
            metrics_pass = {
                "label": "fine-tuned vs base (held-out test, full pool)",
                "ferritin_threshold": ferritin_threshold,
                "metrics_csv": ft_metrics_csv,
            }

        ft_pred_cols = [
            col for tag in ft_models
            for col in (f"y_pred_proba_{tag}", f"y_pred_{tag}", f"used_threshold_{tag}")
            if col in test_scored.columns
        ]
        if ft_pred_cols:
            ft_merge = (
                test_scored[["Sample No.", *ft_pred_cols]]
                .copy().drop_duplicates(subset="Sample No.", keep="last")
            )
            ft_merge["Sample No."] = ft_merge["Sample No."].astype(str)
            final_df = final_df.copy()
            final_df["Sample No."] = final_df["Sample No."].astype(str)
            final_df = final_df.merge(ft_merge, on="Sample No.", how="left")
            local_finetuned_tags.extend(ft_models.keys())

    finetuning_summary = {
        "output_dir": str(finetune_output_dir.resolve()),
        "test_frac": test_frac, "val_frac": val_frac,
        "train_sizes": fractions, "sweep_seeds": seeds,
        "group_col": group_col,
        "extra_estimators": extra_estimators, "learning_rate": learning_rate,
        "early_stopping_rounds": early_stopping_rounds, "eval_metric": eval_metric,
        "seed": base_seed,
        "metrics_csv": ft_metrics_csv,
        "sweep_metrics_csv": sweep_csv, "sweep_summary_csv": summary_csv,
        "plots": plot_paths,
        "models": ft_models,
        "transfer_calibration_json": transfer_calibration_path,
        "transfer_calibration": transfer_calibration,
    } if ft_models else None

    return {
        "final_df": final_df,
        "finetuning_summary": finetuning_summary,
        "local_finetuned_tags": local_finetuned_tags,
        "local_finetuned_xgb_models": local_finetuned_xgb_models,
        "transfer_calibration": transfer_calibration,
        "transfer_calibration_path": transfer_calibration_path,
        "metrics_pass": metrics_pass,
    }

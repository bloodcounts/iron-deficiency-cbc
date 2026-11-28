#!/usr/bin/env python3
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# Third-party loggers that are extremely chatty at DEBUG (matplotlib's font
# manager alone emits hundreds of lines). They are pinned to INFO so the debug
# log file stays focused on this package's own diagnostics.
_NOISY_LOGGERS = ("matplotlib", "PIL", "fontTools", "h5py", "numexpr", "asyncio")


def _configure_logging(console_level: int, log_file: Path | None) -> None:
    """Set up console + (optional) debug-level file logging.

    The root logger is set to ``DEBUG`` so the file handler can capture
    everything; the console handler is filtered to ``console_level`` (the user's
    ``--log-level``) so console output is unchanged. The file handler always
    records at ``DEBUG`` — the point is a complete, shareable trace for
    colleagues running on machines we cannot access.

    Parameters
    ----------
    console_level
        Logging level for the console (stderr) handler.
    log_file
        Destination for the debug log, or ``None`` to skip the file handler.
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    # Drop any handlers from a previous call / a stray basicConfig so messages
    # are not duplicated when main() is invoked more than once in a process.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler()
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    root.addHandler(console)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
        root.addHandler(file_handler)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)


STANDARD_MODEL = "ferrlessthan15_alltimepoints_multilevel_noRET_noPLTF_xgboost_standard_FBC_alltimepoints_model.pkl"
HD_MODEL = "ferrlessthan15_alltimepoints_multilevel_noRET_noPLTF_xgboost_HD_FBC_noRET_noPLTF_model.pkl"
DEEPCBC_CHECKPOINT = "ferr_finetuned_ret_pltf_260414_120020.pt"
DEEPCBC_PROBE_BUNDLE = "deepcbc_latent_probe.pkl"


def _resolve_deepcbc_latents(
    latents_csv: Path | None,
    checkpoint_path: Path | None,
    hdf5_dir: Path | None,
    metadata_df: pd.DataFrame,
    *,
    device: str = "cpu",
    num_workers: int = 0,
    logger: logging.Logger | None = None,
) -> pd.DataFrame | None:
    """Load cached DeepCBC latents, or extract them once if not cached.

    Prefers the ``latents_deepcbc.csv`` written by the DeepCBC inference stage so
    probe bundles can be scored without re-running the (expensive) encoder. Falls
    back to a fresh extraction when a checkpoint + HDF5 tree are available, and
    returns ``None`` when neither source exists.

    Parameters
    ----------
    latents_csv : Path or None
        Cached latents CSV from the DeepCBC stage (may not exist).
    checkpoint_path, hdf5_dir : Path or None
        Encoder checkpoint and HDF5 tree for a fallback extraction.
    metadata_df : pandas.DataFrame
        Metadata for the fallback extraction.
    device, num_workers :
        Forwarded to :func:`extract_latents`.
    logger : logging.Logger, optional

    Returns
    -------
    pandas.DataFrame or None
        Latents (``Sample No.`` + ``mu_*``), or ``None`` if unavailable.
    """
    log = logger or logging.getLogger(__name__)
    if latents_csv is not None and Path(latents_csv).exists():
        log.info("Reusing cached DeepCBC latents from %s", latents_csv)
        df = pd.read_csv(latents_csv)
        df["Sample No."] = df["Sample No."].astype(str)
        return df
    if checkpoint_path is not None and hdf5_dir is not None:
        from external_validation_package.inference.deepcbc_latents import extract_latents

        log.info("Extracting DeepCBC latents for probe scoring (no cache found).")
        return extract_latents(
            metadata_df, hdf5_dir, checkpoint_path,
            device=device, num_workers=num_workers, logger=log,
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone external validation for ferritin<15 models (XGBoost + DeepCBC)"
    )
    parser.add_argument("--dataset-root", required=True, help="INTERVAL-style HAAS_processed root")
    parser.add_argument("--metadata-csv", required=True, help="Metadata CSV with 'Sample No.'")
    parser.add_argument("--output-dir", default="validation_outputs", help="Output directory")
    parser.add_argument(
        "--artifacts-dir",
        default=str(Path(__file__).resolve().parent / "artifacts"),
        help="Artifact directory bundled with package",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Console logging level (the debug log file always records DEBUG).",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="PATH",
        help=(
            "Path for the debug-level log file (default: "
            "<output-dir>/validate_external.log). The console still logs at "
            "--log-level; the file always captures DEBUG, including any uncaught "
            "exception traceback. Share this file when reporting issues."
        ),
    )
    parser.add_argument(
        "--no-log-file",
        action="store_true",
        help="Disable writing the debug log file (console logging only).",
    )
    parser.add_argument(
        "--skip-deepcbc",
        action="store_true",
        help="Skip the DeepCBC stage entirely (XGBoost only). Useful for quick iteration.",
    )
    parser.add_argument(
        "--deepcbc-hdf5-dir",
        default=None,
        help=(
            "Path to a previously-built HDF5 tree for DeepCBC inference. "
            "If provided, the HDF5 build step is skipped."
        ),
    )
    parser.add_argument(
        "--impedance-from-hdf5",
        action="store_true",
        help=(
            "Recover the impedance (RBC_RAW) features from the pre-built DeepCBC "
            "HDF5 tree instead of reading raw OutputData files. Requires "
            "--deepcbc-hdf5-dir. Use this when a site holds the DeepCBC HDF5s and "
            "XN_SAMPLE but not the OutputData/SCT folders. NOTE: flow (SCT) "
            "features cannot be recovered from the HDF5 and stay NaN, so the HD "
            "model runs without its flow features."
        ),
    )
    parser.add_argument(
        "--deepcbc-device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device used for DeepCBC inference (default: cpu).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "Worker processes for HDF5 preprocessing and DeepCBC DataLoader. "
            "0 lets raw_data_preparation pick a sensible default."
        ),
    )
    parser.add_argument(
        "--deepcbc-channels",
        default="WNR,WDF",
        help="Comma-separated SCT channel families to preprocess into HDF5 (default: WNR,WDF).",
    )
    parser.add_argument(
        "--max-metadata-rows",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Use only the first N rows of the metadata CSV (after loading). "
            "Useful for smoke tests (e.g. N=50). HDF5 preprocessing is scoped "
            "to merged timestamps + sample IDs when N is set."
        ),
    )
    parser.add_argument(
        "--disable-cbc-filter",
        action="store_true",
        help=(
            "Disable the full-standard-CBC eligibility filter. By default, only "
            "samples carrying a complete standard EHR-CBC feature set are scored "
            "or fine-tuned; this restores the previous behaviour of scoring every "
            "metadata sample (filling absent features with NaN)."
        ),
    )
    parser.add_argument(
        "--cbc-filter-exclude",
        default=None,
        metavar="F1,F2,...",
        help=(
            "Comma-separated standard-CBC features that do NOT gate eligibility. "
            "Defaults to FBC_analyser_ID,NRBC_10_9_L,IG_10_9_L (machine ID + the "
            "two extended differential parameters not universally exported). "
            "Pass an explicit list to override; the remaining standard-CBC "
            "features must all be present for a sample to be scored."
        ),
    )
    parser.add_argument(
        "--metrics-by",
        default=None,
        help=(
            "Comma-separated categorical metadata columns to stratify the "
            "end-of-run metrics on (e.g. 'timepoint'). Per-category metrics are "
            "a quick subgroup sanity check and are computed only when the "
            "metadata carries a ferritin label (FERR)."
        ),
    )
    parser.add_argument(
        "--ferritin-threshold",
        type=float,
        default=15.0,
        help=(
            "Ferritin cut-off (FERR <) defining a positive sample for the "
            "end-of-run metrics (default: 15)."
        ),
    )
    parser.add_argument(
        "--secondary-ferritin-threshold",
        type=float,
        default=30.0,
        help=(
            "Additional ferritin cut-off for a second set of metrics passes "
            "(default: 30). All metrics passes are repeated at this threshold "
            "for debugging/comparison. Set to 0 to disable."
        ),
    )
    parser.add_argument(
        "--anaemia-thresh-f",
        type=float,
        default=110.0,
        metavar="G_PER_L",
        help=(
            "Female haemoglobin anaemia threshold in g/L (default: 110). "
            "Validation sites are pregnancy cohorts, where the anaemia cut-off "
            "is 110 g/L rather than the standard 120 g/L, so HGB-driven "
            "conventional-screening positives are shifted down by 10 g/L. Also "
            "defines the non-anaemic boundary for the NAID metrics pass."
        ),
    )
    parser.add_argument(
        "--anaemia-thresh-m",
        type=float,
        default=130.0,
        metavar="G_PER_L",
        help=(
            "Male haemoglobin anaemia threshold in g/L (default: 130). Used for "
            "conventional screening and the non-anaemic (NAID) boundary."
        ),
    )
    parser.add_argument(
        "--confidence-quantile",
        type=float,
        default=0.1,
        help=(
            "Tail fraction for the confident-predictions metrics pass "
            "(default: 0.1 -> lowest and highest 10%% of each model's predicted "
            "probability). Set to 0 to disable that pass."
        ),
    )
    parser.add_argument(
        "--skip-hb-ferritin",
        action="store_true",
        help=(
            "Skip the haemoglobin-ferritin relationship metric (Hb~ferritin "
            "plots + Hill-model R90 fit). Computed by default whenever the "
            "metadata carries a ferritin label (FERR) and HGB_g_L is available."
        ),
    )
    parser.add_argument(
        "--hb-ferritin-bootstrap",
        type=int,
        default=500,
        metavar="N",
        help=(
            "Bootstrap iterations for the Hill-model R90 confidence interval "
            "(default: 500). Set to 0 to report the point estimate only."
        ),
    )
    parser.add_argument(
        "--skip-prediction-scatter",
        action="store_true",
        help=(
            "Skip the per-model predicted-class Hb-ferritin scatter plots. By "
            "default, whenever FERR and HGB_g_L are available, each model gets a "
            "Hb~ferritin scatter (per sex) with points coloured by predicted "
            "class (grey = non-ID, red = ID) plus ferritin and anaemia reference "
            "lines, written to prediction_scatter/."
        ),
    )
    parser.add_argument(
        "--skip-waterfall-plots",
        action="store_true",
        help=(
            "Skip the SHAP waterfall-plot debugging pass. By default, whenever a "
            "ferritin label (FERR) is available, per-sample SHAP waterfall plots "
            "are rendered for the two XGBoost models (EHR-CBC + HD-CBC) into "
            "waterfall_plots/<model>/ for correct and wrong predictions."
        ),
    )
    parser.add_argument(
        "--waterfall-plots-per-group",
        type=int,
        default=5,
        metavar="N",
        help=(
            "Samples drawn from each confusion-matrix cell for the SHAP "
            "waterfall-plot pass (default: 5 -> 10 correct + 10 wrong per model)."
        ),
    )
    parser.add_argument(
        "--waterfall-max-display",
        type=int,
        default=20,
        metavar="N",
        help=(
            "Maximum number of named features shown per SHAP waterfall plot "
            "before the rest are collapsed into a single row (default: 20)."
        ),
    )
    parser.add_argument(
        "--skip-shap-summary",
        action="store_true",
        help=(
            "Skip the global SHAP summary pass. By default a beeswarm, a "
            "mean|SHAP| bar and per-feature dependence plots are rendered for the "
            "two XGBoost models (EHR-CBC + HD-CBC) into shap_summary/<model>/. "
            "This is the cohort-wide counterpart of the per-sample waterfalls and "
            "needs no labels."
        ),
    )
    parser.add_argument(
        "--skip-tree-structure",
        action="store_true",
        help=(
            "Skip the XGBoost split-threshold pass. By default the learned split "
            "points of each tabular model are aggregated (gain/cover-weighted) "
            "into tree_splits/. This is purely model-intrinsic (no data needed)."
        ),
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help=(
            "Skip the calibration + permutation-importance pass. By default, "
            "whenever a ferritin label (FERR) is available, a reliability curve, "
            "Brier score, calibration slope/intercept and permutation importance "
            "are computed for the two XGBoost models into calibration/."
        ),
    )
    parser.add_argument(
        "--calibration-perm-repeats",
        type=int,
        default=30,
        metavar="N",
        help="Permutation-importance repeats for the calibration pass (default: 30).",
    )
    parser.add_argument(
        "--diag-top-features",
        type=int,
        default=12,
        metavar="N",
        help=(
            "Features (ranked by importance) given a dependence plot / split "
            "histogram in the SHAP-summary and tree-structure passes (default: 12)."
        ),
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help=(
            "Fine-tune the two bundled XGBoost models (EHR-CBC + HD-CBC) and the "
            "DeepCBC probe on this site's labelled data, then export the adapted "
            "models so they can be tested on further external sites. Requires a "
            "ferritin label (FERR). Uses a person-grouped THREE-way split: a "
            "held-out test set (--finetune-test-frac), a val set "
            "(--finetune-val-frac; calibration + operating threshold + XGBoost "
            "early stopping), and the remaining train pool. A sweep re-fits each "
            "model on nested subsets of the pool (--finetune-train-sizes) over "
            "several seeds (--finetune-sweep-seeds), reporting test-set metrics per "
            "experiment and writing one AUPRC-vs-training-size plot per model. The "
            "canonical full-pool models are exported and their held-out test "
            "predictions surfaced downstream. Additionally, for every model a Platt "
            "sigmoid (A, B) + threshold are fit on the WHOLE local labelled cohort "
            "and written to <finetune-output-dir>/full_cohort_calibration.json as "
            "transport artifacts for re-application at a separate site."
        ),
    )
    parser.add_argument(
        "--finetune-test-frac",
        type=float,
        default=0.1,
        metavar="FRAC",
        help=(
            "Held-out test fraction for the fine-tuning three-way split; metrics "
            "and saved predictions are computed on it (default: 0.1)."
        ),
    )
    parser.add_argument(
        "--finetune-val-frac",
        type=float,
        default=0.1,
        metavar="FRAC",
        help=(
            "Validation fraction of the fine-tuning three-way split; used for "
            "calibration, operating threshold and XGBoost early stopping "
            "(default: 0.1)."
        ),
    )
    parser.add_argument(
        "--finetune-train-sizes",
        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
        metavar="CSV",
        help=(
            "Comma-separated fractions of the train pool to sweep, each in (0, 1] "
            "(default: 0.1,...,1.0). Subsets are nested (smaller ⊂ larger) so the "
            "AUPRC-vs-size curve is comparable across sizes."
        ),
    )
    parser.add_argument(
        "--finetune-sweep-seeds",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Number of subsample seeds per training size (for the error band). The "
            "first is --finetune-seed, whose full-pool models are exported "
            "(default: 3)."
        ),
    )
    parser.add_argument(
        "--finetune-group-col",
        default=None,
        metavar="COL",
        help=(
            "Metadata column to group splits on so a person's repeat measurements "
            "never straddle splits (default: auto-detect person_id/PERSON_ID; "
            "row-level split with a warning if absent)."
        ),
    )
    parser.add_argument(
        "--finetune-early-stopping-rounds",
        type=int,
        default=20,
        metavar="N",
        help=(
            "Stop appending XGBoost trees once the val --finetune-eval-metric has "
            "not improved for N rounds; 0 disables (fixed --finetune-extra-"
            "estimators rounds). Default: 20."
        ),
    )
    parser.add_argument(
        "--finetune-eval-metric",
        default="aucpr",
        metavar="METRIC",
        help="XGBoost early-stopping validation metric (default: aucpr).",
    )
    parser.add_argument(
        "--finetune-extra-estimators",
        type=int,
        default=300,
        metavar="N",
        help=(
            "Cap on additional boosting rounds appended on top of the base INTERVAL "
            "booster during warm-start fine-tuning; with early stopping the actual "
            "count is usually smaller (default: 300)."
        ),
    )
    parser.add_argument(
        "--finetune-learning-rate",
        type=float,
        default=0.01,
        metavar="LR",
        help="Learning rate for the appended fine-tuning rounds (default: 0.01).",
    )
    parser.add_argument(
        "--finetune-seed",
        type=int,
        default=42,
        help="Random seed for the fine-tuning split and estimator (default: 42).",
    )
    parser.add_argument(
        "--finetune-output-dir",
        default=None,
        help=(
            "Directory for exported fine-tuned bundles "
            "(default: <output-dir>/finetuned_models)."
        ),
    )
    parser.add_argument(
        "--finetuned-models-dir",
        action="append",
        default=None,
        metavar="DIR",
        help=(
            "Directory of externally produced fine-tuned bundles (<tag>.pkl + "
            "<tag>.json sidecar) to score on the full site cohort through the "
            "normal inference + metrics pipeline. Repeatable. Use this to test a "
            "model fine-tuned at another site on this one."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    # Resolve the output directory up front so the debug log file can live
    # inside it from the very first log line.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.no_log_file:
        log_file = None
    elif args.log_file:
        log_file = Path(args.log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        log_file = output_dir / "validate_external.log"
    _configure_logging(getattr(logging, args.log_level), log_file)
    logger = logging.getLogger(__name__)
    # Route uncaught exceptions through logging so the traceback also lands in
    # the debug log file (the default stderr traceback is preserved too).
    if log_file is not None:
        def _log_uncaught(exc_type, exc, tb):
            logger.critical("Unhandled exception", exc_info=(exc_type, exc, tb))
            sys.__excepthook__(exc_type, exc, tb)

        sys.excepthook = _log_uncaught
        logger.info(
            "Writing debug-level logs to %s (console level: %s).",
            log_file, args.log_level,
        )
    t0 = time.perf_counter()

    if args.impedance_from_hdf5 and args.deepcbc_hdf5_dir is None:
        raise ValueError(
            "--impedance-from-hdf5 requires --deepcbc-hdf5-dir (the pre-built "
            "HDF5 tree is the impedance source)."
        )

    from external_validation_package.feature_extract.flowcyto import generate_flow_features
    from external_validation_package.feature_extract.impedance import (
        generate_impedance_features,
        generate_impedance_features_from_hdf5,
    )
    from external_validation_package.feature_extract.merge_features import merge_input_tables
    from external_validation_package.feature_extract.xn_sample import (
        load_xn_sample_features,
    )
    from external_validation_package.inference.predict import (
        CONVENTIONAL_SCREENING_TAG,
        DEFAULT_CBC_FILTER_EXCLUDE,
        _get_feature_names,
        _load_feature_names_fallback,
        full_cbc_mask,
        load_model,
        load_thresholds,
        non_anaemic_mask,
        required_cbc_features,
        run_conventional_screening,
        run_model_predictions,
        save_outputs,
    )
    dataset_root = Path(args.dataset_root)
    metadata_csv = Path(args.metadata_csv)
    artifacts_dir = Path(args.artifacts_dir)
    # output_dir was resolved and created at the top of main() so logging could
    # start writing into it immediately.

    models_dir = artifacts_dir / "models"
    gates_dir = artifacts_dir / "flow_gates"
    impedance_dir = artifacts_dir / "impedance"
    deepcbc_dir = artifacts_dir / "deepcbc"

    standard_model_path = models_dir / STANDARD_MODEL
    hd_model_path = models_dir / HD_MODEL
    if not standard_model_path.exists() or not hd_model_path.exists():
        raise FileNotFoundError("Missing bundled model files in artifacts/models")

    metadata_df = pd.read_csv(metadata_csv, low_memory=False)
    if "Sample No." not in metadata_df.columns:
        raise ValueError("Metadata CSV must include 'Sample No.'")
    if args.max_metadata_rows is not None and args.max_metadata_rows > 0:
        metadata_df = metadata_df.head(args.max_metadata_rows).reset_index(drop=True)
        logger.info(
            "Using first %d metadata rows (--max-metadata-rows)",
            len(metadata_df),
        )
    metadata_df["Sample No."] = metadata_df["Sample No."].astype(str)
    metadata_sample_nos = set(metadata_df["Sample No."].unique())
    logger.info(
        "Loaded metadata from %s with %d rows and %d unique sample IDs",
        metadata_csv,
        len(metadata_df),
        len(metadata_sample_nos),
    )
    logger.debug(
        "Metadata columns (%d total): %s",
        len(metadata_df.columns),
        list(metadata_df.columns)[:40],
    )
    logger.debug(
        "First 5 metadata Sample No.: %s",
        sorted(metadata_sample_nos)[:5],
    )
    logger.info(
        "Restricting impedance + flow extraction to %d metadata samples",
        len(metadata_sample_nos),
    )

    def _safe_extract(name: str, fn, empty_cols: list[str]) -> pd.DataFrame:
        """Run an extractor, capture known failure modes, return empty frame.

        Returning an empty frame (with a stable schema) lets the pipeline
        proceed so that surviving modalities can still score, per the
        external-validation contract (XGBoost tolerates NaN features).
        """
        step_t0 = time.perf_counter()
        logger.info("Starting %s extraction...", name)
        try:
            df = fn()
        except (FileNotFoundError, ValueError) as exc:
            logger.warning(
                "%s extraction unavailable: %s. "
                "Proceeding with 0 rows for this modality — downstream model "
                "features will be filled with NaN.",
                name, exc,
            )
            df = pd.DataFrame(columns=empty_cols)
        logger.info(
            "Finished %s extraction: %d rows, %d columns in %.1fs",
            name, len(df), len(df.columns), time.perf_counter() - step_t0,
        )
        if len(df) > 0:
            logger.debug(
                "%s column preview (first 30): %s",
                name, list(df.columns)[:30],
            )
        return df

    xn_sample_df = _safe_extract(
        "XN_SAMPLE",
        lambda: load_xn_sample_features(dataset_root, sample_nos=metadata_sample_nos),
        empty_cols=["Sample No.", "analyser_datetime"],
    )
    impedance_source = "hdf5" if args.impedance_from_hdf5 else "outputdata"
    if args.impedance_from_hdf5:
        deepcbc_hdf5_dir = Path(args.deepcbc_hdf5_dir)
        logger.info(
            "Deriving impedance (RBC_RAW) features from pre-built HDF5 tree: %s",
            deepcbc_hdf5_dir,
        )
        impedance_extractor = lambda: generate_impedance_features_from_hdf5(
            deepcbc_hdf5_dir, impedance_dir, sample_nos=metadata_sample_nos
        )
    else:
        impedance_extractor = lambda: generate_impedance_features(
            dataset_root, impedance_dir, sample_nos=metadata_sample_nos
        )
    impedance_df = _safe_extract(
        "impedance",
        impedance_extractor,
        empty_cols=["Sample No.", "ana_datetime"],
    )
    flow_df = _safe_extract(
        "flow",
        lambda: generate_flow_features(dataset_root, gates_dir, metadata_df),
        empty_cols=["Sample No.", "ana_datetime"],
    )
    step_start = time.perf_counter()
    logger.info("Merging metadata, impedance, and flow features...")
    merged_df = merge_input_tables(
        metadata_csv,
        impedance_df,
        flow_df,
        metadata_df=metadata_df,
        xn_sample_df=xn_sample_df,
    )
    logger.info(
        "Finished merge: %d rows, %d columns in %.1fs",
        len(merged_df),
        len(merged_df.columns),
        time.perf_counter() - step_start,
    )

    # --- Per-source coverage diagnostic ---
    # Coverage is computed from the source frames (what each extractor
    # actually produced for each Sample No.) rather than from post-merge
    # column heuristics. The latter is fragile: an empty-schema flow frame
    # silently collapses to "0/0" and a metadata CSV that happens to carry
    # WNR_/WDF_-prefixed columns can give a false positive.
    n_total = len(metadata_df)

    def _n_covered(source_df: pd.DataFrame) -> int:
        if "Sample No." not in source_df.columns or len(source_df) == 0:
            return 0
        src_ids = set(source_df["Sample No."].astype(str).unique())
        return len(metadata_sample_nos & src_ids)

    cov_xn = _n_covered(xn_sample_df)
    cov_imp = _n_covered(impedance_df)
    cov_flow = _n_covered(flow_df)

    def _pct(n: int) -> float:
        return 100.0 * n / n_total if n_total else 0.0

    coverage_lines = [
        f"  XN_SAMPLE (EHR/HD-CBC FBC):   {cov_xn:>5d} / {n_total:<5d}  ({_pct(cov_xn):5.1f}%)",
        f"  OutputData (impedance/R-CBC): {cov_imp:>5d} / {n_total:<5d}  ({_pct(cov_imp):5.1f}%)",
        f"  SCT     (flow cytometry):     {cov_flow:>5d} / {n_total:<5d}  ({_pct(cov_flow):5.1f}%)",
    ]
    log_fn = logger.warning if (cov_xn < n_total or cov_imp < n_total or cov_flow < n_total) else logger.info
    log_fn(
        "Per-source sample coverage (share of %d metadata samples with a row in each source):\n%s",
        n_total, "\n".join(coverage_lines),
    )

    # DEBUG: highlight which samples are missing from each source.
    if logger.isEnabledFor(logging.DEBUG):
        for name, src_df in (("XN_SAMPLE", xn_sample_df), ("impedance", impedance_df), ("flow", flow_df)):
            src_ids = set(src_df["Sample No."].astype(str).unique()) if "Sample No." in src_df.columns else set()
            missing_ids = sorted(metadata_sample_nos - src_ids)
            if missing_ids:
                logger.debug(
                    "%s: %d metadata samples missing from this source (first 10): %s",
                    name, len(missing_ids), missing_ids[:10],
                )
    if args.impedance_from_hdf5 and cov_flow < n_total:
        logger.warning(
            "Impedance was derived from the HDF5 tree, but flow (SCT) features "
            "cannot be recovered from HDF5 and are missing for %d/%d samples. "
            "The HD model scores those rows without its flow gate features "
            "(XGBoost fills them with NaN); HD results are degraded accordingly.",
            n_total - cov_flow, n_total,
        )
    # --- End coverage diagnostic ---

    # --- Full standard-CBC eligibility filter ---
    # This experiment tests whether the models can infer iron deficiency from a
    # complete blood count, so a sample is eligible only when it carries the full
    # standard EHR-CBC feature set. Samples that matched no CBC (all features NaN
    # bar age/sex) — the all-NaN "false negatives" seen in the waterfall plots —
    # are dropped here, before any inference or fine-tuning, rather than being
    # scored with NaN-filled features and diluting the reported metrics. The two
    # extended differential parameters (NRBC, IG) and the analyser ID do not gate
    # eligibility; see ``predict.DEFAULT_CBC_FILTER_EXCLUDE``.
    cbc_filter_summary: dict | None = None
    if args.disable_cbc_filter:
        logger.warning(
            "Full standard-CBC eligibility filter disabled (--disable-cbc-filter): "
            "scoring every metadata sample, including those without a complete CBC."
        )
    else:
        standard_features = _load_feature_names_fallback(standard_model_path)
        if standard_features is None:
            standard_features = _get_feature_names(load_model(standard_model_path))
        if standard_features is None:
            raise ValueError(
                "Cannot determine the standard EHR-CBC feature list to build the "
                "CBC eligibility filter. Pass --disable-cbc-filter to bypass it."
            )
        cbc_exclude = (
            tuple(
                c.strip()
                for c in args.cbc_filter_exclude.split(",")
                if c.strip()
            )
            if args.cbc_filter_exclude is not None
            else DEFAULT_CBC_FILTER_EXCLUDE
        )
        required = required_cbc_features(standard_features, exclude=cbc_exclude)
        eligible = full_cbc_mask(merged_df, required, logger=logger)
        n_before = len(merged_df)
        n_eligible = int(eligible.sum())
        logger.info(
            "Full standard-CBC eligibility filter: %d/%d samples carry the "
            "complete standard CBC (%d required features: %s); dropping %d "
            "without it. Excluded from the requirement: %s.",
            n_eligible, n_before, len(required), required,
            n_before - n_eligible, list(cbc_exclude),
        )
        if n_eligible == 0:
            raise ValueError(
                "Full standard-CBC eligibility filter removed every sample: no "
                "metadata sample carries the complete standard CBC. Check the "
                "XN_SAMPLE extraction (--log-level DEBUG for per-source coverage) "
                "or pass --disable-cbc-filter to bypass the filter."
            )
        merged_df = merged_df[eligible].reset_index(drop=True)
        cbc_filter_summary = {
            "n_before": int(n_before),
            "n_eligible": int(n_eligible),
            "n_dropped": int(n_before - n_eligible),
            "required_features": required,
            "excluded_features": list(cbc_exclude),
        }
    # --- End CBC eligibility filter ---

    # Decide DeepCBC availability early so we can advertise it and skip
    # cleanly if its raw inputs (OutputData + SCT) are not present.
    # The coverage-based skips below assume DeepCBC's inputs come from the raw
    # OutputData/SCT folders. When a pre-built HDF5 tree is supplied, DeepCBC
    # scores directly from it and needs neither, so those heuristics are bypassed.
    deepcbc_uses_prebuilt_hdf5 = args.deepcbc_hdf5_dir is not None
    deepcbc_auto_skip_reason: str | None = None
    if args.skip_deepcbc:
        deepcbc_auto_skip_reason = "user passed --skip-deepcbc"
    elif deepcbc_uses_prebuilt_hdf5:
        logger.info(
            "Pre-built DeepCBC HDF5 tree supplied (%s); scoring from it directly "
            "regardless of OutputData/SCT coverage.",
            args.deepcbc_hdf5_dir,
        )
    elif cov_imp == 0 and cov_flow == 0:
        deepcbc_auto_skip_reason = (
            "both impedance (OutputData) and flow (SCT) extractions produced "
            "0 rows; DeepCBC has no raw inputs to score"
        )
    elif cov_imp == 0:
        deepcbc_auto_skip_reason = (
            "impedance extraction produced 0 rows (OutputData missing); "
            "DeepCBC requires OutputData timestamps"
        )
    elif cov_flow == 0:
        deepcbc_auto_skip_reason = (
            "flow extraction produced 0 rows (no SCT files matched); "
            "DeepCBC needs SCT-derived HDF5 inputs"
        )
    if deepcbc_auto_skip_reason and not args.skip_deepcbc:
        logger.warning("Skipping DeepCBC inference: %s.", deepcbc_auto_skip_reason)

    thresholds = load_thresholds(models_dir / "operating_thresholds.json")
    default_thresholds = {
        standard_model_path.stem.replace("_model", ""): 0.1112068051097239,
        hd_model_path.stem.replace("_model", ""): 0.101408128120783,
    }
    default_thresholds.update(thresholds)

    standard_key = standard_model_path.stem.replace("_model", "")
    hd_key = hd_model_path.stem.replace("_model", "")

    step_start = time.perf_counter()
    logger.info("Running predictions with standard model (%s)...", standard_key)
    pred_standard = run_model_predictions(
        merged_df, standard_model_path, float(default_thresholds[standard_key]), logger=logger
    )
    logger.info(
        "Finished standard model predictions in %.1fs",
        time.perf_counter() - step_start,
    )
    step_start = time.perf_counter()
    logger.info("Running predictions with HD model (%s)...", hd_key)
    pred_hd = run_model_predictions(
        pred_standard, hd_model_path, float(default_thresholds[hd_key]), logger=logger
    )
    logger.info("Finished HD model predictions in %.1fs", time.perf_counter() - step_start)

    step_start = time.perf_counter()
    logger.info(
        "Computing conventional screening predictions (HGB / MCV / MCH reference "
        "ranges; female anaemia low = %g g/L, male = %g g/L)...",
        args.anaemia_thresh_f,
        args.anaemia_thresh_m,
    )
    try:
        pred_hd = run_conventional_screening(
            pred_hd,
            hgb_low_female=args.anaemia_thresh_f,
            hgb_low_male=args.anaemia_thresh_m,
        )
        conventional_screening_available = True
        logger.info(
            "Finished conventional screening in %.1fs",
            time.perf_counter() - step_start,
        )
    except ValueError as err:
        conventional_screening_available = False
        logger.warning(
            "Skipping conventional screening: %s. "
            "Ensure the metadata CSV includes HGB_g_L (or HGB(g/dL)), MCV_fL, MCH_pg, "
            "and a sex column recognisable by the pipeline.",
            err,
        )

    final_df = pred_hd
    deepcbc_tag: str | None = None
    deepcbc_checkpoint_path: Path | None = None
    deepcbc_hdf5_dir: Path | None = None
    deepcbc_probe_bundle_path: Path | None = None
    deepcbc_latents_csv: Path | None = None
    if deepcbc_auto_skip_reason is None:
        from external_validation_package.feature_extract.deepcbc_hdf5 import build_deepcbc_hdf5
        from external_validation_package.inference.deepcbc import (
            MODEL_TAG as DEEPCBC_TAG,
            run_deepcbc_predictions,
        )
        checkpoint_path = deepcbc_dir / DEEPCBC_CHECKPOINT
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"DeepCBC checkpoint not found at {checkpoint_path}. "
                f"Pass --skip-deepcbc to bypass this stage or re-copy "
                f"the checkpoint into artifacts/deepcbc/."
            )
        probe_bundle_path = deepcbc_dir / DEEPCBC_PROBE_BUNDLE
        if not probe_bundle_path.exists():
            raise FileNotFoundError(
                f"DeepCBC probe bundle not found at {probe_bundle_path}. "
                f"Regenerate it with scripts/train_deepcbc_probe.py, or pass "
                f"--skip-deepcbc to bypass this stage."
            )

        if args.deepcbc_hdf5_dir is not None:
            hdf5_dir = Path(args.deepcbc_hdf5_dir)
            logger.info("Using pre-built DeepCBC HDF5 directory: %s", hdf5_dir)
        else:
            hdf5_dir = output_dir / "deepcbc_hdf5"
            channels = [c.strip() for c in args.deepcbc_channels.split(",") if c.strip()]
            step_start = time.perf_counter()
            logger.info(
                "Building DeepCBC HDF5 tree at %s (channels=%s)", hdf5_dir, channels,
            )
            build_deepcbc_hdf5(
                dataset_root=dataset_root,
                hdf5_out_dir=hdf5_dir,
                enabled_channels=channels,
                num_workers=args.num_workers,
                logger=logger,
                metadata_df=merged_df,
            )
            logger.info(
                "Finished HDF5 build in %.1fs", time.perf_counter() - step_start,
            )

        step_start = time.perf_counter()
        logger.info("Running DeepCBC inference on %s...", args.deepcbc_device)
        deepcbc_preds = run_deepcbc_predictions(
            metadata_df=merged_df,
            hdf5_dir=hdf5_dir,
            checkpoint_path=checkpoint_path,
            probe_bundle_path=probe_bundle_path,
            device=args.deepcbc_device,
            num_workers=args.num_workers,
            latents_out=output_dir / "latents_deepcbc.csv",
            logger=logger,
        )
        logger.info(
            "Finished DeepCBC inference in %.1fs", time.perf_counter() - step_start,
        )
        final_df = final_df.merge(deepcbc_preds, on="Sample No.", how="left")
        deepcbc_tag = DEEPCBC_TAG
        deepcbc_checkpoint_path = checkpoint_path
        deepcbc_hdf5_dir = hdf5_dir
        deepcbc_probe_bundle_path = probe_bundle_path
        deepcbc_latents_csv = output_dir / "latents_deepcbc.csv"

    # Mark which rows have a measured CBC (an XN_SAMPLE FBC record). XGBoost
    # scores every row — including metadata samples that never matched a CBC,
    # whose features are all NaN — so this authoritative marker lets the metrics
    # stage drop them instead of letting them dilute the reported numbers. It is
    # persisted in the combined CSV so debug_metrics reproduces the same gate.
    xn_sample_ids = (
        set(xn_sample_df["Sample No."].astype(str).unique())
        if "Sample No." in xn_sample_df.columns
        else set()
    )
    final_df["has_xn_sample"] = final_df["Sample No."].astype(str).isin(xn_sample_ids)

    # Restrict the prediction outputs to CBC-matched samples, then drop any
    # Sample No. that still appears more than once *entirely* (keep=False). A
    # duplicated Sample No. can arise when an upstream merge (e.g. the DeepCBC
    # inference join above) matches multiple rows to one sample; since such a
    # row cannot be attributed to a single blood draw, we discard every copy
    # rather than arbitrarily keeping one. Doing this here — before the imported
    # and local fine-tuning passes run — means every downstream stage (imported
    # scoring, local fine-tune cohort, metrics, saved CSV) sees only CBC-matched
    # rows with a unique Sample No. It also removes the duplicate index that
    # otherwise breaks the DeepCBC probe fine-tune's label reindex-by-Sample No.
    n_before_gate = len(final_df)
    final_df = final_df[final_df["has_xn_sample"]].copy()
    n_after_xn = len(final_df)
    dup_mask = final_df["Sample No."].astype(str).duplicated(keep=False)
    n_dup = int(dup_mask.sum())
    if n_dup:
        logger.warning(
            "Dropping %d row(s) sharing a duplicated Sample No. (keeping none of "
            "each duplicate set).",
            n_dup,
        )
    final_df = final_df.loc[~dup_mask].reset_index(drop=True)
    logger.info(
        "Restricted prediction outputs to CBC-matched samples: %d/%d rows had an "
        "XN_SAMPLE record; %d remain after removing duplicated Sample No.",
        n_after_xn, n_before_gate, len(final_df),
    )

    # --- Import externally fine-tuned XGBoost bundles (optional) ---
    # Score fine-tuned models produced at other sites over the full cohort, just
    # like the bundled models: each is a pickle (same shape as the bundled
    # artifacts) plus a JSON sidecar carrying its operating threshold. Their
    # y_pred_proba_<tag> columns flow into the combined CSV, every metrics pass
    # (auto-discovered by metrics._discover_model_tags) and the prediction scatter.
    imported_finetuned: list[dict] = []
    if args.finetuned_models_dir:
        from external_validation_package.inference.finetune import load_finetuned_bundles

        # Models fine-tuned at *other* sites are exported by the same
        # save_finetuned_bundle / save_probe_bundle helpers as this site's own
        # --finetune outputs, so they carry identical tags (e.g.
        # ``..._standard_FBC_alltimepoints_finetuned``, ``deepcbc_ferr15_finetuned``).
        # Namespacing every imported model under an ``imported_`` prefix keeps its
        # prediction columns from colliding with the locally fine-tuned model of
        # the same name — that collision previously surfaced as ambiguous
        # ``y_pred_proba_..._finetuned_x`` / ``_y`` columns from the merge.
        used_pred_tags: set[str] = set()

        def _unique_import_tag(raw_tag: str) -> str:
            base = f"imported_{raw_tag}"
            tag = base
            n = 2
            while tag in used_pred_tags:
                tag = f"{base}_{n}"
                n += 1
            used_pred_tags.add(tag)
            return tag

        bundles = load_finetuned_bundles(args.finetuned_models_dir, logger=logger)
        logger.info(
            "Scoring %d externally fine-tuned model(s) on the full cohort.",
            len(bundles),
        )
        for bundle in bundles:
            step_start = time.perf_counter()
            tag = _unique_import_tag(bundle["tag"])
            logger.info(
                "Running predictions with imported fine-tuned model '%s' as '%s' "
                "(threshold=%.6g)...",
                bundle["tag"], tag, bundle["threshold"],
            )
            final_df = run_model_predictions(
                final_df, bundle["model_path"], float(bundle["threshold"]),
                logger=logger, tag=tag,
            )
            logger.info(
                "Finished imported model %s in %.1fs",
                tag, time.perf_counter() - step_start,
            )
            imported_finetuned.append(
                {"tag": tag, "source_tag": bundle["tag"], "threshold": bundle["threshold"]}
            )

        # --- Import externally fine-tuned DeepCBC probe bundles (optional) ---
        # Probe bundles are dicts (scaler + clf + calibration), not XGB-shaped
        # models, so they are discovered separately by their sidecar 'kind'
        # marker and scored against the DeepCBC latents (extracted once, reused
        # across all probe bundles).
        from external_validation_package.inference.deepcbc_probe import (
            apply_probe,
            build_features,
            load_probe_bundle,
            load_probe_bundles,
        )

        probe_bundles = load_probe_bundles(args.finetuned_models_dir, logger=logger)
        if probe_bundles:
            latents_df = _resolve_deepcbc_latents(
                deepcbc_latents_csv,
                deepcbc_checkpoint_path,
                deepcbc_hdf5_dir,
                merged_df,
                device=args.deepcbc_device,
                num_workers=args.num_workers,
                logger=logger,
            )
            if latents_df is None or latents_df.empty:
                logger.warning(
                    "Cannot score %d imported DeepCBC probe bundle(s): no DeepCBC "
                    "latents available (DeepCBC stage skipped and no checkpoint/HDF5 "
                    "to extract from).",
                    len(probe_bundles),
                )
            else:
                logger.info(
                    "Scoring %d imported DeepCBC probe bundle(s) on the full cohort.",
                    len(probe_bundles),
                )
                for pb in probe_bundles:
                    tag = _unique_import_tag(pb["tag"])
                    bundle = load_probe_bundle(pb["bundle_path"])
                    X, sample_nos = build_features(
                        latents_df, merged_df, hgb_median=bundle.get("hgb_median")
                    )
                    proba, y_pred = apply_probe(X, bundle)
                    scored = pd.DataFrame({
                        "Sample No.": [str(s) for s in sample_nos],
                        f"y_pred_proba_{tag}": proba,
                        f"y_pred_{tag}": y_pred,
                        f"used_threshold_{tag}": pb["threshold"],
                    }).drop_duplicates(subset="Sample No.", keep="last")
                    final_df = final_df.merge(scored, on="Sample No.", how="left")
                    imported_finetuned.append(
                        {"tag": tag, "source_tag": pb["tag"], "threshold": pb["threshold"]}
                    )

    # Fine-tuning (when enabled) runs ahead of the metrics + plots passes so the
    # site-adapted models flow through exactly the same pipeline as the
    # inference-only models. metrics_by / metrics_passes are initialised here
    # (before the metrics section) because the fine-tuning pass records into them,
    # and the local_finetuned_* lists carry the adapted models into the metrics,
    # prediction-scatter and SHAP waterfall passes.
    metrics_by = [c.strip() for c in (args.metrics_by or "").split(",") if c.strip()]
    metrics_passes: dict[str, dict] = {}
    local_finetuned_tags: list[str] = []
    local_finetuned_xgb_models: list[tuple[str, Path]] = []
    # Full-cohort Platt calibration + operating threshold per model, fit on the
    # ENTIRE local labelled cohort for transport to a separate site (populated by
    # the --finetune pass below; see finetune.calibrate_on_full_cohort).
    transfer_calibration: dict[str, dict] = {}
    transfer_calibration_path: str | None = None

    # --- Fine-tune the bundled XGBoost models on this site (optional) ---
    # Warm-start continued boosting adapts each INTERVAL model to the site: fit
    # the pure XGBoost on a 90% train split, sigmoid-recalibrate on the 10% val
    # split, and pick the operating threshold on the val split. The adapted models
    # are exported (pickle + JSON sidecar) for testing on further sites, and
    # val-split metrics are reported here (held out of fitting -> no leakage).
    finetuning_summary: dict | None = None
    if args.finetune and not (
        "FERR" in final_df.columns and final_df["FERR"].notna().any()
    ):
        logger.warning(
            "Skipping fine-tuning (--finetune): no ferritin label (FERR) in "
            "metadata. Fine-tuning is supervised and needs FERR."
        )
    elif args.finetune:
        from external_validation_package.inference.finetune_sweep import (
            run_finetune_pipeline,
        )

        finetune_output_dir = (
            Path(args.finetune_output_dir)
            if args.finetune_output_dir
            else output_dir / "finetuned_models"
        )
        # Supervised fine-tuning uses only labelled samples with a measured CBC.
        cohort = final_df[
            final_df["has_xn_sample"] & final_df["FERR"].notna()
        ].copy()
        y_cohort = (cohort["FERR"] < args.ferritin_threshold).astype(int)
        step_start = time.perf_counter()
        if y_cohort.nunique() < 2 or len(cohort) < 10:
            logger.warning(
                "Skipping fine-tuning: labelled CBC-matched cohort too small or "
                "single-class (%d samples, %d positives).",
                len(cohort), int(y_cohort.sum()),
            )
        else:
            # DeepCBC latent-probe fine-tuning rides along when the DeepCBC stage
            # produced a base probe bundle; latents are resolved once (encoder is
            # not re-run) via the same helper the inference stage used.
            deepcbc_ctx = None
            if deepcbc_probe_bundle_path is not None:
                deepcbc_ctx = {
                    "tag": deepcbc_tag,
                    "probe_bundle_path": deepcbc_probe_bundle_path,
                    "resolve_latents_fn": lambda frame: _resolve_deepcbc_latents(
                        deepcbc_latents_csv,
                        deepcbc_checkpoint_path,
                        deepcbc_hdf5_dir,
                        frame,
                        device=args.deepcbc_device,
                        num_workers=args.num_workers,
                        logger=logger,
                    ),
                }
            else:
                logger.warning(
                    "Local DeepCBC probe fine-tuning skipped (no base probe "
                    "bundle: %s); the two XGBoost models are still swept.",
                    deepcbc_auto_skip_reason or "deepcbc stage did not run",
                )
            ft_result = run_finetune_pipeline(
                cohort,
                final_df,
                ferritin_threshold=args.ferritin_threshold,
                xgb_models=[
                    (standard_key, standard_model_path),
                    (hd_key, hd_model_path),
                ],
                output_dir=output_dir,
                finetune_output_dir=finetune_output_dir,
                test_frac=args.finetune_test_frac,
                val_frac=args.finetune_val_frac,
                train_sizes=args.finetune_train_sizes,
                sweep_seeds=args.finetune_sweep_seeds,
                base_seed=args.finetune_seed,
                group_col_override=args.finetune_group_col,
                extra_estimators=args.finetune_extra_estimators,
                learning_rate=args.finetune_learning_rate,
                early_stopping_rounds=args.finetune_early_stopping_rounds,
                eval_metric=args.finetune_eval_metric,
                metrics_by=metrics_by,
                deepcbc=deepcbc_ctx,
                logger=logger,
            )
            final_df = ft_result["final_df"]
            finetuning_summary = ft_result["finetuning_summary"]
            local_finetuned_tags.extend(ft_result["local_finetuned_tags"])
            local_finetuned_xgb_models.extend(
                ft_result["local_finetuned_xgb_models"]
            )
            transfer_calibration = ft_result["transfer_calibration"]
            transfer_calibration_path = ft_result["transfer_calibration_path"]
            if ft_result["metrics_pass"] is not None:
                metrics_passes["finetuned_test"] = ft_result["metrics_pass"]
        logger.info(
            "Finished fine-tuning in %.1fs", time.perf_counter() - step_start,
        )

    step_start = time.perf_counter()
    logger.info("Saving prediction outputs to %s", output_dir)
    save_outputs(
        final_df,
        output_dir,
        standard_key,
        hd_key,
        deepcbc_tag=deepcbc_tag,
        include_conventional_screening=conventional_screening_available,
    )
    logger.info("Finished saving outputs in %.1fs", time.perf_counter() - step_start)

    # --- End-of-run performance metrics (optional, label-dependent) ---
    # Computed only when the metadata supplied a ferritin label (FERR). Inference
    # is run once; the predictions + probabilities feed several metrics passes:
    #   * primary       full cohort, FERR < --ferritin-threshold (default 15)
    #   * NAID          non-anaemic sub-cohort only (HGB at/above the sex-specific
    #                   anaemia threshold), same ferritin cut-off
    #   * ferr30        full + NAID repeated at --secondary-ferritin-threshold
    #                   (default 30), for debugging/comparison
    #   * confident     per-model, restricted to each model's most confident
    #                   predictions (lowest/highest --confidence-quantile tails)
    # When --metrics-by names categorical metadata columns (e.g. timepoint),
    # each stratified pass is additionally broken down per category.
    from external_validation_package.inference.metrics import (
        compute_confident_metrics,
        compute_stratified_metrics,
        format_metrics_table,
    )
    # metrics_by and metrics_passes were initialised earlier (before the
    # fine-tuning pass, which records into metrics_passes); only metrics_summary
    # is introduced here.
    metrics_summary: dict | None = None

    def _count_cohort(subset: pd.DataFrame, threshold: float) -> tuple[int, int]:
        """Labelled + positive counts over the gated (CBC-matched) cohort."""
        scored = subset[subset["has_xn_sample"]] if "has_xn_sample" in subset.columns else subset
        n_labelled = int(scored["FERR"].notna().sum())
        n_pos = int((scored["FERR"] < threshold).sum())
        return n_labelled, n_pos

    def _emit_metrics_pass(
        key: str, label: str, subset: pd.DataFrame, threshold: float, csv_name: str
    ) -> None:
        """Run one stratified metrics pass: compute, save, print, record summary."""
        if not ("FERR" in subset.columns and subset["FERR"].notna().any()):
            logger.info("Metrics [%s]: no labelled samples in subset; skipping.", label)
            return
        pass_t0 = time.perf_counter()
        logger.info(
            "Computing metrics [%s] (label: FERR < %g)%s...",
            label, threshold,
            f", stratified by {metrics_by}" if metrics_by else "",
        )
        metrics_df = compute_stratified_metrics(subset, threshold, by=metrics_by)
        if metrics_df.empty:
            logger.info("Metrics [%s]: no scored models with labelled samples; skipping.", label)
            return
        metrics_path = output_dir / csv_name
        metrics_df.to_csv(metrics_path, index=False)
        n_labelled, n_pos = _count_cohort(subset, threshold)
        logger.info(
            "Metrics [%s]: %d labelled CBC-matched samples, %d positives. "
            "Wrote %s in %.1fs",
            label, n_labelled, n_pos, metrics_path, time.perf_counter() - pass_t0,
        )
        print(f"\n--- Performance metrics [{label}] (FERR < {threshold:g}) ---")
        print(format_metrics_table(metrics_df))
        print()
        metrics_passes[key] = {
            "label": label,
            "ferritin_threshold": threshold,
            "labelled_samples": n_labelled,
            "positives": n_pos,
            "stratified_by": metrics_by,
            "metrics_csv": str(metrics_path.resolve()),
        }

    if "FERR" in final_df.columns and final_df["FERR"].notna().any():
        # 1. Primary pass (full cohort, primary ferritin threshold).
        _emit_metrics_pass(
            "primary",
            f"full cohort, FERR<{args.ferritin_threshold:g}",
            final_df,
            args.ferritin_threshold,
            "metrics.csv",
        )
        metrics_summary = metrics_passes.get("primary")

        # 2. NAID pass: restrict to the non-anaemic sub-cohort (HGB at/above the
        #    sex-specific anaemia threshold). Needs HGB + sex; skip cleanly otherwise.
        naid_df: pd.DataFrame | None = None
        if {"HGB_g_L", "subject_gender"}.issubset(final_df.columns):
            naid_mask = non_anaemic_mask(
                final_df,
                hgb_low_female=args.anaemia_thresh_f,
                hgb_low_male=args.anaemia_thresh_m,
            )
            naid_df = final_df[naid_mask]
            logger.info(
                "NAID sub-cohort: %d/%d samples non-anaemic "
                "(female HGB>=%g, male HGB>=%g g/L).",
                int(naid_mask.sum()), len(final_df),
                args.anaemia_thresh_f, args.anaemia_thresh_m,
            )
            _emit_metrics_pass(
                "naid",
                f"NAID (non-anaemic), FERR<{args.ferritin_threshold:g}",
                naid_df,
                args.ferritin_threshold,
                "metrics_naid.csv",
            )
        else:
            logger.info(
                "Skipping NAID metrics pass: HGB_g_L / subject_gender not "
                "available to define the non-anaemic sub-cohort."
            )

        # 3. Secondary ferritin threshold (default 30): full + NAID repeats.
        sec_thr = args.secondary_ferritin_threshold
        if sec_thr and sec_thr > 0:
            _emit_metrics_pass(
                "ferr_secondary",
                f"full cohort, FERR<{sec_thr:g}",
                final_df,
                sec_thr,
                "metrics_ferr30.csv",
            )
            if naid_df is not None:
                _emit_metrics_pass(
                    "naid_ferr_secondary",
                    f"NAID (non-anaemic), FERR<{sec_thr:g}",
                    naid_df,
                    sec_thr,
                    "metrics_naid_ferr30.csv",
                )

        # 4. Confident-predictions pass: per-model most-sure deciles.
        cq = args.confidence_quantile
        if cq and cq > 0:
            pass_t0 = time.perf_counter()
            logger.info(
                "Computing confident-predictions metrics (lowest/highest %.0f%% "
                "of each model's probability, FERR<%g)...",
                100 * cq, args.ferritin_threshold,
            )
            conf_df = compute_confident_metrics(
                final_df, args.ferritin_threshold, quantile=cq
            )
            if not conf_df.empty:
                conf_path = output_dir / "metrics_confident.csv"
                conf_df.to_csv(conf_path, index=False)
                logger.info(
                    "Confident metrics: wrote %s in %.1fs",
                    conf_path, time.perf_counter() - pass_t0,
                )
                print(
                    f"\n--- Confident-predictions metrics "
                    f"(per-model lowest/highest {100 * cq:.0f}%, "
                    f"FERR < {args.ferritin_threshold:g}) ---"
                )
                print(format_metrics_table(conf_df))
                print()
                metrics_passes["confident"] = {
                    "label": f"confident tails (q={cq})",
                    "ferritin_threshold": args.ferritin_threshold,
                    "confidence_quantile": cq,
                    "metrics_csv": str(conf_path.resolve()),
                }
            else:
                logger.info("Confident metrics: no probabilistic models scored; skipping.")
    else:
        logger.info(
            "No ferritin label (FERR) in metadata; skipping performance metrics. "
            "Provide a FERR column to enable end-of-run metrics."
        )

    # XGBoost models eligible for the model-introspection passes below: the
    # bundled EHR-CBC + HD-CBC models, plus any XGBoost models fine-tuned on this
    # site (their val-split predictions live in final_df). The fine-tuned DeepCBC
    # probe is excluded -- it is not XGB-shaped, so it has no booster for
    # shap.TreeExplainer / trees_to_dataframe.
    xgb_diag_models = [
        (standard_key, standard_model_path),
        (hd_key, hd_model_path),
        *local_finetuned_xgb_models,
    ]

    # --- SHAP waterfall plots for the XGBoost models (debugging, optional) ---
    # Both tabular models are XGBoost under a sigmoid calibration wrapper, so the
    # raw booster is recoverable from the bundled pickle and shap.TreeExplainer
    # needs no background data. Render waterfall plots (named features + values)
    # for a balanced sample of correct and wrong predictions per model into
    # waterfall_plots/<model>/. Needs a ferritin label to define correct vs wrong.
    waterfall_plots_summary: dict[str, dict] | None = None
    if args.skip_waterfall_plots:
        logger.info("Skipping SHAP waterfall-plot pass (--skip-waterfall-plots).")
    elif "FERR" in final_df.columns and final_df["FERR"].notna().any():
        from external_validation_package.inference.shap_waterfall import (
            generate_waterfall_plots,
        )

        step_start = time.perf_counter()
        waterfall_plots_summary = {}
        waterfall_models = xgb_diag_models
        logger.info(
            "Rendering SHAP waterfall plots for %d XGBoost model(s) "
            "(%d per confusion cell, FERR<%g)...",
            len(waterfall_models), args.waterfall_plots_per_group,
            args.ferritin_threshold,
        )
        for wf_tag, wf_model_path in waterfall_models:
            try:
                wf_result = generate_waterfall_plots(
                    final_df,
                    wf_model_path,
                    output_dir,
                    model_tag=wf_tag,
                    ferritin_threshold=args.ferritin_threshold,
                    n_per_group=args.waterfall_plots_per_group,
                    max_display=args.waterfall_max_display,
                    logger=logger,
                )
            except Exception as exc:  # debugging aid must never fail the run
                logger.warning(
                    "Waterfall plots [%s]: pass failed (%s); continuing.", wf_tag, exc
                )
                wf_result = None
            if wf_result is not None:
                waterfall_plots_summary[wf_tag] = wf_result
        logger.info(
            "Finished SHAP waterfall plots in %.1fs",
            time.perf_counter() - step_start,
        )
        if not waterfall_plots_summary:
            waterfall_plots_summary = None
    else:
        logger.info(
            "No ferritin label (FERR) in metadata; skipping SHAP waterfall plots."
        )

    # --- Global SHAP summary for the XGBoost models (debugging, optional) ---
    # Cohort-wide counterpart of the per-sample waterfalls: a beeswarm, a
    # mean|SHAP| bar and per-feature dependence plots into shap_summary/<model>/.
    # Needs no labels (tree_path_dependent), only CBC-matched feature rows.
    shap_summary_results: dict[str, dict] | None = None
    if args.skip_shap_summary:
        logger.info("Skipping global SHAP summary pass (--skip-shap-summary).")
    else:
        from external_validation_package.inference.shap_summary import (
            generate_shap_summary,
        )

        step_start = time.perf_counter()
        shap_summary_results = {}
        logger.info(
            "Rendering global SHAP summaries for %d XGBoost model(s)...",
            len(xgb_diag_models),
        )
        for ss_tag, ss_model_path in xgb_diag_models:
            try:
                ss_result = generate_shap_summary(
                    final_df,
                    ss_model_path,
                    output_dir,
                    model_tag=ss_tag,
                    top_features=args.diag_top_features,
                    logger=logger,
                )
            except Exception as exc:  # debugging aid must never fail the run
                logger.warning(
                    "SHAP summary [%s]: pass failed (%s); continuing.", ss_tag, exc
                )
                ss_result = None
            if ss_result is not None:
                shap_summary_results[ss_tag] = ss_result
        logger.info(
            "Finished global SHAP summaries in %.1fs",
            time.perf_counter() - step_start,
        )
        if not shap_summary_results:
            shap_summary_results = None

    # --- XGBoost split-threshold inspection (debugging, optional) ---
    # Purely model-intrinsic (needs no data): aggregate the split points each
    # tabular model learned, gain/cover-weighted, into tree_splits/.
    tree_structure_results: dict[str, dict] | None = None
    if args.skip_tree_structure:
        logger.info("Skipping tree-structure pass (--skip-tree-structure).")
    else:
        from external_validation_package.inference.tree_structure import (
            generate_tree_split_summary,
        )

        step_start = time.perf_counter()
        tree_structure_results = {}
        logger.info(
            "Inspecting tree split thresholds for %d XGBoost model(s)...",
            len(xgb_diag_models),
        )
        for ts_tag, ts_model_path in xgb_diag_models:
            try:
                ts_result = generate_tree_split_summary(
                    ts_model_path,
                    output_dir,
                    model_tag=ts_tag,
                    top_features=args.diag_top_features,
                    logger=logger,
                )
            except Exception as exc:  # debugging aid must never fail the run
                logger.warning(
                    "Tree splits [%s]: pass failed (%s); continuing.", ts_tag, exc
                )
                ts_result = None
            if ts_result is not None:
                tree_structure_results[ts_tag] = ts_result
        logger.info(
            "Finished tree-structure inspection in %.1fs",
            time.perf_counter() - step_start,
        )
        if not tree_structure_results:
            tree_structure_results = None

    # --- Calibration + permutation importance (debugging, optional) ---
    # Evaluates the deployed *calibrated* pipeline against this site's ferritin
    # labels: reliability curve, Brier, calibration slope/intercept (overall and
    # per sex / --metrics-by subgroup) and permutation importance, into
    # calibration/. Needs a ferritin label.
    calibration_results: dict[str, dict] | None = None
    if args.skip_calibration:
        logger.info("Skipping calibration pass (--skip-calibration).")
    elif "FERR" in final_df.columns and final_df["FERR"].notna().any():
        from external_validation_package.inference.calibration_diag import (
            generate_calibration_and_importance,
        )

        step_start = time.perf_counter()
        calibration_results = {}
        # Sex is the primary clinical subgroup; add any --metrics-by columns.
        calib_subgroups = [
            c for c in ["subject_gender", *metrics_by] if c in final_df.columns
        ]
        logger.info(
            "Computing calibration + permutation importance for %d XGBoost "
            "model(s) (FERR<%g, subgroups=%s)...",
            len(xgb_diag_models), args.ferritin_threshold, calib_subgroups or "none",
        )
        for cal_tag, cal_model_path in xgb_diag_models:
            try:
                cal_result = generate_calibration_and_importance(
                    final_df,
                    cal_model_path,
                    output_dir,
                    model_tag=cal_tag,
                    ferritin_threshold=args.ferritin_threshold,
                    subgroup_cols=calib_subgroups,
                    n_repeats=args.calibration_perm_repeats,
                    logger=logger,
                )
            except Exception as exc:  # debugging aid must never fail the run
                logger.warning(
                    "Calibration [%s]: pass failed (%s); continuing.", cal_tag, exc
                )
                cal_result = None
            if cal_result is not None:
                calibration_results[cal_tag] = cal_result
        logger.info(
            "Finished calibration + permutation importance in %.1fs",
            time.perf_counter() - step_start,
        )
        if not calibration_results:
            calibration_results = None
    else:
        logger.info(
            "No ferritin label (FERR) in metadata; skipping calibration pass."
        )

    # --- Haemoglobin-ferritin relationship + Hill-model R90 (optional) ---
    # Characterises cohort iron status via Hb~ferritin plots and a Hill fit,
    # reporting R90 (ferritin at 90% of the Hb plateau). Always split by sex and
    # additionally per --metrics-by category. Needs FERR and HGB_g_L.
    hb_ferritin_summary: dict | None = None
    if args.skip_hb_ferritin:
        logger.info("Skipping Hb-ferritin metric (--skip-hb-ferritin).")
    elif "FERR" in final_df.columns and final_df["FERR"].notna().any():
        from external_validation_package.inference.hb_ferritin import (
            generate_hb_ferritin_analysis,
        )

        step_start = time.perf_counter()
        logger.info(
            "Computing Hb-ferritin relationship + Hill R90 (by sex%s)...",
            f" x {metrics_by}" if metrics_by else "",
        )
        hb_ferritin_summary = generate_hb_ferritin_analysis(
            final_df,
            output_dir,
            by=metrics_by,
            n_bootstrap=args.hb_ferritin_bootstrap,
            logger=logger,
        )
        if hb_ferritin_summary is not None:
            from external_validation_package.inference.hb_ferritin import (
                format_r90_table,
            )

            r90_df = pd.DataFrame(hb_ferritin_summary["rows"])
            logger.info(
                "Hb-ferritin: fitted %d subset(s), wrote %s in %.1fs",
                hb_ferritin_summary["n_subsets"],
                hb_ferritin_summary["r90_csv"],
                time.perf_counter() - step_start,
            )
            print("\n--- Hb-ferritin Hill fit (R90, ug/L) ---")
            print(format_r90_table(r90_df))
            print()
            # Drop the verbose per-row payload from the JSON summary.
            hb_ferritin_summary = {
                k: v for k, v in hb_ferritin_summary.items() if k != "rows"
            }
    else:
        logger.info(
            "No ferritin label (FERR) in metadata; skipping Hb-ferritin metric."
        )

    # --- Per-model predicted-class Hb-ferritin scatter (optional) ---
    # A model-free companion to the Hill plot: for each scored model and sex,
    # plot Hb~ferritin with points coloured by the model's binary prediction
    # (grey = predicted non-ID, red = predicted ID) and reference lines at the
    # ferritin cut-off and the (operational, sex-specific) anaemia threshold, so
    # the decision boundaries the models exploit are legible at a glance.
    prediction_scatter_summary: dict | None = None
    if args.skip_prediction_scatter:
        logger.info("Skipping prediction scatter (--skip-prediction-scatter).")
    elif {"FERR", "HGB_g_L"}.issubset(final_df.columns) and (
        pd.to_numeric(final_df["FERR"], errors="coerce").notna().any()
    ):
        from external_validation_package.inference.hb_ferritin import (
            generate_prediction_scatter,
        )

        scatter_models = [(standard_key, "EHR-CBC"), (hd_key, "HD-CBC")]
        if deepcbc_tag:
            scatter_models.append((deepcbc_tag, "DeepCBC"))
        for ft_tag in local_finetuned_tags:
            scatter_models.append((ft_tag, f"Fine-tuned locally ({ft_tag})"))
        for imp in imported_finetuned:
            scatter_models.append((imp["tag"], f"Imported fine-tuned ({imp['tag']})"))
        if conventional_screening_available:
            scatter_models.append((CONVENTIONAL_SCREENING_TAG, "Conventional screening"))

        step_start = time.perf_counter()
        logger.info(
            "Rendering predicted-class Hb-ferritin scatter for %d model(s) "
            "(by sex; ferritin line at %g, anaemia F=%g / M=%g g/L)...",
            len(scatter_models), args.ferritin_threshold,
            args.anaemia_thresh_f, args.anaemia_thresh_m,
        )
        try:
            prediction_scatter_summary = generate_prediction_scatter(
                final_df,
                output_dir,
                models=scatter_models,
                anaemia_thresh_female=args.anaemia_thresh_f,
                anaemia_thresh_male=args.anaemia_thresh_m,
                ferritin_threshold=args.ferritin_threshold,
                logger=logger,
            )
        except Exception as exc:  # plotting aid must never fail the run
            logger.warning("Prediction scatter pass failed (%s); continuing.", exc)
            prediction_scatter_summary = None
        logger.info(
            "Finished prediction scatter in %.1fs", time.perf_counter() - step_start,
        )
    else:
        logger.info(
            "No FERR/HGB_g_L in metadata; skipping predicted-class Hb-ferritin scatter."
        )

    summary = {
        "n_rows": int(len(final_df)),
        "standard_model": standard_key,
        "hd_model": hd_key,
        "impedance_source": impedance_source,
        "deepcbc_model": deepcbc_tag,
        "deepcbc_skip_reason": deepcbc_auto_skip_reason,
        "conventional_screening": conventional_screening_available,
        "cbc_eligibility_filter": cbc_filter_summary,
        "coverage": {
            "metadata_samples": int(n_total),
            "xn_sample": int(cov_xn),
            "impedance": int(cov_imp),
            "flow": int(cov_flow),
        },
        "anaemia_thresholds_g_L": {
            "female": args.anaemia_thresh_f,
            "male": args.anaemia_thresh_m,
        },
        "metrics": metrics_summary,
        "metrics_passes": metrics_passes,
        "waterfall_plots": waterfall_plots_summary,
        "shap_summary": shap_summary_results,
        "tree_structure": tree_structure_results,
        "calibration": calibration_results,
        "hb_ferritin": hb_ferritin_summary,
        "prediction_scatter": prediction_scatter_summary,
        "finetuning": finetuning_summary,
        "transfer_calibration": transfer_calibration or None,
        "transfer_calibration_json": transfer_calibration_path,
        "finetuned_models_imported": imported_finetuned,
        "output_dir": str(output_dir.resolve()),
        "log_file": str(log_file.resolve()) if log_file is not None else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Validation completed in %.1fs", time.perf_counter() - t0)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

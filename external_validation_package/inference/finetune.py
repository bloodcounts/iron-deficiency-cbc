"""Supervised fine-tuning of the bundled XGBoost models on a site's own data.

The two tabular models shipped with the package
(``CalibratedClassifierCV(FrozenEstimator(XGBClassifier), method="sigmoid")``)
were trained on INTERVAL, a blood-donor cohort. On an external hospital cohort
performance is expected to drop because of domain shift. This module adapts a
bundled model to a site by **continued boosting (warm-start)**: it appends a
handful of new trees on top of the existing INTERVAL booster using the site's
labelled data, then re-derives the calibration and the operating threshold.

The methodology mirrors the upstream training path
(``irondeficiency/training/model_pipeline.py::train_and_calibrate``): fit the
pure XGBoost on the train split with balanced sample weights, sigmoid-recalibrate
on the validation split, and pick the operating threshold on the validation split
via the ROC "closest to (0, 1)" rule. The validation package ships standalone, so
the small pieces of that recipe are reproduced here rather than imported from the
main ``irondeficiency`` package.

The fine-tuned model is persisted as a pickle with exactly the same shape as the
bundled artifacts (plus a JSON sidecar carrying the operating threshold and
provenance), so an exported bundle can be fed straight back into
:func:`external_validation_package.inference.predict.run_model_predictions` on a
*further* site via ``--finetuned-models-dir``.
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

from external_validation_package.feature_extract.merge_features import (
    align_to_model_features,
)
from external_validation_package.inference.predict import unwrap_xgb

_logger = logging.getLogger(__name__)

# Mirror the upstream calibration parallelism (model_pipeline.CALIBRATION_N_JOBS).
CALIBRATION_N_JOBS = 5


def find_best_sensspec_threshold(
    y_true: np.ndarray, y_pred_probas: np.ndarray, logger: logging.Logger | None = None
) -> float:
    """Threshold closest to the (0, 1) corner in ROC space.

    Reproduces ``irondeficiency.ml_model_evaluation.find_best_sensspec_threshold``:
    the operating point minimising ``(1 - tpr)**2 + fpr**2`` over the ROC curve.

    Parameters
    ----------
    y_true
        Binary ground-truth labels.
    y_pred_probas
        Predicted positive-class probabilities.
    logger
        Optional logger for the degenerate single-class warning.

    Returns
    -------
    float
        The selected probability threshold. Falls back to ``0.5`` when the
        validation labels contain a single class (ROC is undefined).
    """
    log = logger or _logger
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        log.warning(
            "Validation split has a single class; cannot fit a sens/spec "
            "threshold. Falling back to 0.5."
        )
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_probas)
    square_distance = (1 - tpr) ** 2 + fpr**2
    return float(thresholds[int(np.argmin(square_distance))])


# Column names recognised as the person/grouping key for grouped splits, so a
# person's repeat measurements never straddle two splits (which would let the
# model learn the person rather than the blood signal).
GROUP_COL_ALIASES = ("person_id", "PERSON_ID", "Person_ID", "personid", "PersonID")


def resolve_group_col(
    df: pd.DataFrame,
    override: str | None = None,
    logger: logging.Logger | None = None,
) -> str | None:
    """Resolve the column to group splits on (or ``None`` for a row-level split).

    Returns ``override`` when supplied and present; otherwise the first of
    :data:`GROUP_COL_ALIASES` found in ``df``; otherwise ``None`` -- the caller
    then falls back to a row-level (``Sample No.``) split.
    """
    log = logger or _logger
    if override:
        if override in df.columns:
            return override
        log.warning(
            "Requested group column %r not found in metadata; falling back to a "
            "row-level (Sample No.) split.",
            override,
        )
        return None
    for cand in GROUP_COL_ALIASES:
        if cand in df.columns:
            return cand
    return None


def _stratified_pair(ids: np.ndarray, strata: np.ndarray | None, frac: float, seed: int):
    """``train_test_split`` returning ``(remainder, held_out)``; stratify best-effort."""
    if strata is not None:
        try:
            return train_test_split(
                ids, test_size=frac, random_state=seed, stratify=strata
            )
        except ValueError:
            pass  # too few in a class to stratify; fall through to a plain split
    return train_test_split(ids, test_size=frac, random_state=seed)


def three_way_split(
    cohort: pd.DataFrame,
    y,
    *,
    test_frac: float = 0.1,
    val_frac: float = 0.1,
    seed: int = 42,
    group_col: str | None = None,
    logger: logging.Logger | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nested three-way split into ``(test_df, val_df, pool_df)``.

    ``test`` and ``val`` depend only on ``seed`` (never on a training-size arg), so
    they are identical across every sweep experiment -- the core comparability
    requirement. ``val`` is sized to be ``val_frac`` of the *whole* cohort
    (``test_size = val_frac / (1 - test_frac)`` on the post-test remainder).

    When ``group_col`` is set, every row of a person lands in a single split (no
    person-level leakage); each person is stratified by whether the majority of
    their samples are positive (handles mixed labels across timepoints). Without
    ``group_col`` a plain stratified row split is used. Fractions are by persons in
    the grouped case, so realized row counts are approximate.

    Slices preserve the ``cohort`` index.
    """
    log = logger or _logger
    y = pd.Series(np.asarray(y).astype(int), index=cohort.index)
    val_frac_adj = val_frac / (1.0 - test_frac)

    if group_col and group_col in cohort.columns:
        persons = cohort[group_col].astype(str)
        person_stratum = (y.groupby(persons).mean() >= 0.5).astype(int)
        person_ids = person_stratum.index.to_numpy()
        rem_ids, test_ids = _stratified_pair(
            person_ids, person_stratum.to_numpy(), test_frac, seed
        )
        pool_ids, val_ids = _stratified_pair(
            rem_ids, person_stratum.loc[rem_ids].to_numpy(), val_frac_adj, seed
        )
        test_df = cohort[persons.isin(set(test_ids))]
        val_df = cohort[persons.isin(set(val_ids))]
        pool_df = cohort[persons.isin(set(pool_ids))]
        log.info(
            "Grouped three-way split on %r: test=%d rows/%d persons, "
            "val=%d/%d, pool=%d/%d.",
            group_col, len(test_df), len(test_ids), len(val_df), len(val_ids),
            len(pool_df), len(pool_ids),
        )
        return test_df, val_df, pool_df

    idx = cohort.index.to_numpy()
    rem_idx, test_idx = _stratified_pair(idx, y.loc[idx].to_numpy(), test_frac, seed)
    pool_idx, val_idx = _stratified_pair(
        rem_idx, y.loc[rem_idx].to_numpy(), val_frac_adj, seed
    )
    log.info(
        "Row-level three-way split (no group column): test=%d, val=%d, pool=%d rows.",
        len(test_idx), len(val_idx), len(pool_idx),
    )
    return cohort.loc[test_idx], cohort.loc[val_idx], cohort.loc[pool_idx]


def stratified_nested_order(
    pool: pd.DataFrame,
    y_pool,
    *,
    seed: int = 42,
    group_col: str | None = None,
) -> list[np.ndarray]:
    """Order the train pool into nested, prevalence-stable *units*.

    Each returned unit is an array of ``pool`` index labels: one person's rows when
    ``group_col`` is set, else a single row. Units are ordered so that the first
    ``k`` units are contained in the first ``k+1`` (a subsample of size ``k`` is a
    strict subset of size ``k+1`` -> comparable across training sizes) while every
    prefix preserves the pool prevalence. Each class is spread uniformly by ranking
    its (seed-shuffled) members on a fractional position and merging the classes on
    that rank.
    """
    y_pool = pd.Series(np.asarray(y_pool).astype(int), index=pool.index)
    rng = np.random.default_rng(seed)

    if group_col and group_col in pool.columns:
        persons = pool[group_col].astype(str)
        units = [g.index.to_numpy() for _, g in pool.groupby(persons, sort=False)]
        labels = np.array([int(y_pool.loc[u].mean() >= 0.5) for u in units])
    else:
        units = [np.array([ix]) for ix in pool.index.to_numpy()]
        labels = y_pool.to_numpy()

    order_keys = np.empty(len(units), dtype=float)
    for cls in (0, 1):
        cls_pos = np.where(labels == cls)[0]
        if len(cls_pos) == 0:
            continue
        # Random within-class order, spread uniformly across (0, 1) so every
        # prefix keeps ~the class prevalence.
        order_keys[cls_pos] = (rng.permutation(len(cls_pos)) + 0.5) / len(cls_pos)
    order = np.argsort(order_keys, kind="stable")
    return [units[i] for i in order]


def _count_total_trees(xgb_clf: XGBClassifier) -> int:
    """Number of boosted trees in a fitted XGBoost classifier."""
    try:
        return len(xgb_clf.get_booster().get_dump())
    except Exception:  # pragma: no cover - diagnostic only
        return -1


def finetune_xgb_model(
    base_model,
    feature_names: list[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ferritin_threshold: float,
    *,
    n_extra_estimators: int = 50,
    learning_rate: float = 0.01,
    seed: int = 42,
    n_jobs: int | None = None,
    early_stopping_rounds: int | None = None,
    eval_metric: str = "aucpr",
    logger: logging.Logger | None = None,
) -> tuple[CalibratedClassifierCV, float, dict]:
    """Warm-start fine-tune a bundled XGBoost model on a site's labelled data.

    Parameters
    ----------
    base_model
        The bundled, fitted estimator (a ``CalibratedClassifierCV`` wrapping a
        ``FrozenEstimator(XGBClassifier)``).
    feature_names
        Ordered feature list the model expects (from ``feature_names_in_``).
    train_df, val_df
        Site sub-cohorts. Each must carry the model's feature columns (missing
        ones are NaN-filled by :func:`align_to_model_features`) plus a ``FERR``
        ferritin label.
    ferritin_threshold
        Cut-off defining a positive (iron-deficient) sample: ``FERR < threshold``.
    n_extra_estimators
        Number of additional boosting rounds appended on top of the base booster.
    learning_rate
        Learning rate for the appended rounds (gentle adaptation).
    seed
        Random seed for the new estimator.
    n_jobs
        Parallelism for :class:`~sklearn.calibration.CalibratedClassifierCV`.
        ``None`` uses :data:`CALIBRATION_N_JOBS`.
    early_stopping_rounds
        When set (>0), stop appending trees once the validation ``eval_metric`` has
        not improved for this many rounds; ``n_extra_estimators`` becomes the cap.
        ``None`` (default) keeps the legacy behaviour of appending exactly
        ``n_extra_estimators`` trees with no eval set.
    eval_metric
        Validation metric monitored for early stopping (default ``"aucpr"``). Only
        used when ``early_stopping_rounds`` is set.
    logger
        Optional logger.

    Returns
    -------
    tuple
        ``(calibrated_model, threshold, stats)`` -- the recalibrated estimator
        (same shape as the bundled models), the val-selected operating threshold,
        and a stats dict (split sizes, positives, tree counts).
    """
    log = logger or _logger

    base_xgb = unwrap_xgb(base_model)
    base_booster = base_xgb.get_booster()
    n_base_trees = _count_total_trees(base_xgb)

    use_early_stopping = bool(early_stopping_rounds and early_stopping_rounds > 0)

    params = base_xgb.get_params()
    params["n_estimators"] = n_extra_estimators
    params["learning_rate"] = learning_rate
    params["random_state"] = seed
    if use_early_stopping:
        # xgboost >=2 configures early stopping on the constructor; predict_proba
        # then transparently uses best_iteration, so the calibration wrapper below
        # scores the early-stopped model. (Do NOT use EarlyStopping(save_best=True),
        # which is documented to break under xgb_model warm-start.)
        params["early_stopping_rounds"] = int(early_stopping_rounds)
        params["eval_metric"] = eval_metric
    new_xgb = XGBClassifier(**params)

    x_train = align_to_model_features(train_df, feature_names)[feature_names]
    x_val = align_to_model_features(val_df, feature_names)[feature_names]
    y_train = (train_df["FERR"] < ferritin_threshold).astype(int).to_numpy()
    y_val = (val_df["FERR"] < ferritin_threshold).astype(int).to_numpy()

    sample_weights = compute_sample_weight("balanced", y_train)

    log.info(
        "Fine-tuning: %d train / %d val samples (%d / %d positives); "
        "appending up to %d trees at lr=%g on top of %d base trees%s.",
        len(y_train), len(y_val), int(y_train.sum()), int(y_val.sum()),
        n_extra_estimators, learning_rate, n_base_trees,
        f" (early stopping @ {early_stopping_rounds} on val {eval_metric})"
        if use_early_stopping else "",
    )
    start = time()
    if use_early_stopping:
        new_xgb.fit(
            x_train, y_train, sample_weight=sample_weights, xgb_model=base_booster,
            eval_set=[(x_val, y_val)],
            sample_weight_eval_set=[compute_sample_weight("balanced", y_val)],
            verbose=False,
        )
    else:
        new_xgb.fit(
            x_train, y_train, sample_weight=sample_weights, xgb_model=base_booster,
        )
    log.info("Warm-start fit took %.2fs", time() - start)

    cal = CalibratedClassifierCV(
        FrozenEstimator(new_xgb),
        n_jobs=CALIBRATION_N_JOBS if n_jobs is None else n_jobs,
        method="sigmoid",
    ).fit(x_val, y_val)

    y_pred_proba_val = cal.predict_proba(x_val)[:, 1]
    threshold = find_best_sensspec_threshold(y_val, y_pred_proba_val, logger=log)

    stats = {
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "positives_train": int(y_train.sum()),
        "positives_val": int(y_val.sum()),
        "n_base_trees": int(n_base_trees),
        "n_total_trees": _count_total_trees(new_xgb),
        "n_extra_estimators": int(n_extra_estimators),
        "learning_rate": float(learning_rate),
        "seed": int(seed),
        "early_stopping_rounds": (
            int(early_stopping_rounds) if use_early_stopping else None
        ),
        "best_iteration": (
            int(getattr(new_xgb, "best_iteration", -1)) if use_early_stopping else None
        ),
    }
    return cal, threshold, stats


def _extract_platt_ab(calibrated: CalibratedClassifierCV) -> tuple[float, float]:
    """Pull the fitted Platt sigmoid ``(a, b)`` out of a sigmoid ``CalibratedClassifierCV``.

    The parameters are returned in **this package's** calibration convention

        ``p_cal = 1 / (1 + exp(-(a * p_raw + b)))``

    i.e. the one used by :func:`deepcbc_probe.sigmoid_calibration` /
    ``deepcbc_probe._apply_calibration``. sklearn's ``_SigmoidCalibration.predict``
    uses the opposite sign, ``expit(-(a_ * p_raw + b_)) = 1/(1+exp(a_*p_raw+b_))``,
    so the stored values are negated (``a = -a_``, ``b = -b_``). Keeping one shared
    formula across the package means the notebook that re-applies these numbers at a
    separate site only has to remember a single sigmoid.

    Parameters
    ----------
    calibrated
        A fitted ``CalibratedClassifierCV(method="sigmoid")``.

    Returns
    -------
    tuple
        ``(a, b)`` in the package convention.
    """
    try:
        cc = calibrated.calibrated_classifiers_[0]
    except (AttributeError, IndexError) as exc:
        raise ValueError(
            "model is not a fitted CalibratedClassifierCV (no calibrated_classifiers_)"
        ) from exc
    # sklearn >=1.6 exposes the per-class calibrators as ``.calibrators``; older
    # releases used ``.calibrators_``. Support both defensively.
    calibrators = getattr(cc, "calibrators", None)
    if calibrators is None:
        calibrators = getattr(cc, "calibrators_", None)
    if not calibrators:
        raise ValueError("CalibratedClassifierCV exposes no fitted calibrators")
    sig = calibrators[0]
    if not (hasattr(sig, "a_") and hasattr(sig, "b_")):
        raise ValueError(
            "calibrator is not a _SigmoidCalibration; was the model calibrated "
            "with method='sigmoid'?"
        )
    return -float(sig.a_), -float(sig.b_)


def calibrate_on_full_cohort(
    model,
    feature_names: list[str],
    df: pd.DataFrame,
    ferritin_threshold: float,
    *,
    n_jobs: int | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """Platt-recalibrate an already-fitted model on the **whole** cohort + threshold.

    Unlike :func:`finetune_xgb_model` — which calibrates and thresholds on the
    held-out validation split so the exported bundle's reported numbers are
    leakage-free — this deliberately uses *every* labelled sample. The Platt
    ``(A, B)`` sigmoid and the operating threshold produced here are **artifacts to
    be transported to a separate site**, not local performance estimates, so they
    are derived on all the local data.

    The already-fitted ``model`` is wrapped in
    :class:`~sklearn.frozen.FrozenEstimator` and a fresh
    ``CalibratedClassifierCV(method="sigmoid")`` is fit on the full cohort — the
    sklearn-documented recipe for calibrating a pre-fit classifier. The sigmoid is
    fit on the model's own positive-class probability (``predict_proba(X)[:, 1]``),
    so at the new site you re-apply it to that same quantity.

    The threshold is the ROC point closest to ``(0, 1)`` (max sensitivity +
    specificity) on the **calibrated** full-cohort probabilities.

    Parameters
    ----------
    model
        An already-fitted estimator exposing ``predict_proba`` (a bundled
        ``CalibratedClassifierCV`` or a fine-tuned one).
    feature_names
        Ordered feature list the model expects.
    df
        Labelled cohort carrying the model's feature columns (missing ones are
        NaN-filled by :func:`align_to_model_features`) plus a ``FERR`` label.
    ferritin_threshold
        Cut-off defining a positive sample: ``FERR < ferritin_threshold``.
    n_jobs
        Parallelism for :class:`~sklearn.calibration.CalibratedClassifierCV`;
        ``None`` uses :data:`CALIBRATION_N_JOBS`.
    logger
        Optional logger.

    Returns
    -------
    dict
        ``calibration_a``, ``calibration_b`` (package convention), ``threshold``,
        cohort sizes, and an ``apply`` recipe string documenting exactly how to
        re-derive predictions from ``p_raw = model.predict_proba(X)[:, 1]``.
    """
    log = logger or _logger
    x = align_to_model_features(df, feature_names)[feature_names]
    y = (
        pd.to_numeric(df["FERR"], errors="coerce") < ferritin_threshold
    ).astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError(
            f"cohort is single-class (n={len(y)}, positives={int(y.sum())}); "
            "cannot fit a Platt calibration or a sens/spec threshold"
        )
    cal = CalibratedClassifierCV(
        FrozenEstimator(model),
        n_jobs=CALIBRATION_N_JOBS if n_jobs is None else n_jobs,
        method="sigmoid",
    ).fit(x, y)
    a, b = _extract_platt_ab(cal)
    p_cal = cal.predict_proba(x)[:, 1]
    threshold = find_best_sensspec_threshold(y, p_cal, logger=log)
    log.info(
        "Full-cohort calibration: n=%d (%d pos); Platt (a=%.6g, b=%.6g), "
        "threshold=%.6g.",
        len(y), int(y.sum()), a, b, threshold,
    )
    return {
        "calibration_a": float(a),
        "calibration_b": float(b),
        "threshold": float(threshold),
        "n_samples": int(len(y)),
        "n_positives": int(y.sum()),
        "p_raw": "model.predict_proba(X)[:, 1] (the model's own positive-class probability, as deployed)",
        "apply": (
            "p_cal = 1.0 / (1.0 + exp(-(calibration_a * p_raw + calibration_b))); "
            "y_pred = int(p_cal >= threshold)"
        ),
    }


def save_transfer_calibration(
    out_dir: Path,
    calibrations: dict,
    *,
    filename: str = "full_cohort_calibration.json",
) -> Path:
    """Persist the per-model full-cohort Platt calibrations + thresholds to JSON.

    The written file is a self-describing bundle: a ``description`` of the transfer
    recipe plus a ``models`` map of ``{tag: calibrate_on_full_cohort(...) dict}``.
    Load it at a separate site, set ``calibration_a``, ``calibration_b`` and
    ``threshold`` by hand, and apply the documented sigmoid to the model's
    ``predict_proba`` output.

    Parameters
    ----------
    out_dir
        Destination directory (created if absent).
    calibrations
        ``{tag: dict}`` from :func:`calibrate_on_full_cohort` (and equivalents).
    filename
        Output file name.

    Returns
    -------
    Path
        The written JSON path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    payload = {
        "description": (
            "Per-model Platt sigmoid calibration and operating threshold fit on the "
            "ENTIRE local labelled cohort, for transport to a separate site. At the "
            "new site: score with the same model, take p_raw = "
            "model.predict_proba(X)[:, 1], then p_cal = 1/(1+exp(-(a*p_raw+b))) and "
            "y_pred = p_cal >= threshold. These are transport artifacts fit on all "
            "local data, NOT leakage-free local performance estimates."
        ),
        "models": calibrations,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def save_finetuned_bundle(
    out_dir: Path,
    tag: str,
    model,
    feature_names: list[str],
    threshold: float,
    provenance: dict | None = None,
) -> tuple[Path, Path]:
    """Persist a fine-tuned model + a JSON sidecar (threshold + provenance).

    The pickle has the same shape as the bundled artifacts, so it loads through
    :func:`external_validation_package.inference.predict.load_model`. The sidecar
    is the operating-threshold source consumed by :func:`load_finetuned_bundles`.

    Parameters
    ----------
    out_dir
        Destination directory (created if absent).
    tag
        Bundle name; the pickle is ``<tag>.pkl``, the sidecar ``<tag>.json``.
    model
        The fitted estimator to pickle.
    feature_names
        Feature list recorded in the sidecar for cross-checking/provenance.
    threshold
        Operating threshold.
    provenance
        Extra metadata (base model, fine-tune params, split stats, site).

    Returns
    -------
    tuple
        ``(pkl_path, sidecar_path)``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / f"{tag}.pkl"
    sidecar_path = out_dir / f"{tag}.json"
    with open(pkl_path, "wb") as f:
        pickle.dump(model, f)
    sidecar = {
        "tag": tag,
        "threshold": float(threshold),
        "feature_names": list(feature_names),
        **(provenance or {}),
    }
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return pkl_path, sidecar_path


def load_finetuned_bundles(
    dirs: list[str | Path], logger: logging.Logger | None = None
) -> list[dict]:
    """Discover fine-tuned bundles (``<tag>.pkl`` + ``<tag>.json``) under dirs.

    Parameters
    ----------
    dirs
        Directories to scan for bundles produced by :func:`save_finetuned_bundle`.
    logger
        Optional logger.

    Returns
    -------
    list of dict
        One entry per discovered bundle: ``{"tag", "model_path", "threshold"}``.
        Pickles without a matching JSON sidecar (no threshold) are skipped with a
        warning.
    """
    log = logger or _logger
    bundles: list[dict] = []
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            log.warning("Fine-tuned models dir not found, skipping: %s", d)
            continue
        for pkl_path in sorted(d.glob("*.pkl")):
            sidecar_path = pkl_path.with_suffix(".json")
            if not sidecar_path.exists():
                log.warning(
                    "Fine-tuned pickle %s has no JSON sidecar (threshold "
                    "unknown); skipping.",
                    pkl_path.name,
                )
                continue
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            # DeepCBC probe bundles live in the same directory but are dict
            # bundles, not XGB-shaped models; they are loaded separately by
            # ``deepcbc_probe.load_probe_bundles``. Skip them here.
            if sidecar.get("kind") == "deepcbc_probe":
                continue
            if "threshold" not in sidecar:
                log.warning(
                    "Sidecar %s has no 'threshold'; skipping.", sidecar_path.name
                )
                continue
            bundles.append(
                {
                    "tag": pkl_path.stem,
                    "model_path": pkl_path,
                    "threshold": float(sidecar["threshold"]),
                }
            )
    return bundles

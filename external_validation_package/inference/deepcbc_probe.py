"""Linear probe on DeepCBC VAE latents (``[mu, HGB]``) for ferritin < 15.

The bundled DeepCBC checkpoint's own NN classifier head does not reproduce the
paper's ``250604`` ferritin predictions (the exact paper checkpoint is lost).
Simon's endorsed path forward is to keep the checkpoint's **VAE encoder** and
train a fresh **linear probe** on its latents, paper-faithfully using the
``[mu, HGB]`` feature (769-d). This module implements probe training, transfer
(apply at a new site), site fine-tuning (refit), and bundle IO.

The probe replaces the NN-head DeepCBC path and reuses the same model tag
(``deepcbc_ferr15``). Latents are produced by
:func:`external_validation_package.inference.deepcbc_latents.extract_latents`.

Provenance / calibration / threshold conventions mirror
:mod:`external_validation_package.inference.finetune` so the exported bundles are
discoverable by ``validate_external.py --finetuned-models-dir``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from external_validation_package.inference.finetune import find_best_sensspec_threshold

_logger = logging.getLogger(__name__)

#: Probe model tag — replaces the old NN-head DeepCBC path, same downstream tag.
MODEL_TAG = "deepcbc_ferr15"
#: Sidecar marker so bundle discovery can tell probes apart from XGB bundles.
BUNDLE_KIND = "deepcbc_probe"
#: Inverse-regularisation grid for the logistic-regression probe.
DEFAULT_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
#: Alpha grid for the optional elastic-net (SGD) probe.
DEFAULT_ALPHA_GRID = (1e-5, 1e-4, 1e-3, 1e-2)


def sigmoid_calibration(
    pred_proba: np.ndarray, y_true: np.ndarray
) -> tuple[tuple[float, float], Callable[[np.ndarray], np.ndarray]]:
    """Fit a two-parameter sigmoid (Platt) calibration on validation predictions.

    Ported verbatim from ``irondeficiency.results_panel.calibration`` (itself the
    behaviour of ``ML_results_panel.main``): minimise the negative log-likelihood
    of ``sigmoid(a * p + b)`` against the labels with Nelder-Mead (start
    ``(a, b) = (1, 0)``), clipping calibrated probabilities to
    ``[1e-15, 1 - 1e-15]`` before the log. Reproducing it here keeps the package
    standalone.

    Parameters
    ----------
    pred_proba : numpy.ndarray
        Uncalibrated validation predicted probabilities.
    y_true : numpy.ndarray
        Validation true labels (0/1).

    Returns
    -------
    tuple
        ``((a, b), calibrate_fn)`` — fitted parameters and a callable applying
        the sigmoid to a probability array.
    """

    def sigmoid(p, a, b):
        return 1 / (1 + np.exp(-(a * p + b)))

    def nll_loss(params):
        a, b = params
        calibrated_p = sigmoid(pred_proba, a, b)
        calibrated_p = np.clip(calibrated_p, 1e-15, 1 - 1e-15)
        loss = -np.mean(
            y_true * np.log(calibrated_p) + (1 - y_true) * np.log(1 - calibrated_p)
        )
        return loss

    result = minimize(nll_loss, [1.0, 0.0], method="Nelder-Mead")
    a, b = result.x
    return (float(a), float(b)), (lambda p: sigmoid(p, a, b))


def _apply_calibration(raw: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply Platt scaling ``sigmoid(a * raw + b)``."""
    return 1.0 / (1.0 + np.exp(-(a * np.asarray(raw, dtype=np.float64) + b)))


def _resolve_hgb_gdl(meta_df: pd.DataFrame) -> pd.Series:
    """Return haemoglobin in **g/dL** from whatever HGB column ``meta_df`` carries.

    The probe is trained on ``HGB(g/dL)`` (the DeepCBC split convention). The
    external-validation pipeline instead carries ``HGB_g_L`` (g/L, produced by
    ``xn_sample.py`` as ``HGB(g/dL) * 10``). This resolves either, converting g/L
    → g/dL (``/ 10``) so the probe sees the units it was trained on.

    Parameters
    ----------
    meta_df : pandas.DataFrame
        Metadata carrying one of ``HGB(g/dL)``, ``HGB_g_L`` or ``HGB(g/L)``.

    Returns
    -------
    pandas.Series
        Haemoglobin in g/dL (float), indexed like ``meta_df``.
    """
    if "HGB(g/dL)" in meta_df.columns:
        return pd.to_numeric(meta_df["HGB(g/dL)"], errors="coerce")
    for col in ("HGB_g_L", "HGB(g/L)"):
        if col in meta_df.columns:
            return pd.to_numeric(meta_df[col], errors="coerce") / 10.0
    raise ValueError(
        "meta_df must include an HGB column ('HGB(g/dL)', 'HGB_g_L' or "
        "'HGB(g/L)') for the probe feature"
    )


def build_features(
    latents_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    hgb_median: float | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build the ``[mu_0..mu_{d-1}, HGB(g/dL)]`` probe feature matrix.

    The 769th column is haemoglobin in **g/dL** looked up from ``meta_df`` by
    ``Sample No.`` (paper-faithful probe input; see :func:`_resolve_hgb_gdl` for
    the unit handling). Missing HGB is imputed with ``hgb_median`` when provided
    (apply / fine-tune time); otherwise NaN is left in place so the caller
    (:func:`train_probe`) can derive and store the train median.

    Parameters
    ----------
    latents_df : pandas.DataFrame
        Output of :func:`extract_latents` — ``Sample No.`` + ``mu_*`` columns.
    meta_df : pandas.DataFrame
        Caller metadata carrying ``Sample No.`` and an HGB column.
    hgb_median : float, optional
        Imputation value (g/dL) for missing HGB. ``None`` leaves NaNs.

    Returns
    -------
    tuple
        ``(X, sample_nos)`` — the ``(n, latent_dim + 1)`` feature matrix (float64,
        HGB in the last column) and the matching list of ``Sample No.`` strings.
    """
    mu_cols = [c for c in latents_df.columns if c.startswith("mu_")]
    mu_cols = sorted(mu_cols, key=lambda c: int(c.split("_")[1]))
    if not mu_cols:
        raise ValueError("latents_df has no 'mu_*' columns")

    lat = latents_df.copy()
    lat["Sample No."] = lat["Sample No."].astype(str)

    hgb_map = pd.DataFrame({
        "Sample No.": meta_df["Sample No."].astype(str),
        "HGB(g/dL)": _resolve_hgb_gdl(meta_df).to_numpy(),
    }).drop_duplicates(subset="Sample No.", keep="last")

    merged = lat.merge(hgb_map, on="Sample No.", how="left")
    hgb = pd.to_numeric(merged["HGB(g/dL)"], errors="coerce")
    if hgb_median is not None:
        hgb = hgb.fillna(hgb_median)

    mu = merged[mu_cols].to_numpy(dtype=np.float64)
    X = np.concatenate([mu, hgb.to_numpy(dtype=np.float64)[:, None]], axis=1)
    return X, merged["Sample No."].tolist()


def _select_logreg(
    X_scaled: np.ndarray,
    y: np.ndarray,
    seed: int,
    c_grid,
    logger: logging.Logger,
) -> tuple[LogisticRegression, dict]:
    """Pick ``C`` by 5-fold balanced-accuracy CV, then fit on all of ``X_scaled``."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_c, best_score = c_grid[0], -np.inf
    for c in c_grid:
        scores = []
        for tr, te in skf.split(X_scaled, y):
            clf = LogisticRegression(
                C=c, class_weight="balanced", solver="lbfgs", max_iter=2000,
            )
            clf.fit(X_scaled[tr], y[tr])
            scores.append(balanced_accuracy_score(y[te], clf.predict(X_scaled[te])))
        mean_score = float(np.mean(scores))
        logger.info("  logreg C=%g -> balanced_acc=%.4f", c, mean_score)
        if mean_score > best_score:
            best_score, best_c = mean_score, c
    clf = LogisticRegression(
        C=best_c, class_weight="balanced", solver="lbfgs", max_iter=2000,
    ).fit(X_scaled, y)
    return clf, {"best_C": float(best_c), "cv_balanced_acc": float(best_score)}


def _select_elasticnet(
    X_scaled: np.ndarray,
    y: np.ndarray,
    seed: int,
    alpha_grid,
    l1_ratio: float,
    logger: logging.Logger,
) -> tuple[SGDClassifier, dict]:
    """Pick ``alpha`` by 5-fold balanced-accuracy CV for an elastic-net SGD probe."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_alpha, best_score = alpha_grid[0], -np.inf
    for alpha in alpha_grid:
        scores = []
        for tr, te in skf.split(X_scaled, y):
            clf = SGDClassifier(
                loss="log_loss", penalty="elasticnet", l1_ratio=l1_ratio,
                alpha=alpha, class_weight="balanced", max_iter=2000,
                random_state=seed,
            )
            clf.fit(X_scaled[tr], y[tr])
            scores.append(balanced_accuracy_score(y[te], clf.predict(X_scaled[te])))
        mean_score = float(np.mean(scores))
        logger.info("  elasticnet alpha=%g -> balanced_acc=%.4f", alpha, mean_score)
        if mean_score > best_score:
            best_score, best_alpha = mean_score, alpha
    clf = SGDClassifier(
        loss="log_loss", penalty="elasticnet", l1_ratio=l1_ratio,
        alpha=best_alpha, class_weight="balanced", max_iter=2000, random_state=seed,
    ).fit(X_scaled, y)
    return clf, {"best_alpha": float(best_alpha), "l1_ratio": float(l1_ratio),
                 "cv_balanced_acc": float(best_score)}


def train_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    classifier: str = "logreg",
    seed: int = 47,
    hgb_median: float | None = None,
    latent_dim: int | None = None,
    channels_to_zero: list[str] | None = None,
    checkpoint_id: str | None = None,
    c_grid=DEFAULT_C_GRID,
    alpha_grid=DEFAULT_ALPHA_GRID,
    l1_ratio: float = 0.15,
    provenance: dict | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """Train the latent probe: scale, fit classifier, Platt-calibrate + threshold.

    Fitting uses **train** only; calibration and the operating threshold are
    derived on **val** (held out of fitting → leakage-free). The threshold is the
    ROC point closest to ``(0, 1)`` on the *calibrated* val predictions.

    Parameters
    ----------
    X_train, y_train, X_val, y_val
        Probe features (``[mu, HGB]``) and binary labels for each split.
    classifier : {"logreg", "elasticnet"}
        ``logreg`` selects ``C`` by 5-fold balanced-accuracy CV;
        ``elasticnet`` selects ``alpha`` for an SGD log-loss elastic-net.
    seed : int
        Random seed for CV folds / SGD.
    hgb_median : float, optional
        Train-median HGB stored for apply-time imputation.
    latent_dim : int, optional
        VAE latent dimensionality (recorded for provenance / sanity checks).
    channels_to_zero : list of str, optional
        Ablated channel families (recorded for provenance).
    checkpoint_id : str, optional
        Encoder checkpoint filename (recorded for provenance).
    c_grid, alpha_grid, l1_ratio
        Hyper-parameter search grids.
    provenance : dict, optional
        Extra metadata merged into the bundle's provenance.
    logger : logging.Logger, optional

    Returns
    -------
    dict
        Bundle: ``scaler``, ``clf``, ``calibration_a``, ``calibration_b``,
        ``threshold``, ``hgb_median``, ``latent_dim``, ``use_hgb``,
        ``channels_to_zero``, ``classifier``, ``provenance``.
    """
    log = logger or _logger
    y_train = np.asarray(y_train).astype(int)
    y_val = np.asarray(y_val).astype(int)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)

    if classifier == "logreg":
        clf, search = _select_logreg(X_train_s, y_train, seed, c_grid, log)
    elif classifier == "elasticnet":
        clf, search = _select_elasticnet(
            X_train_s, y_train, seed, alpha_grid, l1_ratio, log
        )
    else:
        raise ValueError(f"Unknown classifier {classifier!r}; use 'logreg' or 'elasticnet'.")

    raw_val = clf.predict_proba(scaler.transform(X_val))[:, 1]
    (a, b), _ = sigmoid_calibration(raw_val, y_val)
    cal_val = _apply_calibration(raw_val, a, b)
    threshold = find_best_sensspec_threshold(y_val, cal_val, logger=log)

    log.info(
        "Probe trained (%s): n_train=%d (%d pos), n_val=%d (%d pos); "
        "calibration=(%.4f, %.4f), threshold=%.6f",
        classifier, len(y_train), int(y_train.sum()), len(y_val), int(y_val.sum()),
        a, b, threshold,
    )

    return {
        "scaler": scaler,
        "clf": clf,
        "calibration_a": float(a),
        "calibration_b": float(b),
        "threshold": float(threshold),
        "hgb_median": None if hgb_median is None else float(hgb_median),
        "latent_dim": latent_dim,
        "use_hgb": True,
        "channels_to_zero": channels_to_zero,
        "classifier": classifier,
        "provenance": {
            "seed": seed,
            "checkpoint_id": checkpoint_id,
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)),
            "positives_train": int(y_train.sum()),
            "positives_val": int(y_val.sum()),
            **search,
            **(provenance or {}),
        },
    }


def apply_probe(X: np.ndarray, bundle: dict) -> tuple[np.ndarray, np.ndarray]:
    """Apply a trained probe: scale → ``predict_proba`` → Platt → threshold.

    Parameters
    ----------
    X : numpy.ndarray
        Probe features (``[mu, HGB]``), HGB already imputed via
        ``bundle['hgb_median']`` (see :func:`build_features`).
    bundle : dict
        A bundle from :func:`train_probe` / :func:`load_probe_bundle`.

    Returns
    -------
    tuple
        ``(proba_calibrated, y_pred)`` — calibrated positive-class probabilities
        and the thresholded 0/1 predictions.
    """
    if len(X) == 0:
        return np.empty(0), np.empty(0, dtype=int)
    raw = bundle["clf"].predict_proba(bundle["scaler"].transform(X))[:, 1]
    proba = _apply_calibration(raw, bundle["calibration_a"], bundle["calibration_b"])
    y_pred = (proba > bundle["threshold"]).astype(int)
    return proba, y_pred


def finetune_probe(
    base_bundle: dict,
    X_site_train: np.ndarray,
    y_site_train: np.ndarray,
    X_site_val: np.ndarray,
    y_site_val: np.ndarray,
    *,
    seed: int = 47,
    logger: logging.Logger | None = None,
) -> dict:
    """Fine-tune (refit) the probe on a site's own labelled latents.

    Simon's Task 2: a logistic / elastic-net probe has no meaningful warm-start,
    so site adaptation is a clean refit — re-fit scaler + classifier on the site
    train split, re-calibrate and re-threshold on the site val split. The base
    bundle supplies the classifier type, HGB imputation median and encoder
    metadata so the feature pipeline stays identical.

    Parameters
    ----------
    base_bundle : dict
        The transferred bundle (from :func:`train_probe`).
    X_site_train, y_site_train, X_site_val, y_site_val
        Site sub-cohort probe features and labels.
    seed : int
    logger : logging.Logger, optional

    Returns
    -------
    dict
        A new bundle with provenance recording the base and site sizes.
    """
    log = logger or _logger
    new_bundle = train_probe(
        X_site_train, y_site_train, X_site_val, y_site_val,
        classifier=base_bundle.get("classifier", "logreg"),
        seed=seed,
        hgb_median=base_bundle.get("hgb_median"),
        latent_dim=base_bundle.get("latent_dim"),
        channels_to_zero=base_bundle.get("channels_to_zero"),
        checkpoint_id=base_bundle.get("provenance", {}).get("checkpoint_id"),
        provenance={
            "finetuned_from": base_bundle.get("provenance", {}),
            "n_site_train": int(len(y_site_train)),
            "n_site_val": int(len(y_site_val)),
        },
        logger=log,
    )
    return new_bundle


def save_probe_bundle(path: str | Path, bundle: dict, tag: str | None = None,
                      metrics: dict | None = None) -> tuple[Path, Path]:
    """Persist a probe bundle (joblib pkl) + a JSON sidecar.

    The sidecar carries ``tag``, ``threshold`` and ``kind`` (``"deepcbc_probe"``)
    so :func:`load_probe_bundles` can discover it and ``load_finetuned_bundles``
    can skip it (it is not an XGB-shaped model).

    Parameters
    ----------
    path : str or Path
        Destination ``.pkl`` path (the sidecar is the same stem with ``.json``).
    bundle : dict
        A bundle from :func:`train_probe` / :func:`finetune_probe`.
    tag : str, optional
        Bundle tag; defaults to the pickle stem.
    metrics : dict, optional
        Optional metrics recorded in the sidecar for provenance.

    Returns
    -------
    tuple
        ``(pkl_path, sidecar_path)``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.suffix:
        path = path.with_suffix(".pkl")
    tag = tag or path.stem
    joblib.dump(bundle, path)
    sidecar_path = path.with_suffix(".json")
    sidecar = {
        "tag": tag,
        "kind": BUNDLE_KIND,
        "threshold": float(bundle["threshold"]),
        "calibration_a": float(bundle["calibration_a"]),
        "calibration_b": float(bundle["calibration_b"]),
        "classifier": bundle.get("classifier"),
        "latent_dim": bundle.get("latent_dim"),
        "use_hgb": bundle.get("use_hgb", True),
        "hgb_median": bundle.get("hgb_median"),
        "checkpoint_id": bundle.get("provenance", {}).get("checkpoint_id"),
        "provenance": bundle.get("provenance", {}),
    }
    if metrics is not None:
        sidecar["metrics"] = metrics
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return path, sidecar_path


def load_probe_bundle(path: str | Path) -> dict:
    """Load a probe bundle pickled by :func:`save_probe_bundle`."""
    return joblib.load(Path(path))


def load_probe_bundles(
    dirs: list[str | Path], logger: logging.Logger | None = None
) -> list[dict]:
    """Discover DeepCBC probe bundles (``kind == 'deepcbc_probe'``) under ``dirs``.

    Mirrors :func:`external_validation_package.inference.finetune.load_finetuned_bundles`
    but for probe bundles: it matches the sidecar ``kind`` marker so XGB bundles
    and probe bundles can coexist in one ``--finetuned-models-dir``.

    Parameters
    ----------
    dirs : list of str or Path
        Directories to scan.
    logger : logging.Logger, optional

    Returns
    -------
    list of dict
        One entry per probe bundle: ``{"tag", "bundle_path", "threshold"}``.
    """
    log = logger or _logger
    bundles: list[dict] = []
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            log.warning("Probe models dir not found, skipping: %s", d)
            continue
        for pkl_path in sorted(d.glob("*.pkl")):
            sidecar_path = pkl_path.with_suffix(".json")
            if not sidecar_path.exists():
                continue
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if sidecar.get("kind") != BUNDLE_KIND:
                continue
            bundles.append(
                {
                    "tag": sidecar.get("tag", pkl_path.stem),
                    "bundle_path": pkl_path,
                    "threshold": float(sidecar["threshold"]),
                }
            )
    return bundles

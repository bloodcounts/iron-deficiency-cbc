"""Model fit / calibration / threshold selection for classifier training.

Extracted behaviour-preserving from ``ml_train_classifier.main``. The body of
:func:`train_and_calibrate` contains the exact same statements, in the exact
same order, as the former inline block — including the SMOTE / TabPFN branches
(skipped for XGBoost) and ``compute_sample_weight`` — so the random-number
trajectory and float operations are identical.

Magic numbers used elsewhere in the training path are named here for reference.
"""

from __future__ import annotations

from time import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.utils import compute_sample_weight

from irondeficiency.ml_model_evaluation import find_best_sensspec_threshold

# Named constants lifted from the inline code (kept identical).
TABPFN_MAX_SAMPLES = 10_000          # TabPFN downsampling cap
CALIBRATION_N_JOBS = 5               # CalibratedClassifierCV parallelism


def train_and_calibrate(
    model,
    model_name: str,
    x_train,
    y_train,
    x_val,
    y_val,
    *,
    balance_data: str,
    label_type: str,
    random_seed: int,
):
    """Fit, (optionally) calibrate, and pick the sens/spec threshold.

    Mirrors the former inline block exactly:

    1. Optional SMOTE re-balancing (skipped for soft labels and XGBoost).
    2. Optional TabPFN downsampling to :data:`TABPFN_MAX_SAMPLES`.
    3. Balanced ``sample_weight`` and ``model.fit``.
    4. Sigmoid calibration on the validation set (skipped for MLP).
    5. Validation ``predict_proba`` and best sens/spec threshold.

    Parameters
    ----------
    model:
        An unfitted estimator from ``get_algorithm_class``.
    model_name:
        Algorithm key (controls the SMOTE / calibration branches).
    x_train, y_train, x_val, y_val:
        Training and validation matrices/labels.
    balance_data:
        ``"smote"`` or ``"none"``.
    label_type:
        ``"hard"`` or ``"soft"``.
    random_seed:
        Seed for SMOTE.

    Returns
    -------
    tuple
        ``(model, model_uncal, sensspec_threshold, y_pred_proba_val, x_train, y_train)``
        — ``model`` is the calibrated estimator (or the raw one for MLP),
        ``model_uncal`` the uncalibrated fit, and ``x_train``/``y_train`` are
        returned because the SMOTE/TabPFN branches may have replaced them.

    Raises
    ------
    NotImplementedError
        If *balance_data* is not a recognised method.
    """
    if balance_data == "smote":
        if label_type == "soft":
            pass
        elif model_name == "xgboost":
            pass
        else:
            from imblearn.over_sampling import SMOTE

            print("y_train shape:", y_train.shape)
            print("label type:", label_type)
            smote = SMOTE(random_state=random_seed)
            x_train, y_train = smote.fit_resample(x_train, y_train)

    elif balance_data == "none":
        pass
    else:
        raise NotImplementedError(f"Balancing method {balance_data} not found")

    if model_name in ["tabpfn", "autotabpfn"]:
        # downsample x_train and y_train for TabPFN
        if x_train.shape[0] > TABPFN_MAX_SAMPLES:
            print(f"Downsampling to {TABPFN_MAX_SAMPLES:,} samples for TabPFN")
            idx = np.random.choice(x_train.shape[0], TABPFN_MAX_SAMPLES, replace=False)
            x_train = x_train.iloc[idx]
            y_train = y_train[idx]

    # balance classes incase not using balancing above
    sample_weights = compute_sample_weight("balanced", y_train)

    start = time()
    model.fit(x_train, y_train, sample_weight=sample_weights)
    print(f"Training took {time() - start:.2f} seconds")

    # CALIBRATION ON VALIDATION SET
    model_uncal = model
    if model_name != "mlp":
        model = CalibratedClassifierCV(
            FrozenEstimator(model_uncal), n_jobs=CALIBRATION_N_JOBS, method="sigmoid"
        ).fit(x_val, y_val)

    y_pred_proba_val = model.predict_proba(x_val)
    if y_pred_proba_val.shape[1] > 1:
        y_pred_proba_val = y_pred_proba_val[:, 1]

    sensspec_threshold = find_best_sensspec_threshold(y_val, y_pred_proba_val)

    return model, model_uncal, sensspec_threshold, y_pred_proba_val, x_train, y_train

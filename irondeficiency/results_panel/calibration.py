"""Sigmoid (Platt-style) probability calibration for the R-CBC model.

Extracted behaviour-preserving from the nested ``sigmoid_calibration`` in
``ML_results_panel.main``. The R-CBC (DeepCBC) prediction probabilities are
recalibrated by fitting a two-parameter sigmoid on the validation set via
Nelder-Mead minimisation of the negative log-likelihood. The maths and the
optimiser call are reproduced exactly, so the fitted ``(a, b)`` and the
calibrated probabilities are identical.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize


def sigmoid_calibration(
    pred_proba: np.ndarray, y_true: np.ndarray
) -> tuple[tuple[float, float], Callable[[np.ndarray], np.ndarray]]:
    """Fit a two-parameter sigmoid calibration on validation predictions.

    Minimises the negative log-likelihood of ``sigmoid(a * p + b)`` against the
    true labels with Nelder-Mead (initial ``(a, b) = (1.0, 0.0)``), clipping the
    calibrated probabilities to ``[1e-15, 1 - 1e-15]`` before the log.

    Parameters
    ----------
    pred_proba : numpy.ndarray
        Uncalibrated validation predicted probabilities.
    y_true : numpy.ndarray
        Validation true labels (0/1).

    Returns
    -------
    tuple
        ``((a, b), calibrate_fn)`` — the fitted parameters and a callable that
        applies the sigmoid to a probability array.
    """

    def sigmoid(p, a, b):
        return 1 / (1 + np.exp(-(a * p + b)))

    def nll_loss(params):
        a, b = params
        calibrated_p = sigmoid(pred_proba, a, b)
        # Clip probabilities to avoid log(0)
        calibrated_p = np.clip(calibrated_p, 1e-15, 1 - 1e-15)
        # Negative log likelihood
        loss = -np.mean(
            y_true * np.log(calibrated_p) + (1 - y_true) * np.log(1 - calibrated_p)
        )
        return loss

    initial_params = [1.0, 0.0]
    result = minimize(nll_loss, initial_params, method="Nelder-Mead")
    a, b = result.x

    calibrate_fn = lambda p: sigmoid(p, a, b)

    return (a, b), calibrate_fn

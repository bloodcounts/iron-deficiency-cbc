"""SHAP explanation computation for classifier training.

Extracted behaviour-preserving from ``ml_train_classifier.main``. The body of
:func:`compute_shap_explanations` is the former inline ``if args.shap_explanations``
block, statement-for-statement, so the SHAP random permutations (seeded via the
global NumPy RNG in ``main``) and the saved explanation pickle are unchanged.

Only ``explanation_uncal`` is returned (the caller uses it for the beeswarm
plot); ``explanation_test`` is pickled here, and the "very sure / unsure" index
computation is retained verbatim (its only consumers are commented-out waterfall
plots, but it is kept to preserve behaviour exactly).
"""

from __future__ import annotations

import pickle

import numpy as np
import shap

# SHAP sampling constants (kept identical to the original inline values).
SHAP_BACKGROUND_N = 1000        # background samples drawn from the training set
SHAP_TEST_ROWS = 500            # test rows explained for the saved pickle


def compute_shap_explanations(
    model,
    model_uncal,
    model_name: str,
    x_train,
    X_train,
    y_train,
    y_train_ferritins,
    x_test,
    X_test,
    feature_list: list[str],
    pretty_feature_list: list[str],
    sensspec_threshold: float,
    explanation_path: str,
    experiment_name: str,
    feature_name: str,
):
    """Compute and pickle SHAP explanations; return the uncalibrated explanation.

    Mirrors the original inline block: draws :data:`SHAP_BACKGROUND_N` background
    rows, builds explainers for the uncalibrated and calibrated models, collapses
    3-D RandomForest SHAP outputs to the positive class, explains the first
    :data:`SHAP_TEST_ROWS` test rows, encodes ``subject_gender`` back to M/F for
    display, and pickles the test explanation.

    Returns
    -------
    shap.Explanation
        ``explanation_uncal`` — used by the caller for the beeswarm plot.
    """
    # take 1000 samples from x_train for shap values
    print("Calculating SHAP values")
    shap_idx = np.random.choice(
        int(4 / 5 * X_train.shape[0]), SHAP_BACKGROUND_N, replace=False
    )
    x_shap = x_train.iloc[shap_idx]
    y_shap = y_train[shap_idx]
    y_shap_ferritins = y_train_ferritins[shap_idx]

    assert (
        x_shap.shape[1] == x_test.shape[1]
    ), "SHAP input shape mismatch between x_shap with shape {} and x_test with shape {}".format(
        x_shap.shape, x_test.shape
    )
    assert x_shap.shape[1] == len(
        pretty_feature_list
    ), "SHAP input shape mismatch between x_shap with shape {} and content {}, and pretty_feature_list with length {} and content {}".format(
        x_shap.shape,
        X_train.columns,
        len(pretty_feature_list),
        pretty_feature_list,
    )

    explainer_uncal = shap.Explainer(model_uncal, x_shap)
    explainer = (
        shap.PermutationExplainer(model.predict_proba, x_shap)
        if model_name != "mlp"
        else shap.KernelExplainer(model.predict, x_shap)
    )

    explanation_uncal = explainer_uncal(x_shap)
    explanation = explainer(x_shap, max_evals=2 * len(feature_list) + 1)
    explanation_uncal.feature_names = pretty_feature_list
    explanation.feature_names = pretty_feature_list

    if len(explanation_uncal.values.shape) == 3:
        explanation_uncal = shap.Explanation(  # sklearn's random forest makes 3D shap values for some reason, we just want the positive class though
            values=explanation_uncal.values[..., 1],
            base_values=explanation_uncal.base_values[:, 1],
            data=explanation_uncal.data,
            feature_names=explanation_uncal.feature_names,
        )

    if len(explanation.values.shape) == 3:
        explanation = shap.Explanation(  # sklearn's random forest makes 3D shap values for some reason, we just want the positive class though
            values=explanation.values[..., 1],
            base_values=explanation.base_values[:, 1],
            data=explanation.data,
            feature_names=explanation.feature_names,
        )

    # Take the first 500 rows from x_test for explanations
    explanation_test = explainer(x_test[:SHAP_TEST_ROWS], max_evals=2 * len(feature_list) + 1)
    explanation_test.feature_names = pretty_feature_list

    if len(explanation_test.values.shape) == 3:
        explanation_test = shap.Explanation(  # sklearn's random forest makes 3D shap values for some reason, we just want the positive class though
            values=explanation_test.values[..., 1],
            base_values=explanation_test.base_values[:, 1],
            data=explanation_test.data,
            feature_names=explanation_test.feature_names,
        )

    if "subject_gender" in X_test.columns:
        # get sex column index and replace 0->"M", 1->"F"
        sex_idx = X_test.columns.get_loc("subject_gender")

        # convert to string and switch to scientific notation if necessary
        def format_numbers(arr, precision=2):
            def format_number(x):
                abs_x = abs(float(x))
                if abs_x == 0:
                    return "0"
                elif abs_x < 0.01:  # Very small numbers
                    return f"{x:.{precision}e}"
                else:  # Larger numbers
                    return f"{x:.{precision}f}"

            return np.vectorize(format_number)(arr)

        explanation_test.data = format_numbers(explanation_test.data)
        explanation_test.data[:, sex_idx] = np.where(
            explanation_test.data[:, sex_idx] == 0, "M", "F"
        )

    # save test set explanations using pickle
    with open(
        explanation_path
        + f"{experiment_name}_explanation_{model_name}_{feature_name}.pkl",
        "wb",
    ) as f:
        pickle.dump(explanation_test, f)

    # save indices in x_shap where model is very sure and not very sure for explanation plots later
    y_pred_proba_shap = model.predict_proba(x_shap)[:, 1]
    y_pred_shap = y_pred_proba_shap > sensspec_threshold
    high_proba_index = np.argmax(y_pred_proba_shap)
    low_proba_index = np.argmin(y_pred_proba_shap)
    unsure_proba_index = np.abs(y_pred_proba_shap - 0.5).argmin()

    return explanation_uncal

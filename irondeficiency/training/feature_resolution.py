"""Resolve the prediction target column for each feature set.

Extracted verbatim (behaviour-preserving) from the former inline block in
``ml_train_classifier.main``. The mapping from the ``--target`` argument to a
per-feature-set list of target columns was previously a chain of ``if`` blocks
operating on ``features.keys()``; it is centralised here so the CLI stays thin
and the (admittedly crude) string-matching rules live in one documented place.

The string-matching for the ``ferritin_15`` target is intentionally kept
*exactly* as it was — the order of the checks matters and is preserved:

1. ``alltimepoints`` in the name  -> ``ferrlow``
2. ``_no`` in the name           -> ``ferrlow`` (noRET / noPLTF / noIP all-timepoints sets)
3. ``24m`` in the name           -> ``ferrlow_24m``
4. ``48m`` in the name           -> ``ferrlow_48m``
5. otherwise                     -> ``ferrlow_bl``
"""

from __future__ import annotations

# Maps a resolved ferritin target column to the matching ferritin value column,
# used downstream for severity plots. Non-ferritin targets fall back to
# ``subject_ID`` at the call site.
TARGET_TO_FERRITIN_COL: dict[str, str] = {
    "ferrlow_bl": "FERR_bl",
    "ferrlow_24m": "FERR_24m",
    "ferrlow_48m": "FERR_48m",
    "ferrlow": "FERR",
}


def resolve_targets(target: str, feature_names: list[str]) -> list[str]:
    """Return the target column for each feature set, in the given order.

    Parameters
    ----------
    target:
        The ``--target`` argument value (e.g. ``"ferritin_15"``, ``"sex"``).
    feature_names:
        Feature-set names, in iteration order (``list(features.keys())``).

    Returns
    -------
    list[str]
        One target-column name per feature set, aligned with *feature_names*.

    Raises
    ------
    NotImplementedError
        If *target* is not a recognised value.
    """
    targets: list[str] = []
    if target == "ferritin_15":
        for feature in feature_names:
            if "alltimepoints" in feature:
                targets.append("ferrlow")
                continue
            if (
                "_no" in feature
            ):  # crude way to get all the noRET, noPLT, noIP features for all timepoints
                targets.append("ferrlow")
                continue
            if "24m" in feature:
                targets.append("ferrlow_24m")
                continue
            elif "48m" in feature:
                targets.append("ferrlow_48m")
                continue
            else:
                targets.append("ferrlow_bl")
    elif target == "sex":
        targets = ["subject_gender"] * len(feature_names)
    elif target == "bloodtype_O":
        targets = ["subject_bloodgroup_o"] * len(feature_names)
    elif target == "rhd_positive":
        targets = ["subject_bloodgroup_rhd_positive"] * len(feature_names)
    elif target == "deferral_24m":
        targets = ["hgb_deferral_24m"] * len(feature_names)
    elif target == "gs_bl":
        targets = ["gs_bl"] * len(feature_names)
    elif target == "gs_24m":
        targets = ["gs_24m"] * len(feature_names)
    elif target == "hb_underdonorthreshold":
        for feature in feature_names:
            if "24m" in feature:
                targets.append("HGB_under_donation_threshold_48m")
                continue
            else:
                targets.append("HGB_under_donation_threshold_24m")
    else:
        raise NotImplementedError(f"Target {target} not found")
    return targets

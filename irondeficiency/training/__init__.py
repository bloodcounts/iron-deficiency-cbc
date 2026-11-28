"""Library modules backing the ``ml_train_classifier`` CLI.

The classifier training script is a thin CLI entry point; the reusable logic
lives here:

- :mod:`irondeficiency.training.feature_resolution` — map a target name and a
  set of feature-set names to per-feature-set target columns.
"""

"""Library modules backing the ``external_validation_panel`` CLI.

Ports the off-repo render scripts shipped in
``external_validation_results/IronDeficiency_analysis_package/code/`` into the
repo, restyled to the canonical paper style
(:mod:`irondeficiency.paper_style` / :mod:`irondeficiency.figures`) and reading
from the per-site ``plot_data_export/`` exports instead of a hard-coded path.

- :mod:`irondeficiency.external_validation.style` — model/site ordering, palette,
  and the ``parse_model`` tag→label helper (previously duplicated in every
  render script).
- :mod:`irondeficiency.external_validation.loaders` — load and concatenate the
  per-site aggregate CSVs / manifests.
- :mod:`irondeficiency.external_validation.roc_pr` — per-site ROC and PR panels.
- :mod:`irondeficiency.external_validation.decision_curve` — net-benefit decision
  curves.
- :mod:`irondeficiency.external_validation.matched_sensitivity` — sensitivity at
  conventional-screening specificity (point estimates).
- :mod:`irondeficiency.external_validation.learning_curve` — AP-lift vs
  fine-tuning set size.
- :mod:`irondeficiency.external_validation.tables` — combined-metrics and
  operating-point summary tables.
"""

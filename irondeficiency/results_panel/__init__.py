"""Library modules backing the ``ML_results_panel`` CLI.

The results-panel script is being split from a single large function into focused
modules:

- :mod:`irondeficiency.results_panel.classification` — iron-status class from ferritin.
- :mod:`irondeficiency.results_panel.curves` — per-trial-arm ROC/PR/calibration grids.
- :mod:`irondeficiency.results_panel.decision_boundary` — SVM line/grid diagnostics.
- :mod:`irondeficiency.results_panel.calibration` — R-CBC sigmoid calibration.
- :mod:`irondeficiency.results_panel.boxplots` — error-type ferritin boxplot data.
- :mod:`irondeficiency.results_panel.confusion` — severity-aware confusion figures.
- :mod:`irondeficiency.results_panel.sens_by_hb` — per-haemoglobin-bin metrics.
"""

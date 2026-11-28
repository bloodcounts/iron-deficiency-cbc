"""Shared ``argparse`` builders for recurring flags.

Instead of copying the same ``add_argument`` blocks into every script, import
the builder functions here and extend the parser with the flags you need.

Usage::

    from irondeficiency.cli import build_type_parser, add_model_flags
    parser = build_type_parser("Generate model results")
    add_model_flags(parser)
    args = parser.parse_args()
"""

from __future__ import annotations

import argparse


# ---------------------------------------------------------------------------
# Base builders
# ---------------------------------------------------------------------------


def build_type_parser(description: str = "") -> argparse.ArgumentParser:
    """Return a parser with the ``--type`` flag (decrypted / export).

    Parameters
    ----------
    description:
        Human-readable description forwarded to ``ArgumentParser``.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--type",
        help="Whether to use decrypted or export INTERVAL data",
        choices=["decrypted", "export"],
        default="decrypted",
    )
    return parser


# ---------------------------------------------------------------------------
# Flag groups (call these on an existing parser)
# ---------------------------------------------------------------------------


def add_results_panel_flags(parser: argparse.ArgumentParser) -> None:
    """Add ``--sex``, ``--naid``, and ``--without-rethe`` flags."""
    parser.add_argument(
        "--naid",
        action="store_true",
        help="Filter to non-anaemic iron-deficient subjects only",
    )
    parser.add_argument(
        "--sex",
        type=str,
        choices=["F", "M"],
        required=True,
        help="Sex subset for results panel figures",
    )
    parser.add_argument(
        "--without-rethe",
        action="store_true",
        help="Exclude the EHR-CBC + RET-He model; write outputs to the without_rethe variant folder",
    )


def add_training_flags(parser: argparse.ArgumentParser) -> None:
    """Add flags used by ``ml_train_classifier``.

    Covers: ``--features``, ``--target``, ``--models``, ``--balance_data``,
    ``--experiment_name``, ``--use_*``, ``--shap_explanations``, split paths,
    ``--ferritin_threshold``, ``--output_dir``, ``--n_splits``.
    """
    parser.add_argument(
        "--features",
        help="Feature sets to include (space-separated)",
        nargs="+",
        default=["standard_FBC_bl"],
    )
    parser.add_argument(
        "--target",
        help="Target variable",
        default="ferritin_15",
    )
    parser.add_argument(
        "--ferritin_threshold",
        help="Ferritin threshold for low-ferritin target (µg/L)",
        type=float,
        default=15,
    )
    parser.add_argument(
        "--models",
        help="Model types to train (space-separated)",
        nargs="+",
        default=["xgboost"],
    )
    parser.add_argument(
        "--balance_data",
        help="Data-balancing strategy",
        choices=["smote", "none"],
        default="smote",
    )
    parser.add_argument(
        "--output_dir",
        help="Root output directory",
        default="outs/",
    )
    parser.add_argument(
        "--n_splits",
        help="Number of cross-validation splits (legacy, not used in current XGBoost path)",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--experiment_name",
        help="Experiment identifier used in output file names",
        default="debug",
    )
    parser.add_argument(
        "--use_agesex",
        action="store_true",
        help="Include age and sex as model features",
    )
    parser.add_argument(
        "--use_heightweight",
        action="store_true",
        help="Include height and weight as model features",
    )
    parser.add_argument(
        "--use_pgs",
        action="store_true",
        help="Include polygenic scores as model features",
    )
    parser.add_argument(
        "--use_nonlinearpgs",
        action="store_true",
        help="Include learned non-linear polygenic scores (unused in current pipeline)",
    )
    parser.add_argument(
        "--use_analyser_ID",
        action="store_true",
        help="Include analyser ID as a model feature",
    )
    parser.add_argument(
        "--use_newdonor_status",
        action="store_true",
        help="Include new-donor status as a model feature",
    )
    parser.add_argument(
        "--shap_explanations",
        action="store_true",
        help="Compute and save SHAP explanations",
    )
    parser.add_argument(
        "--use_model_predictions_directly",
        action="store_true",
        help="Use model.predict() instead of threshold-adjusted probabilities",
    )
    parser.add_argument("--train_path", default=None, help="Path to training split .crypt")
    parser.add_argument("--val_path", default=None, help="Path to validation split .crypt")
    parser.add_argument("--test_path", default=None, help="Path to test split .crypt")

"""Centralised data I/O and output-path helpers.

Replaces the repeated ``cryptpandas.read_encrypted / to_encrypted`` calls and
the ad-hoc string concatenations that rebuilt output paths in every script.
"""

from __future__ import annotations

import os
from pathlib import Path

import cryptpandas
import pandas as pd


# ---------------------------------------------------------------------------
# Encrypted I/O
# ---------------------------------------------------------------------------


def _password() -> str:
    pw = os.environ.get("IRON_PASSWORD")
    if not pw:
        raise EnvironmentError(
            "IRON_PASSWORD environment variable is not set. "
            "Export it before running any pipeline script."
        )
    return pw


def read_crypt(path: str | Path) -> pd.DataFrame:
    """Read an encrypted ``cryptpandas`` DataFrame.

    Parameters
    ----------
    path:
        Absolute path to the ``.crypt`` file.

    Returns
    -------
    pd.DataFrame
    """
    return cryptpandas.read_encrypted(path=str(path), password=_password())


def write_crypt(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to an encrypted ``cryptpandas`` file.

    Parameters
    ----------
    df:
        DataFrame to serialise.
    path:
        Destination path. Parent directories must already exist.
    """
    cryptpandas.to_encrypted(df, password=_password(), path=str(path))


# ---------------------------------------------------------------------------
# Output-path helpers
# ---------------------------------------------------------------------------


class OutputPaths:
    """Centralised output-path resolver for a given ``out_dir``.

    Replaces the repeated::

        text_path = output_dir + "/text_outs/"
        fig_path  = output_dir + "/figures/"
        ...

    pattern found in ``ml_train_classifier.py`` and elsewhere.

    Parameters
    ----------
    out_dir:
        Root output directory (value of ``params.yaml::out_dir`` or ``outs/``).
    sub:
        Optional sub-directory appended to every path (e.g. the results variant
        such as ``"results_figures_final_M/with_rethe"``).
    """

    def __init__(self, out_dir: str | Path, sub: str = "") -> None:
        self._root = Path(out_dir)
        self._sub = sub

    def _dir(self, name: str) -> Path:
        p = self._root / name
        if self._sub:
            p = p / self._sub
        return p

    @property
    def text(self) -> Path:
        return self._dir("text_outs")

    @property
    def figures(self) -> Path:
        return self._dir("figures")

    @property
    def csv(self) -> Path:
        return self._dir("csv_outs")

    @property
    def models(self) -> Path:
        return self._dir("models")

    @property
    def predictions(self) -> Path:
        return self._root / "model_predictions"

    @property
    def explanations(self) -> Path:
        return self._root / "explanations"

    @property
    def data(self) -> Path:
        return self._root / "data"

    @property
    def splits(self) -> Path:
        return self._root / "data" / "train_test_splits"

    def makedirs(self) -> None:
        """Create all output directories (idempotent)."""
        for attr in ("text", "figures", "csv", "models", "predictions", "explanations"):
            getattr(self, attr).mkdir(parents=True, exist_ok=True)

    def split_path(
        self,
        split: str,
        data_type: str,
        feature_name: str,
        target: str,
        use_pgs: bool,
    ) -> Path:
        """Return the path for a train/val/test split ``.crypt`` file.

        Parameters
        ----------
        split:
            One of ``"train"``, ``"val"``, ``"test"``.
        data_type:
            ``"decrypted"`` or ``"export"``.
        feature_name:
            Feature-set name, e.g. ``"HD_FBC_alltimepoints"``.
        target:
            Target string, e.g. ``"ferritin_15"``.
        use_pgs:
            Whether PGS features are included.
        """
        fname = f"INTERVAL_{data_type}_{split}_{feature_name}_{target}_pgs_{str(use_pgs)}.crypt"
        return self.splits / fname

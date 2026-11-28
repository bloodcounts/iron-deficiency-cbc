"""DeepCBC ferritin<15 inference via a VAE-latent linear probe.

The bundled DeepCBC checkpoint's own NN classifier head does **not** reproduce
the paper's ``250604`` ferritin predictions, and the exact paper checkpoint is
lost. Instead we keep the checkpoint's VAE **encoder**, extract its latents
``mu`` (see :mod:`external_validation_package.inference.deepcbc_latents`), and
apply a linear probe trained on ``[mu, HGB]`` (see
:mod:`external_validation_package.inference.deepcbc_probe`). The probe carries
its own scaler, Platt calibration and operating threshold in a bundle, replacing
the previous hardcoded NN-head constants.

The output columns and model tag are unchanged
(``y_pred_proba_deepcbc_ferr15`` etc.), so downstream metrics / scatter code
needs no change.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from external_validation_package.inference.deepcbc_latents import extract_latents
from external_validation_package.inference.deepcbc_probe import (
    MODEL_TAG,
    apply_probe,
    build_features,
    load_probe_bundle,
)

__all__ = ["MODEL_TAG", "run_deepcbc_predictions", "extract_latents"]


def run_deepcbc_predictions(
    metadata_df: pd.DataFrame,
    hdf5_dir: Path,
    checkpoint_path: Path,
    probe_bundle_path: Path,
    device: str = "cpu",
    batch_size: int = 64,
    num_workers: int = 0,
    latents_out: Path | None = None,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Run the DeepCBC latent-probe classifier on a batch of samples.

    Parameters
    ----------
    metadata_df : pandas.DataFrame
        Must contain ``Sample No.`` and ``analyser_datetime`` (or
        ``Date``/``Time``), plus ``HGB(g/dL)`` for the probe feature. Optional
        ``ferritin``/``FERR`` enables label-based evaluation downstream.
    hdf5_dir : Path
        Root of the per-sample HDF5 tree.
    checkpoint_path : Path
        DeepCBC checkpoint supplying the VAE encoder (``vae_state_dict``).
    probe_bundle_path : Path
        Trained probe bundle (``.pkl``) from
        :func:`external_validation_package.inference.deepcbc_probe.save_probe_bundle`.
    device : {"cpu", "cuda"}
    batch_size, num_workers : int
    latents_out : Path, optional
        If given, the extracted latents are written here as ``latents_deepcbc.csv``
        (a directory) or to this exact CSV path (a ``.csv`` file), so the
        fine-tune step can reuse them instead of re-extracting.
    logger : logging.Logger, optional

    Returns
    -------
    pandas.DataFrame
        One row per sample: ``Sample No.``, ``y_pred_proba_deepcbc_ferr15``,
        ``y_pred_deepcbc_ferr15``, ``used_threshold_deepcbc_ferr15``.
    """
    log = logger or logging.getLogger(__name__)

    latents = extract_latents(
        metadata_df,
        hdf5_dir,
        checkpoint_path,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        logger=log,
    )

    if latents_out is not None:
        latents_out = Path(latents_out)
        if latents_out.suffix == ".csv":
            csv_path = latents_out
            csv_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            latents_out.mkdir(parents=True, exist_ok=True)
            csv_path = latents_out / "latents_deepcbc.csv"
        latents.to_csv(csv_path, index=False)
        log.info("Wrote DeepCBC latents to %s", csv_path)

    empty = pd.DataFrame(columns=[
        "Sample No.",
        f"y_pred_proba_{MODEL_TAG}",
        f"y_pred_{MODEL_TAG}",
        f"used_threshold_{MODEL_TAG}",
    ])
    if latents.empty:
        log.warning("DeepCBC: no latents extracted; returning empty predictions.")
        return empty

    bundle = load_probe_bundle(probe_bundle_path)
    X, sample_nos = build_features(latents, metadata_df, hgb_median=bundle.get("hgb_median"))
    proba, y_pred = apply_probe(X, bundle)

    out = pd.DataFrame({
        "Sample No.": [str(s) for s in sample_nos],
        f"y_pred_proba_{MODEL_TAG}": proba,
        f"y_pred_{MODEL_TAG}": y_pred,
        f"used_threshold_{MODEL_TAG}": bundle["threshold"],
    })
    out = out.drop_duplicates(subset="Sample No.", keep="last").reset_index(drop=True)
    log.info("DeepCBC produced %d predictions (probe=%s)", len(out), Path(probe_bundle_path).name)
    return out

"""DeepCBC VAE latent extraction.

Factored out of the original ``inference/deepcbc.py`` NN-head inference path.
This module performs only the **shared expensive step**: load the bundled VAE
checkpoint, run the encoder over a batch of samples (with the same RET/PLT-F
channel ablation the checkpoint was trained with) and return the per-sample
latent means ``mu``.

No classifier head, no calibration, no scaler is applied here — downstream code
(:mod:`external_validation_package.inference.deepcbc_probe`) builds the
``[mu, HGB]`` feature matrix, standardises it, and applies a linear probe.

Reuses the vendored DeepCBC loaders (``load_and_process_samples`` /
``CustomDataset``) so the HDF5 folder lookup (keyed on ``analyser_datetime``)
is byte-for-byte the same as the original inference path.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _build_channel_masks(
    batch_size: int,
    channels_to_zero: list[str] | None,
    datasets_2d: list[str],
    datasets_1d: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ablation masks zeroing the named channel families (e.g. RET, PLT-F).

    Parameters
    ----------
    batch_size : int
        Number of rows in the current batch.
    channels_to_zero : list of str or None
        Channel-name prefixes to zero (case-insensitive). ``None``/empty leaves
        every channel active.
    datasets_2d, datasets_1d : list of str
        Ordered 2-D and 1-D channel names from the checkpoint.
    device : torch.device

    Returns
    -------
    tuple of torch.Tensor
        ``(mask_2d, mask_1d)`` with ones for kept channels and zeros for ablated
        ones.
    """
    mask_2d = torch.ones(batch_size, len(datasets_2d), device=device)
    mask_1d = torch.ones(batch_size, len(datasets_1d), device=device)
    if not channels_to_zero:
        return mask_2d, mask_1d
    for prefix in channels_to_zero:
        p = prefix.lower()
        for i, name in enumerate(datasets_2d):
            if name.lower().startswith(p):
                mask_2d[:, i] = 0.0
        for i, name in enumerate(datasets_1d):
            if name.lower().startswith(p):
                mask_1d[:, i] = 0.0
    return mask_2d, mask_1d


def _prepare_inference_csv(metadata_df: pd.DataFrame, tmp_path: Path) -> Path:
    """Write a DeepCBC-compatible inference CSV to ``tmp_path``.

    The upstream ``load_and_process_samples`` expects at minimum a
    ``Sample No.`` column and either (``Date`` + ``Time``) or
    ``analyser_datetime``. It also requires the demographic / XN columns
    configured in ``dataset_config``, which default to ``HGB(g/dL)``.

    We start from the user's metadata DataFrame, synthesise any missing
    columns, and rename ``ferritin`` → ``FERR`` if present so that the
    label-based evaluation path works.

    Parameters
    ----------
    metadata_df : pandas.DataFrame
        Caller metadata; must include ``Sample No.`` and a usable analyser
        timestamp (``analyser_datetime`` or ``Date``/``Time``).
    tmp_path : Path
        Destination CSV path.

    Returns
    -------
    Path
        ``tmp_path`` (for chaining).
    """
    df = metadata_df.copy()
    if "Sample No." not in df.columns:
        raise ValueError("metadata_df must include 'Sample No.'")

    # Prefer OutputData-aligned analyser_datetime (from merge_features) over metadata
    # Date/Time so paths match the HDF5 tree from raw_data_preparation.
    if "analyser_datetime" in df.columns:
        df = df.drop(columns=[c for c in ("Date", "Time") if c in df.columns])

    if "analyser_datetime" not in df.columns and not (
        "Date" in df.columns and "Time" in df.columns
    ):
        raise ValueError(
            "metadata_df must include 'analyser_datetime' or both 'Date' and 'Time' "
            "(ensure impedance extraction ran so OutputData timestamps are available)."
        )

    # Drop rows without a usable analyser timestamp. The vendored loader keys the
    # HDF5 folder lookup on this timestamp (data_dir/YYYY/MM/DD/<ts>_<sample>), and
    # only drops rows missing the *label*, not the timestamp. Metadata samples that
    # never matched an OutputData/impedance record carry a null timestamp, which
    # becomes a float NaN new_date_time and crashes get_folder_path's len() check.
    # Such rows can never resolve to an HDF5 folder, so we drop them here.
    n_before = len(df)
    if "analyser_datetime" in df.columns:
        df = df[df["analyser_datetime"].notna()].reset_index(drop=True)
    else:
        df = df[df["Date"].notna() & df["Time"].notna()].reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        logging.getLogger(__name__).info(
            "DeepCBC: dropped %d/%d rows lacking an analyser timestamp "
            "(no OutputData/HDF5 match possible); %d rows remain.",
            n_dropped, n_before, len(df),
        )

    if "FERR" not in df.columns and "ferritin" in df.columns:
        df["FERR"] = df["ferritin"]

    # The vendored config defaults demographic / XN columns to ['HGB(g/dL)'].
    # Fill in a synthetic sentinel column if the caller didn't provide it: the
    # encoder does not consume tabular features (use_tabular=False), so the values
    # do not influence the latents, but the column must exist to satisfy
    # CustomDataset's strict column validation.
    if "HGB(g/dL)" not in df.columns:
        df["HGB(g/dL)"] = 0.0

    df.to_csv(tmp_path, index=False)
    return tmp_path


def load_encoder(checkpoint_path: Path, device: torch.device, logger=None):
    """Load the VAE encoder + ablation metadata from a DeepCBC checkpoint.

    Parameters
    ----------
    checkpoint_path : Path
        Checkpoint ``.pt`` shipped in ``artifacts/deepcbc/``.
    device : torch.device
    logger : logging.Logger, optional

    Returns
    -------
    tuple
        ``(vae, meta)`` where ``vae`` is the frozen, eval-mode
        :class:`CombinedVAEModel` and ``meta`` is a dict with
        ``channels_to_zero``, ``datasets_2d``, ``datasets_1d``, ``latent_dim``.
    """
    log = logger or logging.getLogger(__name__)

    # Ensure the vendored DeepCBC package is importable.
    pkg_root = Path(__file__).resolve().parent.parent
    vendor_dir = pkg_root / "vendor"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    from deepcbc.models import CombinedVAEModel

    log.info("Loading DeepCBC checkpoint (encoder) from %s", checkpoint_path)
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    meta = {
        "channels_to_zero": ckpt.get("channels_to_zero"),
        "datasets_2d": ckpt["datasets_2d"],
        "datasets_1d": ckpt["datasets_1d"],
        "latent_dim": ckpt["vae_latent_dim"],
    }
    log.info(
        "Checkpoint: latent_dim=%d, channels_to_zero=%s",
        meta["latent_dim"], meta["channels_to_zero"],
    )

    vae = CombinedVAEModel(use_tabular=False).to(device)
    vae.load_state_dict(ckpt["vae_state_dict"], strict=False)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    return vae, meta


def extract_latents(
    metadata_df: pd.DataFrame,
    hdf5_dir: Path,
    checkpoint_path: Path,
    device: str = "cpu",
    batch_size: int = 64,
    num_workers: int = 0,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Extract per-sample VAE latent means ``mu`` for a batch of samples.

    This is the single expensive step shared by probe training, inference and
    fine-tuning. It runs the bundled VAE encoder (RET/PLT-F channels ablated per
    the checkpoint's ``channels_to_zero``) over every sample that resolves to an
    HDF5 folder and returns the latent means. No head, scaler or calibration is
    applied.

    Parameters
    ----------
    metadata_df : pandas.DataFrame
        Must contain ``Sample No.`` and ``analyser_datetime`` (or
        ``Date``/``Time``).
    hdf5_dir : Path
        Root of the per-sample HDF5 tree.
    checkpoint_path : Path
        DeepCBC checkpoint supplying ``vae_state_dict`` and the channel metadata.
    device : {"cpu", "cuda"}
    batch_size, num_workers : int
    logger : logging.Logger, optional

    Returns
    -------
    pandas.DataFrame
        Columns ``Sample No.``, ``mu_0`` .. ``mu_{latent_dim-1}`` — one row per
        sample with a matching HDF5 file (deduplicated on ``Sample No.``, last
        timepoint kept). Empty (with the ``Sample No.`` column) if nothing
        matched.
    """
    log = logger or logging.getLogger(__name__)

    pkg_root = Path(__file__).resolve().parent.parent
    vendor_dir = pkg_root / "vendor"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    from deepcbc.config import (
        DEMOGRAPHIC_COLUMNS, XN_COLUMNS,
        TABULAR_INPUT_COLUMNS, TABULAR_OUTPUT_COLUMNS,
        SEED,
    )
    from deepcbc.data.dataset import CustomDataset
    from deepcbc.data.loaders import load_and_process_samples

    torch_device = torch.device(device)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    vae, meta = load_encoder(checkpoint_path, torch_device, logger=log)
    channels_to_zero = meta["channels_to_zero"]
    datasets_2d = meta["datasets_2d"]
    datasets_1d = meta["datasets_1d"]
    latent_dim = meta["latent_dim"]

    mu_cols = [f"mu_{i}" for i in range(latent_dim)]
    empty = pd.DataFrame(columns=["Sample No.", *mu_cols])

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = _prepare_inference_csv(metadata_df, Path(tmpdir) / "deepcbc_inference.csv")

        has_labels = "FERR" in pd.read_csv(tmp_csv, nrows=1).columns
        label_columns = ["FERR"] if has_labels else ["HGB(g/dL)"]
        log.info("Extracting DeepCBC latents on %d rows (has_labels=%s)",
                 len(metadata_df), has_labels)

        samples = load_and_process_samples(
            str(hdf5_dir), str(tmp_csv),
            label_columns=label_columns,
            dataset_frac=1.0, seed=SEED,
            is_train_val=False, is_train=False,
        )
        if len(samples) == 0:
            log.warning("DeepCBC: no samples with matching HDF5 files. Returning empty latents.")
            return empty

        available_tab_in = [c for c in TABULAR_INPUT_COLUMNS if c in samples.columns]
        available_tab_out = [c for c in TABULAR_OUTPUT_COLUMNS if c in samples.columns]

        dataset = CustomDataset(
            data_dir=str(hdf5_dir),
            label_columns=label_columns,
            demographic_columns=DEMOGRAPHIC_COLUMNS,
            xn_columns=XN_COLUMNS,
            tabular_input_columns=available_tab_in,
            tabular_output_columns=available_tab_out,
            is_train=False,
            samples=samples,
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            drop_last=False,
            pin_memory=(torch_device.type == "cuda"),
            prefetch_factor=2 if num_workers > 0 else None,
        )

        all_mu: list[np.ndarray] = []
        all_sample_nos: list[str] = []

        with torch.no_grad():
            for batch in loader:
                d2d = [d.to(torch_device) for d in batch[0]]
                d1d = [d.to(torch_device) for d in batch[1]]
                bs = d2d[0].shape[0]

                data_mask_2d = batch[8].to(torch_device) if len(batch) >= 10 else None
                data_mask_1d = batch[9].to(torch_device) if len(batch) >= 10 else None
                ablation_mask_2d, ablation_mask_1d = _build_channel_masks(
                    bs, channels_to_zero, datasets_2d, datasets_1d, torch_device,
                )
                if data_mask_2d is not None:
                    m2d = data_mask_2d * ablation_mask_2d
                    m1d = data_mask_1d * ablation_mask_1d
                else:
                    m2d = ablation_mask_2d
                    m1d = ablation_mask_1d

                feats = vae._extract_features(
                    d2d, d1d, None, zero_out_prob=0.0,
                    channel_mask_2d=m2d, channel_mask_1d=m1d,
                )
                mu, _ = vae.encoder(feats)
                all_mu.append(mu.detach().cpu().numpy())
                all_sample_nos.extend(batch[3])

    if not all_mu:
        return empty

    mu_arr = np.concatenate(all_mu, axis=0)
    out = pd.DataFrame(mu_arr, columns=mu_cols)
    out.insert(0, "Sample No.", [str(s) for s in all_sample_nos])
    # DeepCBC may dedupe Sample No. across multiple timepoints — keep last.
    out = out.drop_duplicates(subset="Sample No.", keep="last").reset_index(drop=True)
    log.info("DeepCBC extracted %d latent vectors (dim=%d)", len(out), latent_dim)
    return out

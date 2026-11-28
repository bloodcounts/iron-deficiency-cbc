"""Generate impedance autoencoder embeddings for INTERVAL OutputData.

Loads the pre-trained 1-D CNN autoencoder and runs inference on the raw
RBC impedance histograms (``RBC_RAW_000`` -- ``RBC_RAW_127``) from the
INTERVAL HAAS-processed OutputData CSV files.  Produces a CSV of per-sample
embeddings (8 latent dimensions) and reconstruction loss, keyed by
``Sample No.`` and ``ana_datetime``.

This replaces the ad-hoc notebook-based generation that previously wrote
``INTERVAL_raw_rbc_embeddings.csv``, making the step reproducible via DVC.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from external_validation_package.impedance_autoencoder import ConvAutoencoder
from irondeficiency.config import get_params


RBC_RAW_COLS = [f"RBC_RAW_{i:03d}" for i in range(128)]
EMBED_COLS = [f"raw_RBC_embed_{i}" for i in range(8)]
SAMPLE_PREFIXES = ("=G", "G=", "INT")
BATCH_SIZE = 4096


def load_output_data(haas_folder: str) -> pd.DataFrame:
    """Load and concatenate INTERVAL OutputData CSV files."""
    haas_path = Path(haas_folder)
    csv_files = [
        haas_path / "XN-10^11036" / "OutputData.csv",
        haas_path / "XN-10^11041" / "OutputData.csv",
    ]
    existing = [f for f in csv_files if f.exists()]
    if not existing:
        raise FileNotFoundError(
            f"No OutputData.csv files found under {haas_path}"
        )
    dfs = [
        pd.read_csv(f, encoding="ISO-8859-1", low_memory=False)
        for f in existing
    ]
    df = pd.concat(dfs, axis=0).reset_index(drop=True)
    df = df.drop_duplicates()
    df = df[df["Sample No."].astype(str).str.startswith(SAMPLE_PREFIXES)]
    df["ana_datetime"] = pd.to_datetime(
        df["AnalyzeDate"] + " " + df["AnalyzeTime"],
        format="%Y/%m/%d %H:%M:%S",
        errors="coerce",
    )
    return df


def generate_embeddings(
    df: pd.DataFrame,
    model: ConvAutoencoder,
    train_max: float,
) -> pd.DataFrame:
    """Run the pre-trained autoencoder on raw RBC histograms.

    Normalisation is performed in float64 before casting to float32,
    matching the original notebook workflow.
    """
    # Normalise in float64, then cast to float32 (matches notebook precision)
    raw_values = df[RBC_RAW_COLS].values / float(train_max)
    raw_values = raw_values.astype(np.float32)
    raw_tensor = torch.tensor(raw_values, dtype=torch.float32).unsqueeze(1)

    all_embeddings = []
    all_recon_losses = []
    with torch.no_grad():
        for start in range(0, len(raw_tensor), BATCH_SIZE):
            batch = raw_tensor[start : start + BATCH_SIZE]
            embedding = model.encoder(batch)
            reconstruction = model(batch)
            recon_loss = np.linalg.norm(
                batch.view(-1, 128).numpy()
                - reconstruction.view(-1, 128).numpy(),
                axis=1,
            )
            all_embeddings.append(embedding.view(-1, 8).numpy())
            all_recon_losses.append(recon_loss)

    embeddings = np.concatenate(all_embeddings, axis=0)
    recon_losses = np.concatenate(all_recon_losses, axis=0)

    result = pd.DataFrame(embeddings, columns=EMBED_COLS, index=df.index)
    result["raw_RBC_reconloss"] = recon_losses
    return result


def main() -> None:
    params = get_params()
    haas_folder = params.interval_haas_folder
    out_dir = params.out_dir
    model_path = os.path.join(
        os.path.dirname(out_dir),
        "impedence_embedding_model.pt",
    )
    train_max_path = os.path.join(out_dir, "impedance_train_max.json")

    print("Loading OutputData...")
    df = load_output_data(haas_folder)
    print(f"Loaded {len(df)} rows from OutputData")

    missing = [c for c in RBC_RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} RBC_RAW columns in OutputData")

    print(f"Loading autoencoder from {model_path}")
    model = ConvAutoencoder()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    if os.path.exists(train_max_path):
        with open(train_max_path, "r") as f:
            train_max = json.load(f)["train_max"]
        print(f"Using saved train_max={train_max} from {train_max_path}")
    else:
        print("Computing train_max from 90% train split (random_state=42)...")
        from sklearn.model_selection import train_test_split

        rbc_raw = df[RBC_RAW_COLS]
        train_split, _ = train_test_split(rbc_raw, test_size=0.1, random_state=42)
        train_max = float(train_split.max(axis=None))
        print(f"Computed train_max={train_max}")
        # Save for future reproducibility
        with open(train_max_path, "w") as f:
            json.dump(
                {
                    "train_max": train_max,
                    "dataset": "INTERVAL",
                    "n_train_samples": len(train_split),
                    "n_columns": len(RBC_RAW_COLS),
                },
                f,
                indent=2,
            )
        print(f"Saved train_max to {train_max_path}")

    print("Generating embeddings...")
    embeddings = generate_embeddings(df, model, train_max)
    out = pd.concat(
        [df[["Sample No.", "ana_datetime"]].reset_index(drop=True), embeddings.reset_index(drop=True)],
        axis=1,
    )

    out_path = os.path.join(out_dir, "INTERVAL_raw_rbc_embeddings.csv")
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows to {out_path}")


if __name__ == "__main__":
    main()

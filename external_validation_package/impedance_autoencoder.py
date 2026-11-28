from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=64, kernel_size=5, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0),
            nn.Conv1d(in_channels=64, out_channels=32, kernel_size=5, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0),
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=5, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0),
            nn.Conv1d(in_channels=16, out_channels=8, kernel_size=5, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0),
            nn.Conv1d(in_channels=8, out_channels=4, kernel_size=5, padding=1, stride=2),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(
                in_channels=4, out_channels=8, kernel_size=5, stride=2, padding=0, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                in_channels=8, out_channels=16, kernel_size=5, stride=2, padding=2, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                in_channels=16, out_channels=32, kernel_size=5, stride=2, padding=2, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                in_channels=32, out_channels=64, kernel_size=5, stride=2, padding=2, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                in_channels=64, out_channels=1, kernel_size=5, stride=2, padding=2, output_padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


def load_model(model_path: str | Path, device: str = "cpu") -> ConvAutoencoder:
    model = ConvAutoencoder()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def generate_embeddings(
    df: pd.DataFrame,
    model: ConvAutoencoder,
    train_max: float,
    rbc_raw_cols: list[str] | None = None,
    batch_size: int = 4096,
) -> pd.DataFrame:
    if rbc_raw_cols is None:
        rbc_raw_cols = [f"RBC_RAW_{i:03d}" for i in range(128)]
    missing_cols = [c for c in rbc_raw_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing {len(missing_cols)} RBC_RAW columns")

    # Normalise in float64, then cast to float32 (matches training notebook)
    raw_values = df[rbc_raw_cols].values / float(train_max)
    raw_values = raw_values.astype(np.float32)
    raw_tensor = torch.tensor(raw_values, dtype=torch.float32).unsqueeze(1)

    all_embeddings = []
    all_recon_losses = []
    with torch.no_grad():
        for start in range(0, len(raw_tensor), batch_size):
            batch = raw_tensor[start : start + batch_size]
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
    embed_cols = [f"raw_RBC_embed_{i}" for i in range(8)]
    result = pd.DataFrame(embeddings, columns=embed_cols, index=df.index)
    result["raw_RBC_reconloss"] = recon_losses
    return result

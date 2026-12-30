"""Run one CPU training step and test inference on four independent artificial recordings."""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from counting_data import views
from train import network, settings, supervised_loss


def artificial_view(folder, rng, split, count):
    """Generate random inputs to exercise the reader. Labels have no physical meaning."""
    name = f"demo-{split}-{count}"
    # At 50 Hz, a fit recording also needs 60 s reserved for monitoring.
    seconds = 75 if split == "train" else 15
    samples = seconds * 50
    shape = (samples, 2, 1, 245)
    path = folder / f"{name}.h5"
    with h5py.File(path, "w") as handle:
        handle["timestamp_us"] = np.arange(samples, dtype=np.int64) * 20_000
        handle["phase"] = rng.uniform(-np.pi, np.pi, shape).astype(np.float32)
        handle["magnitude"] = rng.random(shape, dtype=np.float32)
    purpose = "fit" if split == "train" else "test"
    with h5py.File(path, "r") as handle:
        key, _, physical, _ = next(views(handle, name, purpose))
    if key != f"{name}-{split}-000" or physical.shape != (3, 400, 245):
        raise ValueError(f"Unexpected window or dimensions for {name}")
    return torch.from_numpy(physical).float()


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    counts = torch.tensor([1, 2])
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        batches = {}
        for split in ("train", "test"):
            batches[split] = torch.stack([
                artificial_view(folder, rng, split, count) for count in counts.tolist()
            ])

    # Use the conference-room model dimensions and a single update from scratch.
    cfg = settings("B", "bigru")
    model = network("B", "bigru")
    ordinal = nn.Linear(model.feature_dim, cfg["num_classes"] - 1)
    groups = model.get_param_groups(cfg["lr"], cfg["weight_decay"])
    groups.append(dict(params=ordinal.parameters(), lr=2 * cfg["lr"]))
    optimizer = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits, features = model(batches["train"], return_features=True)
    loss = supervised_loss(logits, features, counts - 1, ordinal, cfg)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        scores = model(batches["test"])
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite predictions")
        predicted = scores.argmax(dim=1) + 1
        mae = (predicted - counts).abs().float().mean()
    print("Synthetic pipeline check only. These values do not measure counting performance.")
    print(f"Training loss {loss.item():.4f}, predictions {predicted.tolist()}, MAE {mae.item():.3f}")


if __name__ == "__main__":
    main()

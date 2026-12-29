from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def balanced_weights(rows: list[dict]) -> np.ndarray:
    """Give each room/count cell equal mass, then each recording and window."""
    groups: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        groups[row["environment"], row["true_count"]][row["recording_id"]].append(index)
    require(bool(groups), "No rows for balanced weights")
    weights = np.zeros(len(rows), dtype=np.float64)
    for records in groups.values():
        for indices in records.values():
            weights[indices] = 1 / (len(groups) * len(records) * len(indices))
    require(np.isclose(weights.sum(), 1), "Weights do not sum to one")
    return weights


def sampling_schedule(rows: list[dict], seed: int, epochs: int, steps: int) -> np.ndarray:
    """Deterministic shared batches for all conditions: one row per room/count."""
    require(all(row["split"] == "train" for row in rows), "Sampler requires training rows")
    groups: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        groups[row["environment"], row["true_count"]][row["recording_id"]].append(index)
    require(len(groups) == 9, "Expected nine training room/count cells")
    rng = np.random.default_rng(seed)
    schedule = np.empty((epochs, steps, 9), dtype=np.int64)
    for epoch in range(epochs):
        for step in range(steps):
            for cell_index, cell in enumerate(sorted(groups)):
                records = groups[cell]
                recording = str(rng.choice(sorted(records)))
                schedule[epoch, step, cell_index] = rng.choice(records[recording])
    return schedule


def fit_feature_scaler(features: np.ndarray, rows: list[dict]) -> dict:
    require(all(row["split"] == "train" for row in rows), "Feature scaler requires training rows")
    require(
        features.ndim == 2 and len(features) == len(rows) and np.isfinite(features).all(),
        "Invalid training features",
    )
    values, weights = features.astype(np.float64), balanced_weights(rows)
    mean = np.average(values, axis=0, weights=weights)
    variance = np.average((values - mean) ** 2, axis=0, weights=weights)
    return {
        "fit_split": "train",
        "mean": mean.tolist(),
        "std": np.maximum(np.sqrt(variance), 1e-6).tolist(),
    }


def scale_features(features: np.ndarray, scaler: dict) -> np.ndarray:
    require(scaler["fit_split"] == "train", "Unexpected scaler fit split")
    mean, std = np.asarray(scaler["mean"]), np.asarray(scaler["std"])
    require(
        features.ndim == 2 and features.shape[1:] == mean.shape == std.shape and np.all(std > 0),
        "Feature/scaler shape or scale mismatch",
    )
    result = ((features.astype(np.float64) - mean) / std).astype(np.float32)
    require(np.isfinite(result).all(), "Nonfinite scaled features")
    return result


class FusionHeads(nn.Module):
    """Predict occupancy and positive counts 1/2 from frozen encoder features."""

    def __init__(self, short_dim: int, long_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.short_dim, self.long_dim = short_dim, long_dim
        self.shared = nn.Sequential(
            nn.Linear(short_dim + long_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.occupied = nn.Linear(hidden_dim, 1)
        self.count = nn.Linear(hidden_dim, 2)

    def forward(self, features: torch.Tensor, use_long: bool) -> tuple[torch.Tensor, torch.Tensor]:
        require(
            features.ndim == 2 and features.shape[1] == self.short_dim + self.long_dim,
            "Feature dimension differs from the heads",
        )
        if not use_long:
            features = torch.cat(
                (features[:, : self.short_dim], torch.zeros_like(features[:, self.short_dim :])),
                dim=1,
            )
        encoded = self.shared(features)
        return self.occupied(encoded).squeeze(-1), self.count(encoded)


def head_loss(
    occupied: torch.Tensor,
    counts: torch.Tensor,
    labels: torch.Tensor,
    condition: str,
    count_weight: float,
) -> torch.Tensor:
    require(condition in ("adapt_count", "joint_8s", "joint_8s_30s"), "Unknown training condition")
    require(bool(torch.all((labels >= 0) & (labels <= 2))), "Labels must be 0/1/2")
    positive, empty = labels > 0, labels == 0
    require(bool(positive.any() and empty.any()), "Balanced batch needs both occupancy classes")
    count_loss = F.cross_entropy(counts[positive], labels[positive] - 1)
    if condition == "adapt_count":
        return count_loss
    binary_loss = 0.5 * F.binary_cross_entropy_with_logits(
        occupied[empty], torch.zeros_like(occupied[empty])
    )
    binary_loss += 0.5 * F.binary_cross_entropy_with_logits(
        occupied[positive], torch.ones_like(occupied[positive])
    )
    return binary_loss + count_weight * count_loss


def joint_distribution(occupied: np.ndarray, conditional: np.ndarray) -> np.ndarray:
    occupied, conditional = np.asarray(occupied, np.float64), np.asarray(conditional, np.float64)
    require(
        occupied.shape == (len(conditional),) and conditional.ndim == 2, "Probability shapes differ"
    )
    require(
        np.isfinite(occupied).all() and np.isfinite(conditional).all(), "Nonfinite probabilities"
    )
    require(
        np.all((occupied >= 0) & (occupied <= 1))
        and np.all(conditional >= 0)
        and np.allclose(conditional.sum(axis=1), 1, atol=1e-6),
        "Invalid branch probabilities",
    )
    return np.concatenate(((1 - occupied)[:, None], occupied[:, None] * conditional), axis=1)


def macro_nll(probabilities: np.ndarray, rows: list[dict]) -> float:
    labels = np.asarray([row["true_count"] for row in rows])
    losses = -np.log(np.clip(probabilities[np.arange(len(rows)), labels], 1e-12, 1))
    return float(np.average(losses, weights=balanced_weights(rows)))

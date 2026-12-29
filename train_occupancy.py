"""Train the short-window occupancy classifier on one frozen counter."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

from counting_data import normalize
from grid_clock import _read_timestamp
from grid_pairs import paired_boundaries
from metrics import ROOT, rows
from models.occupancy import (
    FusionHeads,
    fit_feature_scaler,
    head_loss,
    joint_distribution,
    macro_nll,
    sampling_schedule,
    scale_features,
)
from train import load_state, network

CONFIG = json.loads((ROOT / "configs/occupancy.json").read_text())


def short_windows(handle, image):
    times = _read_timestamp(handle, "timestamp_ns")
    first, stop = np.searchsorted(times, [3, times[-1] - 2])
    phase = handle["phase"][first:stop, :, 0].astype(np.float32)
    mag = handle["magnitude"][first + 1 : stop, :, 0].astype(np.float32)
    relative = np.angle(np.exp(1j * (phase[:, 1] - phase[:, 0]))).astype(np.float32)
    pdr = np.abs(np.diff(np.unwrap(relative, axis=0), axis=0))
    aligned = times[first + 1 : stop]
    for pair in paired_boundaries(times, aligned):
        span = slice(pair["first"], pair["stop"])
        channels = [normalize(v[span]) for v in (pdr, mag[:, 0], mag[:, 1])]
        if image:
            rgb = np.clip(np.stack(channels, -1) * 255, 0, 255).astype(np.uint8)
            resized = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR)
            values = np.asarray(resized).transpose(2, 0, 1).astype(np.float32) / 255
        else:
            t = aligned[span]
            grid = pair["count_start_seconds"] + np.arange(400) / 50
            right = np.searchsorted(t, grid).clip(1, len(t) - 1)
            left = right - 1
            alpha = ((grid - t[left]) / (t[right] - t[left])).clip(0, 1)[:, None]
            values = (
                np.stack(
                    [
                        (v[left] * (1 - alpha) + v[right] * alpha).astype(np.float32)
                        for v in channels
                    ]
                )
                .astype(np.float16)
                .astype(np.float32)
            )
        yield values


@torch.no_grad()
def frozen_features(model, data_root, split, image, device):
    features, metadata = [], []
    for entry in rows(ROOT / "splits/occupancy.csv"):
        if entry["split"] != split:
            continue
        with h5py.File(data_root / (entry["recording"] + ".h5"), "r") as handle:
            batch = list(short_windows(handle, image))
        if len(batch) != int(entry["endpoints"]):
            raise ValueError(f"Grid mismatch: {entry['recording']}")
        for start in range(0, len(batch), 32):
            x = torch.from_numpy(np.stack(batch[start : start + 32])).to(device)
            logits, pooled = model(x, return_features=True)
            torch.testing.assert_close(model.head(pooled), logits)
            features.append(pooled.cpu().numpy())
        metadata.extend(
            [
                dict(
                    split=split,
                    recording_id=entry["recording"],
                    environment=entry["room"],
                    true_count=int(entry["count"]),
                )
                for _ in batch
            ]
        )
    return np.concatenate(features), metadata


def scaled(values, scaler, device):
    # The 8 s control keeps the same width as the paired classifier.
    tensor = torch.from_numpy(scale_features(values, scaler)).to(device)
    return torch.nn.functional.pad(tensor, (0, CONFIG["head"]["long_dim"]))


@torch.no_grad()
def predict(heads, values):
    heads.eval()
    occupied, positive = heads(values, use_long=False)
    return joint_distribution(occupied.sigmoid().cpu().numpy(), positive.softmax(1).cpu().numpy())


def run(args):
    device = torch.device(args.device)
    counter_seed = CONFIG["count_seeds_by_index"][CONFIG["head_seeds"].index(args.seed)]
    counter = network(args.env, args.model)
    counter.load_state_dict(load_state(args.checkpoint, args.env, args.model, counter_seed))
    counter.to(device).eval().requires_grad_(False)

    def extract(split):
        return frozen_features(counter, args.data, split, args.model == "cnn", device)

    train, metadata = extract("train")
    dev, dev_rows = extract("development")
    scaler = fit_feature_scaler(train, metadata)
    x, validation = scaled(train, scaler, device), scaled(dev, scaler, device)
    y = torch.tensor([r["true_count"] for r in metadata], device=device)
    config, opt, head = CONFIG["training"], CONFIG["optimizer"], CONFIG["head"]
    schedule = sampling_schedule(metadata, args.seed, config["epochs"], config["steps_per_epoch"])
    torch.manual_seed(args.seed)
    heads = FusionHeads(train.shape[1], head["long_dim"], head["hidden_dim"], head["dropout"]).to(
        device
    )
    optimizer = torch.optim.AdamW(
        heads.parameters(), lr=opt["learning_rate"], weight_decay=opt["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    best = None
    for epoch, batches in enumerate(schedule, 1):
        heads.train()
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            binary, counts = heads(x[indices], use_long=False)
            loss = head_loss(binary, counts, y[indices], "joint_8s", config["count_loss_weight"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                heads.parameters(), opt["gradient_clip_norm"], error_if_nonfinite=True
            )
            optimizer.step()
        score = macro_nll(predict(heads, validation), dev_rows)
        if not np.isfinite(score):
            raise ValueError("Nonfinite development score")
        if best is None or score < best["score"]:
            best = dict(epoch=epoch, score=score, state=deepcopy(heads.state_dict()))
        scheduler.step()
    heads.load_state_dict(best["state"])
    test, _ = extract("final_test")
    probabilities = predict(heads, scaled(test, scaler, device))
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, probability=probabilities, epoch=best["epoch"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("env", choices=["A", "B"])
    parser.add_argument("model", choices=["cnn", "bigru", "transformer"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=CONFIG["head_seeds"], default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not (ROOT / "splits/occupancy.csv").is_file():
        parser.error("Occupancy training requires the separate splits/occupancy.csv manifest.")
    run(args)

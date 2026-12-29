"""Reference fitting and inference for paired RGB and physical-axis inputs."""

import argparse
from collections import Counter
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from models.csi_physical_factorized import (
    CSIPhysicalFactorizedCNN,
    CSIPhysicalFactorizedTransformer,
)
from models.csi_physical_sequence_mixers import CSIPhysicalFrequencyBiGRU
from models.image import CNNNoTransformer
from models.amplitude import AmplitudeComponent, CONDITIONS
from models.masking import PhysicalAxisSpecAugment, SpecAugmentTransform
from models.schedule import cosine_warmup_scheduler

ROOT = Path(__file__).resolve().parent
NETWORKS = {
    "stem": CSIPhysicalFactorizedCNN,
    "bigru": CSIPhysicalFrequencyBiGRU,
    "transformer": CSIPhysicalFactorizedTransformer,
}


def settings(env, model):
    return json.loads((ROOT / f"configs/{env}_{model}.json").read_text())


def network(env, model, pretrained=False):
    cfg = settings(env, model)
    if model == "cnn":
        return CNNNoTransformer(
            cfg["num_classes"], pretrain_cnn="resnet18" if pretrained else "resnet18_random"
        )
    return NETWORKS[model](**cfg)


class Inputs(Dataset):
    def __init__(self, cache, env, model, split, component="full"):
        self.component = component
        self.cache = cache
        self.model = model
        with (ROOT / "splits/windows.csv").open() as f:
            self.records = [
                r for r in csv.DictReader(f) if r["environment"] == env and r["split"] == split
            ]
        self.training = split == "train" and model != "stem"
        self.image_aug = transforms.Compose(
            [transforms.ColorJitter(0.2, 0.2, 0.2, 0.05), SpecAugmentTransform()]
        )
        cfg = settings(env, model)
        self.mask = PhysicalAxisSpecAugment(
            time_mask_ratio=cfg.get("spec_time_mask_ratio", 0.1),
            freq_mask_ratio=cfg.get("spec_freq_mask_ratio", 0.15),
            p=cfg.get("spec_p", 0.5),
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with np.load(self.cache / (row["window"] + ".npz")) as item:
            image = transforms.functional.to_tensor(item["image"])
            physical = torch.from_numpy(item["physical"]).float()
            if self.component == "raw_mean":
                physical[1:] = torch.from_numpy(item["raw_mean"]).float()
            elif self.component != "full":
                physical = AmplitudeComponent(self.component)(physical)
        label = int(row["count"]) - 1
        if self.model == "stem":
            return physical, image, label
        if self.model == "cnn":
            return (self.image_aug(image) if self.training else image), label
        return (self.mask(physical) if self.training else physical), label


def supervised_loss(logits, features, labels, ordinal, cfg):
    threshold = torch.arange(1, cfg["num_classes"], device=labels.device)
    target = (labels[:, None] >= threshold).float()
    ce = F.cross_entropy(logits, labels, label_smoothing=cfg["label_smoothing"])
    alpha = cfg["ordinal_alpha"]
    return alpha * ce + (1 - alpha) * F.binary_cross_entropy_with_logits(ordinal(features), target)


def transfer_loss(student, teacher, physical, image, labels, objective, cfg):
    target = None
    if teacher is not None:
        with torch.no_grad():
            target_logits, target = teacher(image, return_features=True)
    with torch.autocast(device_type="cuda", enabled=physical.is_cuda):
        features = student.stem_pooled_features(physical)
        if objective == "labels":
            return F.cross_entropy(student.head(features), labels)
        loss = (1 - F.cosine_similarity(features, target, dim=-1)).mean()
        if objective == "feature":
            return loss
        temperature = cfg["temperature"]
        kl = F.kl_div(
            F.log_softmax(teacher.head(features) / temperature, dim=-1),
            F.softmax(target_logits / temperature, dim=-1),
            reduction="batchmean",
        )
        return cfg["feature_weight"] * loss + cfg["logit_weight"] * kl * temperature**2


def load_state(path, env, model, seed):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data["environment"], data["model"], data["seed"]) != (env, model, seed):
        raise ValueError(f"Checkpoint does not match requested model, room and seed: {path}")
    return data["state"]


def fit(args):
    device = torch.device(args.device)
    cfg = settings(args.env, args.model)
    stem = args.model == "stem"
    model = network(args.env, args.model, pretrained=args.model == "cnn").to(device)
    teacher = None
    data = Inputs(args.cache, args.env, args.model, "train", args.component)
    counts = Counter(row["count"] for row in data.records)
    weights = [counts[row["count"]] ** (-cfg["class_balanced_power"]) for row in data.records]
    generator = torch.Generator().manual_seed(args.seed) if stem else None
    sampler = WeightedRandomSampler(weights, len(data), generator=generator)
    loader = DataLoader(data, batch_size=cfg["batch_size"], sampler=sampler)
    if stem:
        prefixes = tuple(settings(args.env, "bigru")["init_load_prefixes"])
        if args.objective != "labels":
            teacher = network(args.env, "cnn")
            teacher.load_state_dict(load_state(args.initialize, args.env, "cnn", args.seed))
            teacher.to(device).eval().requires_grad_(False)
        for name, param in model.named_parameters():
            param.requires_grad_(
                name.startswith(prefixes)
                or (name.startswith("head.") and args.objective == "labels")
            )
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        schedule = cosine_warmup_scheduler(
            optimizer, cfg["epochs"] * len(loader), cfg["warmup_epochs"] * len(loader)
        )
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    else:
        if args.initialize:
            state = load_state(args.initialize, args.env, "stem", args.seed)
            base = model.state_dict()
            expected = {k for k in base if k.startswith(tuple(cfg["init_load_prefixes"]))}
            if set(state) != expected:
                raise ValueError("Transferred stem parameter set differs")
            base.update(state)
            model.load_state_dict(base)
        ordinal = nn.Linear(model.feature_dim, cfg["num_classes"] - 1).to(device)
        groups = model.get_param_groups(cfg["lr"], cfg["weight_decay"])
        groups.append(dict(params=ordinal.parameters(), lr=2 * cfg["lr"]))
        optimizer = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        warmup = cfg["warmup_epochs"]
        linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, cfg["epochs"] - warmup, eta_min=1e-6
        )
        schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], [warmup])

    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if stem:
                physical, image, labels = (v.to(device) for v in batch)
                loss = transfer_loss(model, teacher, physical, image, labels, args.objective, cfg)
            else:
                x, y = (v.to(device) for v in batch)
                logits, features = model(x, return_features=True)
                loss = supervised_loss(logits, features, y, ordinal, cfg)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            if stem:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, cfg["grad_clip"], error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
            else:
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
        if not stem:
            schedule.step()
        print(f"Epoch {epoch+1}: mean batch loss {np.mean(losses):.5f}", flush=True)
    state = model.state_dict()
    if stem:
        state = {k: v for k, v in state.items() if k.startswith(prefixes)}
    torch.save(
        dict(
            environment=args.env,
            model=args.model,
            seed=args.seed,
            state=state,
            component=args.component,
            objective=args.objective if stem else None,
        ),
        args.output,
    )


@torch.no_grad()
def evaluate(args):
    model = network(args.env, args.model)
    model.load_state_dict(load_state(args.evaluate, args.env, args.model, args.seed))
    model.to(args.device).eval()
    component = torch.load(args.evaluate, map_location="cpu", weights_only=True)["component"]
    data = Inputs(args.cache, args.env, args.model, "test", component)
    probabilities = [
        model(x.to(args.device)).softmax(1).cpu().numpy()
        for x, _ in DataLoader(data, batch_size=32)
    ]
    np.savez_compressed(
        args.output,
        probability=np.concatenate(probabilities),
        window=[r["window"] for r in data.records],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("env", choices=list("AB"))
    parser.add_argument("model", choices=["cnn", *NETWORKS])
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--component", choices=[*CONDITIONS, "raw_mean"], default="full")
    parser.add_argument("--seed", type=int, choices=[42, 123, 456, 789, 1024], default=42)
    parser.add_argument("--objective", choices=["joint", "feature", "labels"], default="joint")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--initialize", type=Path)
    inputs.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    if not (ROOT / "splits/windows.csv").is_file():
        parser.error("Counting requires the separate splits/windows.csv manifest.")
    if args.component != "full" and (args.model in ("cnn", "stem") or args.evaluate):
        parser.error("Choose the input intervention when fitting an encoder")
    if args.output.exists():
        parser.error("Choose a new output file")
    if args.model == "stem" and (
        args.evaluate or bool(args.initialize) != (args.objective != "labels")
    ):
        parser.error("Stem training requires a CNN checkpoint except for the labels objective")
    if args.model == "cnn" and args.initialize:
        parser.error("The CNN starts from ImageNet weights")
    if args.evaluate and args.output.suffix != ".npz":
        parser.error("Test predictions require an .npz path")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.evaluate:
        evaluate(args)
    else:
        fit(args)

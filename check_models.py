"""Offline synthetic CPU checks. No training data or downloaded weights required."""

import torch
from torch import nn

from train import network, settings, supervised_loss, transfer_loss
from models.occupancy import FusionHeads, head_loss

torch.set_num_threads(2)
torch.manual_seed(42)


def verify():
    images = torch.rand(2, 3, 224, 224)
    physical = torch.rand(2, 3, 400, 245)
    labels = torch.tensor([0, 1])
    for env, classes in (("A", 33), ("B", 16)):
        for name in ("cnn", "bigru", "transformer"):
            model = network(env, name)
            cfg = settings(env, name)
            model.get_param_groups(cfg["lr"], cfg["weight_decay"])
            output, features = model(images if name == "cnn" else physical, return_features=True)
            assert output.shape == (2, classes)
            torch.testing.assert_close(output, model.head(features))
            ordinal = nn.Linear(model.feature_dim, classes - 1)
            loss = supervised_loss(output, features, labels, ordinal, cfg)
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(ordinal.weight.grad).all()
            assert torch.isfinite(next(model.parameters()).grad).all()
            if name == "cnn":
                teacher = model.eval().requires_grad_(False)
            print(env, name, output.shape)
        stem = network(env, "stem")
        prefixes = tuple(settings(env, "bigru")["init_load_prefixes"])
        for model_type in ("bigru", "transformer"):
            reference = network(env, model_type).state_dict()
            for key, tensor in stem.state_dict().items():
                if key.startswith(prefixes):
                    assert tensor.shape == reference[key].shape
        for objective in ("joint", "feature", "labels"):
            loss = transfer_loss(
                stem,
                teacher if objective != "labels" else None,
                physical,
                images,
                labels,
                objective,
                settings(env, "stem"),
            )
            loss.backward()
            assert (
                torch.isfinite(loss) and torch.isfinite(next(stem.pdr_stem.parameters()).grad).all()
            )
    heads = FusionHeads(256, 32, 128, 0.1).eval()
    inputs = torch.randn(3, 288)
    occupied, counts = heads(inputs, False)
    inputs[:, 256:] = 100
    torch.testing.assert_close(heads(inputs, False), (occupied, counts))
    loss = head_loss(occupied, counts, torch.tensor([0, 1, 2]), "joint_8s", 1.0)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(heads.count.weight.grad).all()
    print("Finite model, transfer and occupancy losses and gradients.")


if __name__ == "__main__":
    verify()

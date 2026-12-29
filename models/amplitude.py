import torch

CONDITIONS = ("full", "mean_only", "temporal_only", "none")


class AmplitudeComponent:
    """Select one differential component without clipping or renormalization."""

    def __init__(self, condition: str):
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown amplitude condition: {condition}")
        self.condition = condition

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 3 or tensor.shape[0] != 3 or tensor.shape[1] < 2 or tensor.shape[2] < 1:
            raise ValueError(f"Expected [3, at least 2 times, tones], got {tuple(tensor.shape)}")
        if not torch.is_floating_point(tensor) or not torch.isfinite(tensor).all():
            raise ValueError("Finite floating point input is required")
        if self.condition == "full":
            return tensor.clone()
        common = (tensor[1:2] + tensor[2:3]) / 2
        if self.condition == "none":
            return torch.cat((tensor[0:1], common, common), dim=0)
        difference = (tensor[1:2] - tensor[2:3]) / 2
        mean_difference = difference.mean(dim=1, keepdim=True)
        selected = (
            mean_difference if self.condition == "mean_only" else difference - mean_difference
        )
        return torch.cat((tensor[0:1], common + selected, common - selected), dim=0)

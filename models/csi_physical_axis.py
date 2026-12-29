from __future__ import annotations
from typing import Literal
import torch
import torch.nn as nn
from .base import BaseModel
from .csi_frequency_transformer import FrequencyTransformerBlock


def _make_normalization(
    channels: int,
    norm_type: Literal["batch", "group"],
    norm_groups: int,
) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    if norm_type != "group":
        raise ValueError("norm_type must be 'batch' or 'group'")
    if norm_groups < 1 or channels % norm_groups != 0:
        raise ValueError(f"norm_groups={norm_groups} must divide channels={channels}")
    return nn.GroupNorm(norm_groups, channels)


class PhysicalResidualBlock(nn.Module):
    """Compute-efficient separable block with anisotropic downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        norm_type: Literal["batch", "group"] = "batch",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.depthwise1 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(5, 3),
            stride=stride,
            padding=(2, 1),
            groups=in_channels,
            bias=False,
        )
        self.pointwise1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = _make_normalization(out_channels, norm_type, norm_groups)
        self.activation = nn.GELU()
        self.depthwise2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            groups=out_channels,
            bias=False,
        )
        self.pointwise2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = _make_normalization(out_channels, norm_type, norm_groups)
        self.shortcut = (
            nn.Identity()
            if stride == (1, 1) and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                _make_normalization(out_channels, norm_type, norm_groups),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.activation(self.bn1(self.pointwise1(self.depthwise1(x))))
        x = self.bn2(self.pointwise2(self.depthwise2(x)))
        return self.activation(x + residual)

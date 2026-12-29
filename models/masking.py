import numpy as np
import random
import torch
import torch.nn.functional as F


class SpecAugmentTransform:

    def __init__(
        self,
        time_mask_ratio: float = 0.10,
        freq_mask_ratio: float = 0.15,
        n_time_masks: int = 1,
        n_freq_masks: int = 1,
        p: float = 0.5,
    ):
        self.time_mask_ratio = time_mask_ratio
        self.freq_mask_ratio = freq_mask_ratio
        self.n_time_masks = n_time_masks
        self.n_freq_masks = n_freq_masks
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        _, H, W = img.shape

        for _ in range(self.n_time_masks):
            mask_len = max(1, int(W * self.time_mask_ratio))
            t0 = random.randint(0, W - mask_len)
            img[:, :, t0 : t0 + mask_len] = 0.0

        for _ in range(self.n_freq_masks):
            mask_len = max(1, int(H * self.freq_mask_ratio))
            f0 = random.randint(0, H - mask_len)
            img[:, f0 : f0 + mask_len, :] = 0.0
        return img

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"time={self.time_mask_ratio:.0%}×{self.n_time_masks}, "
            f"freq={self.freq_mask_ratio:.0%}×{self.n_freq_masks}, p={self.p})"
        )


class PhysicalAxisSpecAugment:
    """Contiguous masking for tensors laid out as ``(C, time, frequency)``."""

    def __init__(
        self,
        time_mask_ratio: float = 0.10,
        freq_mask_ratio: float = 0.15,
        n_time_masks: int = 1,
        n_freq_masks: int = 1,
        p: float = 0.5,
    ):
        self.time_mask_ratio = float(time_mask_ratio)
        self.freq_mask_ratio = float(freq_mask_ratio)
        self.n_time_masks = int(n_time_masks)
        self.n_freq_masks = int(n_freq_masks)
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 3:
            raise ValueError(f"Expected (C,T,F), received {tuple(tensor.shape)}")
        if random.random() > self.p:
            return tensor
        tensor = tensor.clone()
        _, time_steps, frequencies = tensor.shape
        for _ in range(self.n_time_masks):
            width = max(1, int(time_steps * self.time_mask_ratio))
            start = random.randint(0, time_steps - width)
            tensor[:, start : start + width, :] = 0.0
        for _ in range(self.n_freq_masks):
            width = max(1, int(frequencies * self.freq_mask_ratio))
            start = random.randint(0, frequencies - width)
            tensor[:, :, start : start + width] = 0.0
        return tensor

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(time={self.time_mask_ratio:.0%}x{self.n_time_masks}, "
            f"freq={self.freq_mask_ratio:.0%}x{self.n_freq_masks}, p={self.p})"
        )

import torch
import torch.nn as nn
from typing import Optional, Literal


class CNNPatchEmbed(nn.Module):

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 256,
        img_size: int = 224,
        pretrain: Optional[Literal["resnet18", "resnet34"]] = None,
        freeze_pretrain: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.img_size = img_size

        if pretrain is not None:

            self._build_from_pretrain(pretrain, embed_dim, freeze_pretrain)
        else:

            self._build_from_scratch(in_channels, embed_dim)

        self.num_patches = (img_size // 16) ** 2
        self.patch_size = img_size // 14  # 16

    def _build_from_scratch(self, in_channels: int, embed_dim: int):
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.proj = nn.Conv2d(256, embed_dim, kernel_size=1) if embed_dim != 256 else nn.Identity()
        self.norm = nn.LayerNorm(embed_dim)

    def _build_from_pretrain(self, pretrain: str, embed_dim: int, freeze: bool):
        import torchvision.models as models

        if pretrain in ("resnet18", "resnet18_random"):
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrain == "resnet18" else None
            )
            out_channels = 256
        elif pretrain == "resnet34":
            backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            out_channels = 256
        else:
            raise ValueError(f"Unsupported pretrain model: {pretrain}")

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )

        if freeze:
            for param in self.stem.parameters():
                param.requires_grad = False

        self.proj = (
            nn.Conv2d(out_channels, embed_dim, kernel_size=1)
            if embed_dim != out_channels
            else nn.Identity()
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.stem(x)  # (B, 256, 14, 14)
        x = self.proj(x)  # (B, embed_dim, 14, 14)

        B, C, H, W = x.shape
        x = x.flatten(2)  # (B, embed_dim, 196)
        x = x.transpose(1, 2)  # (B, 196, embed_dim)

        x = self.norm(x)

        return x

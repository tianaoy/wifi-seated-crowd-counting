from __future__ import annotations
from typing import Literal
import torch
import torch.nn as nn
from .base import BaseModel
from .components.transformer import DropPath
from .csi_frequency_transformer import (
    FrequencyConvFFN,
    FrequencyTransformerBlock,
)
from .csi_physical_axis import PhysicalResidualBlock, _make_normalization


class SingleModalityStem(nn.Module):
    """Encode one physical variable without pre-token channel mixing."""

    def __init__(
        self,
        embed_dim: int,
        time_bins: int,
        norm_type: Literal["batch", "group"] = "batch",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                1,
                32,
                kernel_size=(9, 5),
                stride=(4, 1),
                padding=(4, 2),
                bias=False,
            ),
            _make_normalization(32, norm_type, norm_groups),
            nn.GELU(),
            PhysicalResidualBlock(
                32,
                48,
                stride=(2, 2),
                norm_type=norm_type,
                norm_groups=norm_groups,
            ),
            PhysicalResidualBlock(
                48,
                96,
                stride=(2, 2),
                norm_type=norm_type,
                norm_groups=norm_groups,
            ),
            PhysicalResidualBlock(
                96,
                embed_dim,
                stride=(1, 2),
                norm_type=norm_type,
                norm_groups=norm_groups,
            ),
            nn.AdaptiveAvgPool2d((time_bins, 31)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected one-channel (B,1,T,F), received {tuple(x.shape)}")
        return self.layers(x)


class SequenceSelfAttention(nn.Module):
    """Multi-head self-attention without an artificial modality ordering."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_dropout: float,
        proj_dropout: float,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by " f"num_heads={num_heads}"
            )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_dropout = nn.Dropout(proj_dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(
                batch,
                tokens,
                3,
                self.num_heads,
                self.head_dim,
            )
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv.unbind(0)
        weights = ((query @ key.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        attended = self.attn_dropout(weights) @ value
        attended = attended.transpose(1, 2).reshape(batch, tokens, channels)
        output = self.proj_dropout(self.proj(attended))
        if return_attn:
            return output, weights
        return output


class ModalityTransformerBlock(nn.Module):
    """Attention over PDR, magnitude-A, and magnitude-B at one T/F cell."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attn_dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = SequenceSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FrequencyConvFFN(embed_dim, mlp_ratio, dropout)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attn:
            attended, weights = self.attention(self.norm1(x), return_attn=True)
        else:
            attended = self.attention(self.norm1(x))
            weights = None
        x = x + self.drop_path1(attended)
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        if return_attn:
            return x, weights
        return x


class AxisConvMixerBlock(nn.Module):
    """Parameter-matched local-axis control for one attention block."""

    def __init__(
        self,
        embed_dim: int,
        mlp_ratio: float,
        kernel_size: int,
        dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        attention_width = embed_dim * 2
        self.norm1 = nn.LayerNorm(embed_dim)
        self.depthwise = nn.Conv1d(
            embed_dim,
            embed_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=embed_dim,
        )
        self.channel_mixer = nn.Sequential(
            nn.Linear(embed_dim, attention_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(attention_width, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FrequencyConvFFN(embed_dim, mlp_ratio, dropout)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.norm1(x)
        mixed = self.depthwise(mixed.transpose(1, 2)).transpose(1, 2)
        mixed = self.channel_mixer(mixed)
        x = x + self.drop_path1(mixed)
        return x + self.drop_path2(self.ffn(self.norm2(x)))


class TemporalLocalMixer(nn.Module):
    """Shared local temporal residual block over four coarse segments."""

    def __init__(self, embed_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.depthwise = nn.Conv1d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1,
            groups=embed_dim,
        )
        self.pointwise = nn.Linear(embed_dim, embed_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.depthwise(x.transpose(1, 2)).transpose(1, 2)
        x = self.dropout(self.pointwise(self.activation(x)))
        return residual + x


class _CSIPhysicalFactorizedBase(BaseModel):
    num_modalities = 3
    num_frequency_tokens = 31

    def __init__(
        self,
        num_classes: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attn_dropout: float,
        drop_path_rate: float,
        pool_type: Literal["avg", "max"],
        time_bins: int,
        norm_type: Literal["batch", "group"],
        norm_groups: int,
    ) -> None:
        super().__init__()
        if depth != 1:
            raise ValueError("Stage-2B fixes depth=1; depth searches are not allowed")
        if pool_type not in {"avg", "max"}:
            raise ValueError("pool_type must be 'avg' or 'max'")
        if time_bins != 4:
            raise ValueError("Stage-2B fixes time_bins=4; time-bin searches are not allowed")
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.drop_path_rate = drop_path_rate
        self.pool_type = pool_type
        self.time_bins = time_bins
        self.norm_type = norm_type
        self.norm_groups = norm_groups

        self.pdr_stem = SingleModalityStem(
            embed_dim,
            time_bins,
            norm_type=norm_type,
            norm_groups=norm_groups,
        )
        self.magnitude_stem = SingleModalityStem(
            embed_dim,
            time_bins,
            norm_type=norm_type,
            norm_groups=norm_groups,
        )
        self.modality_embedding = nn.Parameter(torch.empty(2, embed_dim))
        self.antenna_embedding = nn.Parameter(torch.empty(2, embed_dim))
        self.time_embedding = nn.Parameter(torch.empty(time_bins, embed_dim))
        self.frequency_embedding = nn.Parameter(torch.empty(self.num_frequency_tokens, embed_dim))
        self.token_norm = nn.LayerNorm(embed_dim)
        self.temporal_mixer = TemporalLocalMixer(embed_dim, dropout)
        self.final_norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes),
        )
        self._init_common_weights()

    @property
    def required_input_format(self) -> str:
        return "physical_axis"

    @property
    def feature_dim(self) -> int:
        return self.embed_dim

    def _init_common_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for embedding in (
            self.modality_embedding,
            self.antenna_embedding,
            self.time_embedding,
            self.frequency_embedding,
        ):
            nn.init.trunc_normal_(embedding, std=0.02)

    def _init_axis_weights(self, modules: nn.Module) -> None:
        for module in modules.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def stem_feature_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected (B,3,T,F), received {tuple(x.shape)}")
        pdr = self.pdr_stem(x[:, 0:1])
        magnitudes = self.magnitude_stem(torch.cat((x[:, 1:2], x[:, 2:3]), dim=0))
        magnitude_a, magnitude_b = magnitudes.chunk(2, dim=0)
        return pdr, magnitude_a, magnitude_b

    def factorized_tokens(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.stem_feature_maps(x)
        grid = torch.stack(maps, dim=1).permute(0, 3, 4, 1, 2)
        identity = torch.stack(
            (
                self.modality_embedding[0],
                self.modality_embedding[1] + self.antenna_embedding[0],
                self.modality_embedding[1] + self.antenna_embedding[1],
            ),
            dim=0,
        )
        grid = grid + identity[None, None, None, :, :]
        grid = grid + self.time_embedding[None, :, None, None, :]
        grid = grid + self.frequency_embedding[None, None, :, None, :]
        return self.token_norm(grid)

    def stem_pooled_features(self, x: torch.Tensor) -> torch.Tensor:
        """Pool the architecture-independent physical stem representation."""
        return self.factorized_tokens(x).mean(dim=(1, 2, 3))

    def _temporal_pool(self, x: torch.Tensor) -> torch.Tensor:
        batch, time_bins, frequency_tokens, channels = x.shape
        x = x.permute(0, 2, 1, 3).reshape(
            batch * frequency_tokens,
            time_bins,
            channels,
        )
        x = self.final_norm(self.temporal_mixer(x))
        x = x.reshape(
            batch,
            frequency_tokens,
            time_bins,
            channels,
        )
        flat = x.reshape(batch, frequency_tokens * time_bins, channels)
        if self.pool_type == "avg":
            return flat.mean(dim=1)
        return flat.max(dim=1).values

    def get_param_groups(self, base_lr: float, weight_decay: float) -> list[dict]:
        stem = list(self.pdr_stem.parameters())
        stem.extend(self.magnitude_stem.parameters())
        common = [
            self.modality_embedding,
            self.antenna_embedding,
            self.time_embedding,
            self.frequency_embedding,
        ]
        common.extend(self.token_norm.parameters())
        common.extend(self.temporal_mixer.parameters())
        common.extend(self.final_norm.parameters())
        axis = list(self.modality_mixer.parameters())
        axis.extend(self.frequency_mixer.parameters())
        return [
            {
                "params": stem,
                "lr": base_lr * 0.8,
                "weight_decay": weight_decay,
            },
            {
                "params": axis + common,
                "lr": base_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": list(self.head.parameters()),
                "lr": base_lr * 2.0,
                "weight_decay": weight_decay,
            },
        ]


class CSIPhysicalFactorizedCNN(_CSIPhysicalFactorizedBase):
    """Matched local-convolution control for the factorized Transformer."""

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        depth: int = 1,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        pool_type: Literal["avg", "max"] = "avg",
        time_bins: int = 4,
        norm_type: Literal["batch", "group"] = "batch",
        norm_groups: int = 8,
        **_ignored,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            drop_path_rate=drop_path_rate,
            pool_type=pool_type,
            time_bins=time_bins,
            norm_type=norm_type,
            norm_groups=norm_groups,
        )
        self.modality_mixer = AxisConvMixerBlock(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            kernel_size=3,
            dropout=dropout,
            drop_path=drop_path_rate,
        )
        self.frequency_mixer = AxisConvMixerBlock(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            kernel_size=7,
            dropout=dropout,
            drop_path=drop_path_rate,
        )
        self._init_axis_weights(self.modality_mixer)
        self._init_axis_weights(self.frequency_mixer)

    @property
    def model_name(self) -> str:
        return "csi_physical_factorized_cnn"

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a physical-axis window before the task-specific head."""
        grid = self.factorized_tokens(x)
        batch, time_bins, frequency_tokens, modalities, channels = grid.shape
        modality_tokens = grid.reshape(
            batch * time_bins * frequency_tokens,
            modalities,
            channels,
        )
        modality_tokens = self.modality_mixer(modality_tokens)
        frequency_grid = modality_tokens.mean(dim=1).reshape(
            batch,
            time_bins,
            frequency_tokens,
            channels,
        )
        frequency_grid = self.frequency_mixer(
            frequency_grid.reshape(
                batch * time_bins,
                frequency_tokens,
                channels,
            )
        ).reshape(batch, time_bins, frequency_tokens, channels)
        return self._temporal_pool(frequency_grid)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        features = self.forward_features(x)
        logits = self.head(features)
        return (logits, features) if return_features else logits


class CSIPhysicalFactorizedTransformer(_CSIPhysicalFactorizedBase):
    """Factorized channel-then-frequency attention on physical CSI axes."""

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        depth: int = 1,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        pool_type: Literal["avg", "max"] = "avg",
        time_bins: int = 4,
        norm_type: Literal["batch", "group"] = "batch",
        norm_groups: int = 8,
        **_ignored,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            drop_path_rate=drop_path_rate,
            pool_type=pool_type,
            time_bins=time_bins,
            norm_type=norm_type,
            norm_groups=norm_groups,
        )
        self.modality_mixer = ModalityTransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            drop_path=drop_path_rate,
        )
        self.frequency_mixer = FrequencyTransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            max_tokens=self.num_frequency_tokens,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            drop_path=drop_path_rate,
        )
        self._init_axis_weights(self.modality_mixer)
        self._init_axis_weights(self.frequency_mixer)

    @property
    def model_name(self) -> str:
        return "csi_physical_factorized_transformer"

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple:
        grid = self.factorized_tokens(x)
        batch, time_bins, frequency_tokens, modalities, channels = grid.shape
        modality_tokens = grid.reshape(
            batch * time_bins * frequency_tokens,
            modalities,
            channels,
        )
        if return_attn:
            modality_tokens, modality_attention = self.modality_mixer(
                modality_tokens,
                return_attn=True,
            )
        else:
            modality_tokens = self.modality_mixer(modality_tokens)
            modality_attention = None
        frequency_grid = modality_tokens.mean(dim=1).reshape(
            batch,
            time_bins,
            frequency_tokens,
            channels,
        )
        frequency_tokens_flat = frequency_grid.reshape(
            batch * time_bins,
            frequency_tokens,
            channels,
        )
        if return_attn:
            frequency_tokens_flat, frequency_attention = self.frequency_mixer(
                frequency_tokens_flat,
                return_attn=True,
            )
        else:
            frequency_tokens_flat = self.frequency_mixer(frequency_tokens_flat)
            frequency_attention = None
        frequency_grid = frequency_tokens_flat.reshape(
            batch,
            time_bins,
            frequency_tokens,
            channels,
        )
        features = self._temporal_pool(frequency_grid)
        logits = self.head(features)
        outputs = (logits,)
        if return_features:
            outputs += (features,)
        if return_attn:
            attention = {
                "modality": modality_attention.reshape(
                    batch,
                    time_bins,
                    frequency_tokens,
                    self.num_heads,
                    modalities,
                    modalities,
                ),
                "frequency": frequency_attention.reshape(
                    batch,
                    time_bins,
                    self.num_heads,
                    frequency_tokens,
                    frequency_tokens,
                ),
            }
            outputs += (attention,)
        return outputs[0] if len(outputs) == 1 else outputs

    def get_attention_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        _, attention = self.forward(x, return_attn=True)
        return attention

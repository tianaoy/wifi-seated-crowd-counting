from __future__ import annotations
from typing import Literal
import torch
import torch.nn as nn
from .components.transformer import DropPath
from .csi_frequency_transformer import FrequencyConvFFN
from .csi_physical_factorized import (
    AxisConvMixerBlock,
    ModalityTransformerBlock,
    _CSIPhysicalFactorizedBase,
)


def _token_mlp(
    embed_dim: int,
    mlp_ratio: float,
    dropout: float,
) -> nn.Sequential:
    hidden_dim = int(embed_dim * mlp_ratio)
    return nn.Sequential(
        nn.Linear(embed_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, embed_dim),
        nn.Dropout(dropout),
    )


class FrequencyTokenMLPMixerBlock(nn.Module):
    """Parameter-matched per-token MLP control with no token mixing."""

    def __init__(
        self,
        embed_dim: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.mlp1 = _token_mlp(embed_dim, mlp_ratio, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp2 = _token_mlp(embed_dim, mlp_ratio, dropout)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.mlp1(self.norm1(x)))
        return x + self.drop_path2(self.mlp2(self.norm2(x)))


class FrequencyTCNResidualBlock(nn.Module):
    """One residual depthwise-separable block over frequency tokens."""

    def __init__(
        self,
        embed_dim: int,
        dilation: int,
        dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(embed_dim)
        self.depthwise = nn.Conv1d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=embed_dim,
        )
        self.activation = nn.GELU()
        self.pointwise = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.norm(x).transpose(1, 2)
        mixed = self.depthwise(mixed).transpose(1, 2)
        mixed = self.dropout(self.pointwise(self.activation(mixed)))
        return x + self.drop_path(mixed)


class FrequencyTCNMixerBlock(nn.Module):
    """Three-block residual TCN over 31 frequency tokens."""

    dilations = (1, 2, 4)

    def __init__(
        self,
        embed_dim: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            FrequencyTCNResidualBlock(
                embed_dim=embed_dim,
                dilation=dilation,
                dropout=dropout,
                drop_path=drop_path,
            )
            for dilation in self.dilations
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FrequencyConvFFN(embed_dim, mlp_ratio, dropout)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x + self.drop_path2(self.ffn(self.norm2(x)))


class FrequencyBiGRUMixerBlock(nn.Module):
    """Single-layer GRU over ordered frequency tokens."""

    def __init__(
        self,
        embed_dim: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
        hidden_dim: int | None = None,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or embed_dim // 2
        if hidden_dim <= 0:
            raise ValueError("GRU hidden_dim must be positive")
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        output_dim = hidden_dim * (2 if bidirectional else 1)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.projection = nn.Sequential(
            nn.Linear(output_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FrequencyConvFFN(embed_dim, mlp_ratio, dropout)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def reset_recurrent_parameters(self) -> None:
        for name, parameter in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter)
            elif "weight_hh" in name:
                for block in parameter.chunk(3, dim=0):
                    nn.init.orthogonal_(block)
            elif "bias" in name:
                nn.init.zeros_(parameter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed, _ = self.gru(self.norm1(x))
        x = x + self.drop_path1(self.projection(mixed))
        return x + self.drop_path2(self.ffn(self.norm2(x)))


class _CSIPhysicalFrequencyMixerBase(_CSIPhysicalFactorizedBase):
    """Keep Stage 3 fixed while replacing only its frequency mixer."""

    mixer_kind: str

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
        self.frequency_mixer = self._make_frequency_mixer(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            drop_path=drop_path_rate,
        )
        self._init_axis_weights(self.modality_mixer)
        self._init_axis_weights(self.frequency_mixer)
        if isinstance(self.frequency_mixer, FrequencyBiGRUMixerBlock):
            self.frequency_mixer.reset_recurrent_parameters()

    def _make_frequency_mixer(
        self,
        embed_dim: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
    ) -> nn.Module:
        if self.mixer_kind == "identity_mlp":
            return FrequencyTokenMLPMixerBlock(
                embed_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=drop_path,
            )
        if self.mixer_kind == "local_conv":
            return AxisConvMixerBlock(
                embed_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                kernel_size=7,
                dropout=dropout,
                drop_path=drop_path,
            )
        if self.mixer_kind == "tcn":
            return FrequencyTCNMixerBlock(
                embed_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=drop_path,
            )
        if self.mixer_kind == "bigru":
            return FrequencyBiGRUMixerBlock(
                embed_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=drop_path,
            )
        if self.mixer_kind == "matched_bigru":
            return FrequencyBiGRUMixerBlock(
                embed_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=drop_path,
                hidden_dim=100,
                bidirectional=True,
            )
        if self.mixer_kind == "matched_gru":
            return FrequencyBiGRUMixerBlock(
                embed_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=drop_path,
                hidden_dim=170,
                bidirectional=False,
            )
        raise ValueError(f"Unsupported frequency mixer: {self.mixer_kind}")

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
        frequency_grid = self.frequency_mixer(
            frequency_grid.reshape(
                batch * time_bins,
                frequency_tokens,
                channels,
            )
        ).reshape(batch, time_bins, frequency_tokens, channels)
        features = self._temporal_pool(frequency_grid)
        logits = self.head(features)
        outputs = (logits,)
        if return_features:
            outputs += (features,)
        if return_attn:
            outputs += (
                {
                    "modality": modality_attention.reshape(
                        batch,
                        time_bins,
                        frequency_tokens,
                        self.num_heads,
                        modalities,
                        modalities,
                    ),
                    "frequency": None,
                },
            )
        return outputs[0] if len(outputs) == 1 else outputs

    def get_attention_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        _, attention = self.forward(x, return_attn=True)
        return attention


class CSIPhysicalFrequencyConv(_CSIPhysicalFrequencyMixerBase):
    """local-convolution frequency control."""

    mixer_kind = "local_conv"

    @property
    def model_name(self) -> str:
        return "csi_physical_frequency_conv"


class CSIPhysicalFrequencyIdentityMLP(_CSIPhysicalFrequencyMixerBase):
    """frequency control without inter-token sequence mixing."""

    mixer_kind = "identity_mlp"

    @property
    def model_name(self) -> str:
        return "csi_physical_frequency_identity_mlp"


class CSIPhysicalFrequencyTCN(_CSIPhysicalFrequencyMixerBase):
    """dilated-TCN frequency mixer."""

    mixer_kind = "tcn"

    @property
    def model_name(self) -> str:
        return "csi_physical_frequency_tcn"


class CSIPhysicalFrequencyBiGRU(_CSIPhysicalFrequencyMixerBase):
    """bidirectional-GRU frequency mixer."""

    mixer_kind = "bigru"

    @property
    def model_name(self) -> str:
        return "csi_physical_frequency_bigru"


class CSIPhysicalFrequencyMatchedBiGRU(_CSIPhysicalFrequencyMixerBase):
    """BiGRU sized to match the Stage-3 Transformer parameter count."""

    mixer_kind = "matched_bigru"

    @property
    def model_name(self) -> str:
        return "csi_physical_frequency_matched_bigru"


class CSIPhysicalFrequencyMatchedGRU(_CSIPhysicalFrequencyMixerBase):
    """Unidirectional GRU matched to the Stage-3 Transformer capacity."""

    mixer_kind = "matched_gru"

    @property
    def model_name(self) -> str:
        return "csi_physical_frequency_matched_gru"

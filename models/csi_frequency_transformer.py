from __future__ import annotations
from typing import Literal, Optional
import torch
import torch.nn as nn
from .base import BaseModel
from .components import CNNPatchEmbed
from .components.transformer import DropPath


class RelativeFrequencyAttention(nn.Module):
    """Multi-head self-attention with a learnable relative-frequency bias."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        max_tokens: int,
        attn_dropout: float,
        proj_dropout: float,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.max_tokens = max_tokens

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_dropout = nn.Dropout(proj_dropout)

        self.relative_position_bias_table = nn.Parameter(torch.zeros(2 * max_tokens - 1, num_heads))
        coordinates = torch.arange(max_tokens)
        relative = coordinates[:, None] - coordinates[None, :] + max_tokens - 1
        self.register_buffer("relative_position_index", relative, persistent=False)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, channels = x.shape
        if tokens > self.max_tokens:
            raise ValueError(f"Received {tokens} frequency tokens; maximum is {self.max_tokens}")

        qkv = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv.unbind(0)
        scores = (query @ key.transpose(-2, -1)) * self.scale

        relative_index = self.relative_position_index[:tokens, :tokens]
        bias = self.relative_position_bias_table[relative_index.reshape(-1)]
        bias = bias.reshape(tokens, tokens, self.num_heads).permute(2, 0, 1)
        scores = scores + bias.unsqueeze(0)

        weights = scores.softmax(dim=-1)
        attended = self.attn_dropout(weights) @ value
        attended = attended.transpose(1, 2).reshape(batch, tokens, channels)
        output = self.proj_dropout(self.proj(attended))
        if return_attn:
            return output, weights
        return output


class FrequencyConvFFN(nn.Module):
    """Feed-forward network with depthwise convolution across frequency."""

    def __init__(self, embed_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.depthwise = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim,
        )
        self.activation = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.depthwise(x.transpose(1, 2)).transpose(1, 2)
        x = self.dropout1(self.activation(x))
        return self.dropout2(self.fc2(x))


class FrequencyTransformerBlock(nn.Module):
    """Pre-norm frequency-attention block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        max_tokens: int,
        mlp_ratio: float,
        dropout: float,
        attn_dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = RelativeFrequencyAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            max_tokens=max_tokens,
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

"""Pulse-MoE for independent PPG and accelerometer windows."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """Three dilated convolutions preserve length before downsampling by two."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float, pool: int):
        layers = []
        for _ in range(3):
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding="same"),
                nn.ReLU(inplace=True),
            ])
            in_channels = out_channels
        super().__init__(*layers, nn.AvgPool1d(pool), nn.Dropout(dropout))


class Encoder(nn.Sequential):
    """One feature stream shared by all experts and the router."""

    def __init__(self, in_channels: int, channels: tuple[int, ...], kernel_size: int, dilation: int, dropout: float):
        blocks = []
        for width, pool in zip(channels, (4, 2, 2), strict=True):
            blocks.append(ConvBlock(in_channels, width, kernel_size, dilation, dropout, pool))
            in_channels = width
        super().__init__(*blocks)


class CrossAttentionExpert(nn.Module):
    """PPG queries attend to ACC keys and values, then undergo layer normalization."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, ppg: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(query=ppg, key=acc, value=acc, need_weights=False)
        return self.norm(attended)


class Top2Router(nn.Module):
    """Pool the two streams independently and normalize only the selected logits."""

    def __init__(self, width: int, hidden: int, num_experts: int, top_k: int):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("Expected 1 <= top_k <= num_experts")
        self.top_k = top_k
        self.mlp = nn.Sequential(
            nn.Linear(2 * width, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_experts),
        )

    def forward(self, ppg: torch.Tensor, acc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = torch.cat((ppg.mean(dim=1), acc.mean(dim=1).mean(dim=1)), dim=-1)
        logits = self.mlp(pooled)
        scores, indices = logits.topk(self.top_k, dim=-1)
        gates = torch.zeros_like(logits).scatter(-1, indices, scores.softmax(dim=-1))
        return gates, logits, indices


class PulseMoE(nn.Module):
    """Predict one heart rate per window, with optional independent sequence batching."""

    def __init__(
        self,
        num_experts: int = 3,
        top_k: int = 2,
        tcn_channels: tuple[int, int, int] = (32, 48, 64),
        kernel_size: int = 5,
        dilation: int = 2,
        tcn_dropout: float = 0.5,
        attn_heads: int = 4,
        router_hidden_dim: int = 64,
        hr_hidden_dim: int = 32,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        width = tcn_channels[-1]
        self.encoder = Encoder(1, tcn_channels, kernel_size, dilation, tcn_dropout)
        self.router = Top2Router(width, router_hidden_dim, num_experts, top_k)
        self.experts = nn.ModuleList(CrossAttentionExpert(width, attn_heads) for _ in range(num_experts))
        self.hr_head = nn.Sequential(
            nn.Linear(16 * width, hr_hidden_dim),
            nn.ReLU(),
            nn.Linear(hr_hidden_dim, 1),
        )

    def forward(self, ppg: torch.Tensor, acc: torch.Tensor, return_aux: bool = True):
        """Accept [B, 1, T] and [B, 3, T], optionally with S windows after B.

        HR has shape [B] or [B, S]. Auxiliary tensors retain both batch and
        window dimensions, with S=1 for a single window.
        """
        if ppg.ndim not in (3, 4) or ppg.size(-2) != 1:
            raise ValueError("Expected PPG shape [B, 1, T] or [B, S, 1, T]")
        if acc.shape != (*ppg.shape[:-2], 3, ppg.size(-1)):
            raise ValueError("Expected three ACC channels aligned with the PPG windows")

        batch, samples = ppg.size(0), ppg.size(-1)
        windows = 1 if ppg.ndim == 3 else ppg.size(1)
        if samples != 256:
            raise ValueError("PULSE-MoE requires 256 samples per window")
        # Share the same encoder across all four signals. Preserve each ACC axis.
        signals = torch.cat((ppg, acc), dim=-2).reshape(-1, 1, samples)
        encoded = self.encoder(signals).transpose(1, 2)
        encoded = encoded.reshape(batch * windows, 4, *encoded.shape[1:])
        ppg_features, acc_features = encoded[:, 0], encoded[:, 1:]
        gates, logits, selected = self.router(ppg_features, acc_features)
        acc_tokens = acc_features.flatten(1, 2)
        features = torch.stack([expert(ppg_features, acc_tokens) for expert in self.experts], dim=1)
        fused = torch.einsum("be,betc->btc", gates, features)
        hr = self.hr_head(fused.flatten(1)).reshape(ppg.shape[:-2])
        if not return_aux:
            return hr

        return hr, {
            "gates": gates.reshape(batch, windows, self.num_experts),
            "selected_experts": selected.reshape(batch, windows, self.top_k),
            "router_logits": logits.reshape(batch, windows, self.num_experts),
            "fused_feature": fused.reshape(batch, windows, *fused.shape[1:]),
        }

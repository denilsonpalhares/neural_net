"""Small 1-D CNN over the time axis of the input window."""
from __future__ import annotations

import torch
from torch import nn

from nntools.models import register


class CNN1D(nn.Module):
    def __init__(self, n_features: int, channels: list[int], kernel: int, dropout: float):
        super().__init__()
        layers, c_in = [], n_features
        for c in channels:
            layers += [nn.Conv1d(c_in, c, kernel, padding=kernel // 2), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(dropout)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        # keep the last step too: the most recent candle carries most of the signal
        self.head = nn.Sequential(nn.Linear(c_in * 3, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: (B, T, F)
        h = self.conv(x.transpose(1, 2))                      # (B, C, T)
        h = torch.cat([h.mean(-1), h.amax(-1), h[..., -1]], dim=1)
        return self.head(h).squeeze(-1)


@register("cnn1d")
def build_cnn1d(cfg: dict, n_features: int, window: int) -> nn.Module:
    return CNN1D(n_features, cfg.get("channels", [32, 64]), int(cfg.get("kernel", 3)), float(cfg.get("dropout", 0.3)))

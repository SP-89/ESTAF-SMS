"""ESTAF-SMS network (Section III-B/C of the manuscript).

1-D CNN (16 output channels, kernel length 5, BN + ReLU, max pooling
length 2) -> single-layer LSTM (16 hidden units) -> dual-stream
aggregation:
  Stream 1: additive temporal attention (input-dependent weights);
  Stream 2: global average + global max pooling, projected by an MLP.
Stream outputs are scaled by 0.7 / 0.3, concatenated and mapped to a
scalar by the regression predictor.

Aggregation variants used in the ablation study are exposed through the
``aggregation`` argument: "dual" (full model), "uniform_stats" (uniform
temporal averaging + statistics branch), "attention" (attention only),
"stats" (statistics only). The matched CNN-LSTM control replaces
aggregation with temporal mean pooling ("mean").
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """Additive attention: e_t = v_a^T tanh(W_a h_t), softmax over t."""

    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (batch, time, hidden)
        e = self.v(torch.tanh(self.proj(h))).squeeze(-1)
        alpha = torch.softmax(e, dim=1)
        return torch.einsum("bt,bth->bh", alpha, h)


class ESTAFSMS(nn.Module):
    def __init__(self, n_features: int, cnn_channels: int = 16,
                 kernel: int = 5, pool: int = 2, lstm_hidden: int = 16,
                 stat_hidden: int = 16, lambda_attn: float = 0.7,
                 aggregation: str = "dual"):
        super().__init__()
        assert aggregation in {"dual", "uniform_stats", "attention", "stats", "mean"}
        self.aggregation = aggregation
        self.lambda_attn = lambda_attn

        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, cnn_channels, kernel_size=kernel),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=pool, stride=pool),
        )
        self.lstm = nn.LSTM(cnn_channels, lstm_hidden, batch_first=True)
        self.attention = TemporalAttention(lstm_hidden)
        self.stat_mlp = nn.Sequential(
            nn.Linear(2 * lstm_hidden, stat_hidden), nn.ReLU()
        )

        if aggregation == "dual":
            head_in = lstm_hidden + stat_hidden
        elif aggregation == "uniform_stats":
            head_in = lstm_hidden + stat_hidden
        elif aggregation == "attention":
            head_in = lstm_hidden
        elif aggregation == "stats":
            head_in = stat_hidden
        else:  # "mean": matched CNN-LSTM control
            head_in = lstm_hidden
        self.head = nn.Linear(head_in, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_windows, n_features)
        z = self.cnn(x.transpose(1, 2)).transpose(1, 2)   # (B, N', cnn)
        h, _ = self.lstm(z)                               # (B, N', hidden)

        if self.aggregation == "mean":
            out = h.mean(dim=1)
        elif self.aggregation == "attention":
            out = self.attention(h)
        elif self.aggregation == "stats":
            out = self.stat_mlp(self._stats(h))
        else:  # dual / uniform_stats
            if self.aggregation == "dual":
                c_attn = self.attention(h)
            else:
                c_attn = h.mean(dim=1)   # uniform temporal averaging
            c_stat = self.stat_mlp(self._stats(h))
            out = torch.cat(
                [self.lambda_attn * c_attn, (1 - self.lambda_attn) * c_stat],
                dim=1,
            )
        return self.head(out).squeeze(-1)

    @staticmethod
    def _stats(h: torch.Tensor) -> torch.Tensor:
        gap = h.mean(dim=1)
        gmp = h.max(dim=1).values
        return torch.cat([gap, gmp], dim=1)
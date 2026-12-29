"""Row-wise feature MLP for realized-variance forecasting.

The network maps a feature vector `[B, F]` to a log-variance prediction.
`forward` returns `exp(log variance)`, which is finite and non-negative.
The model is row-wise: it does not consume a time window.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ForecastMLP(nn.Module):
    """Feed-forward regressor that predicts log realized variance."""

    def __init__(
        self,
        inp_dim: int,
        hidden_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dim = inp_dim
        for _ in range(n_layers):
            layers.extend(
                [
                    nn.Linear(dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(dim, 1)

    def forward_log(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x[:, -1, :]
        hidden = self.backbone(x)
        return self.head(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Clamp keeps exp finite if a random init produces extreme logits.
        return torch.exp(self.forward_log(x).clamp(-40.0, 5.0))


# Backwards-compatible name used by older tests and scripts.
Predictor = ForecastMLP

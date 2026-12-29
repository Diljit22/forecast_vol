"""Tests for the forecasting layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from forecast_vol.attention.data import MinuteDataset, chrono_split
from forecast_vol.attention.model import ForecastMLP, Predictor


def test_predictor_forward() -> None:
    """The MLP accepts [B,F] input and returns finite non-negative [B,1] output."""
    batch, feats = 8, 16
    x = torch.randn(batch, feats)
    net = Predictor(inp_dim=feats, hidden_dim=32, n_layers=1, dropout=0.0)
    y = net(x)
    assert y.shape == (batch, 1)
    assert torch.isfinite(y).all()
    assert torch.all(y >= 0)


def test_chrono_split_order() -> None:
    n = 100
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"t": np.arange(n), "rv_fwd": rng.random(n)})
    tr, va, te = chrono_split(df, val_frac=0.15, test_frac=0.10)
    assert len(tr) + len(va) + len(te) == n
    assert tr["t"].iloc[-1] < va["t"].iloc[0] < te["t"].iloc[0]


def test_minute_dataset_getitem() -> None:
    feats = ["f0", "f1"]
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "f0": rng.random(10),
            "f1": rng.random(10),
            "rv_fwd": rng.random(10),
        }
    )
    ds = MinuteDataset(df, feats, "rv_fwd")
    assert len(ds) == 10
    x, y = ds[0]
    assert x.dtype == np.float32 and y.dtype == np.float32
    assert x.shape == (len(feats),) and y.shape == (1,)


def test_forecast_mlp_alias() -> None:
    assert Predictor is ForecastMLP

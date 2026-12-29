"""Correctness checks for leakage, forecasts, persistence, and splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from forecast_vol.attention.data import (
    chrono_split,
    fit_preprocessors,
    purged_chrono_split,
)
from forecast_vol.attention.model import ForecastMLP
from forecast_vol.baselines import persistence_forecast
from forecast_vol.demo import LOOKAHEAD, build_sample_frame, build_sample_history


def test_scaler_fit_on_train_only() -> None:
    """A validation row must not change the training mean or scale."""
    train = pd.DataFrame(
        {"t": [1, 2, 3], "f0": [0.0, 2.0, 4.0], "rv_fwd": [1.0, 1.0, 1.0]}
    )
    val = pd.DataFrame({"t": [4, 5], "f0": [100.0, 200.0], "rv_fwd": [1.0, 1.0]})
    features = ["f0"]

    _, imputer_a, scaler_a = fit_preprocessors(train, [train, val], features)
    val_mut = val.copy()
    val_mut.loc[0, "f0"] = 10_000.0
    _, imputer_b, scaler_b = fit_preprocessors(train, [train, val_mut], features)

    np.testing.assert_allclose(imputer_a.statistics_, imputer_b.statistics_)
    np.testing.assert_allclose(scaler_a.mean_, scaler_b.mean_)
    np.testing.assert_allclose(scaler_a.scale_, scaler_b.scale_)
    np.testing.assert_allclose(scaler_a.mean_, [2.0])


def test_model_forecast_finite_and_non_negative() -> None:
    torch.manual_seed(0)
    net = ForecastMLP(inp_dim=6, hidden_dim=8, n_layers=2, dropout=0.0)
    x = torch.randn(16, 6)
    y = net(x)
    assert y.shape == (16, 1)
    assert torch.isfinite(y).all()
    assert torch.all(y >= 0)


def test_persistence_uses_information_at_forecast_time() -> None:
    """Persistence equals past lookahead RV and ignores future returns."""
    log_ret = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 9.0], dtype=np.float64)
    df = pd.DataFrame(
        {
            "ticker": ["AAA"] * len(log_ret),
            "day": ["2024-06-03"] * len(log_ret),
            "t": np.arange(len(log_ret)),
            "log_ret": log_ret,
        }
    )
    lookahead = 3
    pred = persistence_forecast(df, lookahead)
    # At t=2, past 3 returns are 0.1, 0.2, 0.3. Future 9.0 must not enter.
    expected_t2 = 0.1**2 + 0.2**2 + 0.3**2
    np.testing.assert_allclose(pred[2], expected_t2)
    # Changing a future return does not change the forecast at t=2.
    df_future = df.copy()
    df_future.loc[5, "log_ret"] = 0.0
    pred_future = persistence_forecast(df_future, lookahead)
    np.testing.assert_allclose(pred[2], pred_future[2])


def test_chrono_split_time_order() -> None:
    n = 100
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"t": np.arange(n), "rv_fwd": rng.random(n)})
    tr, va, te = chrono_split(df, val_frac=0.15, test_frac=0.10)
    assert len(tr) + len(va) + len(te) == n
    assert tr["t"].iloc[-1] < va["t"].iloc[0] <= va["t"].iloc[-1] < te["t"].iloc[0]


def test_sample_persistence_matches_past_window() -> None:
    """On the committed sample, persistence uses only information at t."""
    history = build_sample_history()
    frame = build_sample_frame()
    spy = frame[frame["ticker"] == "SPY"].sort_values("t").reset_index(drop=True)
    pred = persistence_forecast(spy, LOOKAHEAD, history=history)
    idx = 10
    t = spy.loc[idx, "t"]
    day = spy.loc[idx, "day"]
    hist = history[
        (history["ticker"] == "SPY") & (history["day"] == day)
    ].sort_values("t")
    window = hist.loc[hist["t"] <= t, "log_ret"].to_numpy()[-LOOKAHEAD:]
    np.testing.assert_allclose(pred[idx], np.sum(window**2), rtol=1e-10, atol=1e-12)
    mutated = history.copy()
    later = mutated["t"] > t
    mutated.loc[later, "log_ret"] = 0.0
    pred_mut = persistence_forecast(spy, LOOKAHEAD, history=mutated)
    np.testing.assert_allclose(pred[idx], pred_mut[idx])


def test_purged_split_keeps_labels_inside_each_block() -> None:
    """Train and validation labels must not use returns from the next split."""
    frame = build_sample_frame()
    raw_tr, raw_va, raw_te = chrono_split(frame, val_frac=0.15, test_frac=0.20)
    train_cut = raw_tr["t"].max()
    val_cut = raw_va["t"].max()

    tr, va, te = purged_chrono_split(
        frame, val_frac=0.15, test_frac=0.20, lookahead=LOOKAHEAD
    )
    assert tr["t"].max() < va["t"].min()
    assert va["t"].max() < te["t"].min()
    assert (tr["label_end_t"] <= train_cut).all()
    assert (va["label_end_t"] <= val_cut).all()
    assert len(tr) < len(raw_tr)
    assert len(va) < len(raw_va)

    # Recreate the leak check from the unpurged boundary.
    leaked = raw_tr[raw_tr["label_end_t"] > train_cut]
    assert not leaked.empty

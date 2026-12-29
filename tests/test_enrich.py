"""Causal checks for the extra forecast features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast_vol.enrich import add_regime_features


def _history(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows: list[dict[str, float | int | str]] = []
    t0 = 1_767_312_000_000
    for ticker, scale in (("SPY", 1.0), ("AAPL", 1.5)):
        for i in range(n):
            rv = float(np.exp(rng.normal(-11.5, 0.55)) * scale)
            ret = float(rng.normal(0.0, 0.001))
            rows.append(
                {
                    "ticker": ticker,
                    "day": "2026-01-02",
                    "t": t0 + i * 60_000,
                    "rv": rv,
                    "ret": ret,
                    "log_ret": ret,
                }
            )
    return pd.DataFrame(rows)


def test_regime_fit_ignores_bars_after_train_end() -> None:
    history = _history()
    train_end = int(history["t"].iloc[79])
    base = add_regime_features(history, history, train_end)

    mutated = history.copy()
    future = mutated["t"] > train_end
    mutated.loc[future, "rv"] = mutated.loc[future, "rv"] * 25.0
    changed = add_regime_features(mutated, mutated, train_end)

    train_mask = history["t"] <= train_end
    np.testing.assert_array_equal(
        base.loc[train_mask, "regime"].to_numpy(),
        changed.loc[train_mask, "regime"].to_numpy(),
    )


def test_regime_label_uses_only_the_current_bar() -> None:
    history = _history()
    train_end = int(history["t"].max())
    base = add_regime_features(history, history, train_end)

    mutated = history.copy()
    last_t = int(history["t"].max())
    mutated.loc[mutated["t"] == last_t, "rv"] = (
        mutated.loc[mutated["t"] == last_t, "rv"] * 40.0
    )
    # Keep the training history fixed so only assignment can change.
    changed = add_regime_features(mutated, history, train_end)

    earlier = history["t"] < last_t
    np.testing.assert_array_equal(
        base.loc[earlier, "regime"].to_numpy(),
        changed.loc[earlier, "regime"].to_numpy(),
    )

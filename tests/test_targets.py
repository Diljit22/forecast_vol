"""Hand-checked forward realized-variance targets."""

from __future__ import annotations

import numpy as np
import polars as pl

from forecast_vol.targets import add_forward_rv


def test_forward_rv_matches_hand_calculation() -> None:
    """rv_fwd[t] is the sum of the next `lookahead` squared log returns."""
    log_ret = [0.10, -0.20, 0.30, 0.00, 0.50, -0.10]
    lookahead = 2
    df = pl.DataFrame(
        {
            "ticker": ["AAA"] * len(log_ret),
            "t": list(range(len(log_ret))),
            "log_ret": log_ret,
        }
    )
    out = add_forward_rv(df, lookahead)
    expected = [
        (-0.20) ** 2 + 0.30**2,  # t=0 -> 0.04 + 0.09 = 0.13
        0.30**2 + 0.00**2,  # t=1 -> 0.09
        0.00**2 + 0.50**2,  # t=2 -> 0.25
        0.50**2 + (-0.10) ** 2,  # t=3 -> 0.26
    ]
    assert out.height == len(log_ret) - lookahead
    np.testing.assert_allclose(out["rv_fwd"].to_numpy(), expected, rtol=0, atol=1e-12)
    assert out["t"].to_list() == [0, 1, 2, 3]


def test_forward_rv_does_not_cross_tickers() -> None:
    """The future window is computed inside each ticker."""
    df = pl.DataFrame(
        {
            "ticker": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
            "t": [1, 2, 3, 1, 2, 3],
            "log_ret": [1.0, 0.0, 0.0, 0.0, 2.0, 0.0],
        }
    )
    out = add_forward_rv(df, lookahead=1).sort(["ticker", "t"])
    aaa = out.filter(pl.col("ticker") == "AAA")
    bbb = out.filter(pl.col("ticker") == "BBB")
    np.testing.assert_allclose(aaa["rv_fwd"].to_numpy(), [0.0, 0.0])
    np.testing.assert_allclose(bbb["rv_fwd"].to_numpy(), [4.0, 0.0])

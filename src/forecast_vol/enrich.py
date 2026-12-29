"""Extra forecast features that stay causal at minute t.

Adds HAR windows, SPY/QQQ market state, a rolling correlation to SPY, and a
train-fitted volatility regime. Regime labels use only the current bar and
parameters estimated on the training split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from forecast_vol.baselines import HAR_WINDOWS, add_har_components, predict_har

MARKET_TICKERS = ("SPY", "QQQ")


def add_market_features(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Attach same-minute SPY/QQQ realized variance, return, and 30-minute RV."""
    out = df.copy()
    market_hist = add_har_components(history, windows=(30,))
    for ticker in MARKET_TICKERS:
        src = market_hist[market_hist["ticker"] == ticker][
            ["t", "rv", "ret", "rv_har_30"]
        ].drop_duplicates("t")
        if src.empty:
            continue
        renamed = src.rename(
            columns={
                "rv": f"{ticker.lower()}_rv",
                "ret": f"{ticker.lower()}_ret",
                "rv_har_30": f"{ticker.lower()}_rv_30",
            }
        )
        out = out.merge(renamed, on="t", how="left")
    return out


def add_spy_correlation(
    df: pd.DataFrame,
    history: pd.DataFrame,
    window: int = 50,
) -> pd.DataFrame:
    """Rolling correlation of each ticker's log return with SPY."""
    if "SPY" not in set(history["ticker"]):
        return df
    spy = (
        history[history["ticker"] == "SPY"][["t", "day", "log_ret"]]
        .drop_duplicates("t")
        .rename(columns={"log_ret": "spy_log_ret"})
    )
    work = history.merge(spy[["t", "spy_log_ret"]], on="t", how="left")
    work = work.sort_values(["ticker", "t"])

    def _corr(group: pd.DataFrame) -> pd.Series:
        return group["log_ret"].rolling(window, min_periods=window).corr(
            group["spy_log_ret"]
        )

    pieces = []
    for _, group in work.groupby(["ticker", "day"], sort=False):
        corr = _corr(group)
        pieces.append(
            pd.DataFrame(
                {
                    "ticker": group["ticker"].to_numpy(),
                    "t": group["t"].to_numpy(),
                    "corr_spy": corr.to_numpy(),
                }
            )
        )
    corr_df = pd.concat(pieces, ignore_index=True)
    out = df.merge(corr_df, on=["ticker", "t"], how="left")
    out["corr_spy"] = out["corr_spy"].fillna(0.0)
    return out


def _fit_regimes(train_rv: np.ndarray) -> GaussianHMM | None:
    finite = train_rv[np.isfinite(train_rv) & (train_rv > 0)]
    vals = np.log(np.clip(finite, 1e-12, None))
    if vals.size < 50:
        return None
    model = GaussianHMM(
        n_components=3,
        covariance_type="diag",
        random_state=42,
        n_iter=200,
    )
    model.fit(vals.reshape(-1, 1))
    labels = model.predict(vals.reshape(-1, 1))
    shares = np.bincount(labels, minlength=3) / labels.size
    if shares.min() < 0.05 or shares.max() > 0.90:
        return None
    return model


def add_regime_features(
    df: pd.DataFrame,
    history: pd.DataFrame,
    train_end_t: int | float,
) -> pd.DataFrame:
    """Assign a train-fitted volatility regime from the current bar only."""
    out = df.copy()
    out["regime"] = 0
    out["regime_ok"] = 0
    for ticker, group in history.groupby("ticker", sort=False):
        train_rv = group.loc[group["t"] <= train_end_t, "rv"].to_numpy()
        model = _fit_regimes(train_rv)
        if model is None:
            continue
        means = model.means_.ravel()
        order = np.argsort(means)
        remap = {int(old): int(new) for new, old in enumerate(order)}
        idx = out["ticker"] == ticker
        rv = out.loc[idx, "rv"].to_numpy()
        log_rv = np.log(np.clip(rv, 1e-12, None))
        # Current-bar assignment avoids Viterbi leakage from future minutes.
        dist = (log_rv[:, None] - means[None, :]) ** 2
        raw = dist.argmin(axis=1)
        mapped = np.array([remap[int(v)] for v in raw], dtype=np.int8)
        out.loc[idx, "regime"] = mapped
        out.loc[idx, "regime_ok"] = 1
    for state in (0, 1, 2):
        out[f"regime_{state}"] = (out["regime"] == state).astype(np.int8)
    return out


def enrich_forecast_frame(
    df: pd.DataFrame,
    history: pd.DataFrame,
    train_end_t: int | float,
    har_model=None,
) -> pd.DataFrame:
    """Add HAR, market, correlation, regime, and optional HAR prediction columns."""
    out = add_har_components(df, windows=HAR_WINDOWS, history=history)
    out = add_market_features(out, history)
    out = add_spy_correlation(out, history)
    out = add_regime_features(out, history, train_end_t)
    if har_model is not None:
        out["har_pred"] = predict_har(har_model, out, history=history)
    return out

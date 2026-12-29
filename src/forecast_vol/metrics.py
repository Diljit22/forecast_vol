"""Forecast evaluation metrics for realized variance."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    err = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(err**2)))


def qlike(y_true: np.ndarray, y_pred: np.ndarray, eps: float = EPS) -> float:
    """Patton QLIKE: mean(y/f - log(y/f) - 1). Lower is better."""
    yt = np.clip(np.asarray(y_true, dtype=np.float64), eps, None)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), eps, None)
    ratio = yt / yp
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def clip_variance(y_pred: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Floor variance forecasts at a small positive constant."""
    return np.clip(np.asarray(y_pred, dtype=np.float64), eps, None)


def nonoverlapping_mask(df, lookahead: int):
    """Keep every `lookahead`-th row inside each ticker and session."""
    import pandas as pd

    work = df.sort_values(["ticker", "t"] if "ticker" in df.columns else ["t"])
    keys = [k for k in ("ticker", "day") if k in work.columns]
    if keys:
        order = work.groupby(keys, sort=False).cumcount()
    else:
        order = pd.Series(np.arange(len(work)), index=work.index)
    mask = (order % lookahead) == 0
    return mask.reindex(df.index).fillna(False)

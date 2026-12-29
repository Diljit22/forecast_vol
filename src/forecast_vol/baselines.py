"""Persistence and HAR-style realized-variance baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast_vol.metrics import clip_variance


class HarmonicOLS:
    """Tiny OLS wrapper so HAR prediction does not depend on sklearn matmul."""

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> HarmonicOLS:
        design = np.column_stack([np.ones(len(x)), np.asarray(x, dtype=np.float64)])
        coef, *_ = np.linalg.lstsq(design, np.asarray(y, dtype=np.float64), rcond=None)
        self.coef_ = coef
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("HAR model is not fitted")
        x = np.asarray(x, dtype=np.float64)
        return self.coef_[0] + np.sum(x * self.coef_[1:], axis=1)

HAR_WINDOWS = (5, 30, 120)


def _group_keys(df: pd.DataFrame) -> list[str]:
    keys = []
    if "ticker" in df.columns:
        keys.append("ticker")
    if "day" in df.columns:
        keys.append("day")
    return keys


def past_realized_variance(
    df: pd.DataFrame,
    window: int,
    return_col: str = "log_ret",
) -> pd.Series:
    """Past `window`-minute RV using returns available at each timestamp."""
    work = df.sort_values(["ticker", "t"] if "ticker" in df.columns else ["t"])
    sq = work[return_col].pow(2)
    keys = _group_keys(work)
    if keys:
        rolled = sq.groupby([work[k] for k in keys], sort=False).transform(
            lambda s: s.rolling(window, min_periods=window).sum()
        )
    else:
        rolled = sq.rolling(window, min_periods=window).sum()
    return rolled.reindex(df.index)


def _align_from_history(
    history: pd.DataFrame,
    rows: pd.DataFrame,
    values: pd.Series,
    col: str,
) -> np.ndarray:
    key_cols = ["ticker", "t"] if "ticker" in history.columns else ["t"]
    keyed = history.loc[values.index, key_cols].copy()
    keyed[col] = values.to_numpy()
    keys = ["ticker", "t"] if "ticker" in rows.columns else ["t"]
    merged = rows[keys].merge(keyed, on=keys, how="left")
    return merged[col].to_numpy()


def persistence_forecast(
    df: pd.DataFrame,
    lookahead: int,
    *,
    history: pd.DataFrame | None = None,
    return_col: str = "log_ret",
) -> np.ndarray:
    """Naive forecast: past `lookahead`-minute realized variance.

    Uses only returns available at the forecast timestamp, including the
    current bar. Pass `history` with the full chronological series so a
    test-row forecast can use earlier bars from the same session.
    """
    source = history if history is not None else df
    persist = past_realized_variance(source, lookahead, return_col=return_col)
    if history is None:
        return clip_variance(persist.to_numpy())
    aligned = _align_from_history(source, df, persist, "rv_persist")
    return clip_variance(aligned)


def add_har_components(
    df: pd.DataFrame,
    windows: tuple[int, ...] = HAR_WINDOWS,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach past realized-variance components used by the HAR-style model."""
    source = history if history is not None else df
    out = df.copy()
    for window in windows:
        values = past_realized_variance(source, window)
        if history is None:
            out[f"rv_har_{window}"] = values.to_numpy()
        else:
            out[f"rv_har_{window}"] = _align_from_history(
                source, df, values, f"rv_har_{window}"
            )
    return out


def fit_har(
    train: pd.DataFrame,
    windows: tuple[int, ...] = HAR_WINDOWS,
    target: str = "rv_fwd",
    history: pd.DataFrame | None = None,
) -> tuple[HarmonicOLS, list[str]]:
    """Fit OLS of forward RV on past HAR-style components."""
    featured = add_har_components(train, windows, history=history)
    cols = [f"rv_har_{w}" for w in windows]
    clean = featured.dropna(subset=cols + [target])
    model = HarmonicOLS()
    model.fit(clean[cols].to_numpy(), clean[target].to_numpy())
    return model, cols


def predict_har(
    model: HarmonicOLS,
    df: pd.DataFrame,
    windows: tuple[int, ...] = HAR_WINDOWS,
    history: pd.DataFrame | None = None,
) -> np.ndarray:
    """Predict forward RV with a fitted HAR-style regression."""
    featured = add_har_components(df, windows, history=history)
    cols = [f"rv_har_{w}" for w in windows]
    if featured[cols].isna().any().any():
        missing = int(featured[cols].isna().any(axis=1).sum())
        raise ValueError(
            f"HAR components missing on {missing} rows; history is incomplete"
        )
    pred = model.predict(featured[cols].to_numpy())
    return clip_variance(pred)

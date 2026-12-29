"""
Vectorised Polars helpers used to engineer minute-level features.

Each `add_*` function appends one numeric column to a Polars DataFrame.
`PIPE` is the ordered list consumed by `build_dataset.apply_pipe`.

The NYSE calendar is loaded on first use, not at import time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from forecast_vol.paths import repo_path
from forecast_vol.preprocess.calendar import load_calendar

ONE_MIN_MS: int = 60_000

# Optional override used by tests and the sample demo.
CAL: dict[str, tuple[int, int]] | None = None
ACTIVE_DAYS: pl.Series | None = None

log = logging.getLogger(__name__.split(".")[-1])
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    log.addHandler(_handler)
log.setLevel(logging.INFO)


def set_calendar(calendar: dict[str, tuple[int, int]]) -> None:
    """Install an in-memory calendar for subsequent feature calls."""
    global CAL, ACTIVE_DAYS
    CAL = dict(calendar)
    ACTIVE_DAYS = pl.Series("active_days", list(CAL.keys()), dtype=pl.Utf8)


def _configured_calendar_path() -> Path:
    cfg = yaml.safe_load(repo_path("configs", "preprocess.yaml").read_text())
    return repo_path(cfg["paths"]["calendar_json"])


def get_calendar(
    path: Path | None = None,
) -> tuple[dict[str, tuple[int, int]], pl.Series]:
    """Return the active calendar mapping and trading-day series."""
    global CAL, ACTIVE_DAYS
    if CAL is None or ACTIVE_DAYS is None:
        set_calendar(load_calendar(path or _configured_calendar_path()))
    assert CAL is not None and ACTIVE_DAYS is not None
    return CAL, ACTIVE_DAYS


def add_active_neighbourhood(df: pl.DataFrame) -> pl.DataFrame:
    """Flag whether the previous and next calendar days are trading days."""
    _, active_days = get_calendar()
    return df.with_columns(
        [
            (
                pl.col("dt")
                .dt.offset_by("-1d")
                .dt.strftime("%Y-%m-%d")
                .is_in(active_days)
            ).alias("active_prev"),
            (
                pl.col("dt")
                .dt.offset_by("1d")
                .dt.strftime("%Y-%m-%d")
                .is_in(active_days)
            ).alias("active_next"),
        ]
    )


def add_distance_open_close(df: pl.DataFrame) -> pl.DataFrame:
    """Add distance in milliseconds to the day open and close."""
    calendar, _ = get_calendar()
    cal_df = pl.DataFrame(
        {
            "day": list(calendar.keys()),
            "open_ms": [v[0] for v in calendar.values()],
            "close_ms": [v[1] for v in calendar.values()],
        }
    )

    df = df.join(cal_df, on="day", how="left")

    return (
        df.with_columns(
            [
                (pl.col("t") - pl.col("open_ms")).alias("since_open_ms"),
                (pl.col("close_ms") - pl.col("t") - ONE_MIN_MS).alias(
                    "until_close_ms"
                ),
            ]
        ).drop(["open_ms", "close_ms"])
    )


def add_simple_returns(df: pl.DataFrame) -> pl.DataFrame:
    """Add simple percent change of the close price within each session."""
    ret = (
        pl.col("close").pct_change().over("day")
        if "day" in df.columns
        else pl.col("close").pct_change()
    )
    return df.with_columns(ret.fill_null(0.0).alias("ret"))


def add_log_return(df: pl.DataFrame) -> pl.DataFrame:
    """Add log return of the close price within each session."""
    log_ret = (
        pl.col("close").log().diff().over("day")
        if "day" in df.columns
        else pl.col("close").log().diff()
    )
    return df.with_columns(log_ret.fill_null(0.0).alias("log_ret"))


def add_parkinson(df: pl.DataFrame, window: int = 30) -> pl.DataFrame:
    """Add Parkinson volatility estimator."""
    ln_ratio = (pl.col("high") / pl.col("low").clip(1e-8)).log()
    factor = 1.0 / (4.0 * np.log(2.0))
    rolled = ln_ratio.pow(2).rolling_mean(window)
    if "day" in df.columns:
        rolled = ln_ratio.pow(2).rolling_mean(window).over("day")
    return df.with_columns((rolled * factor).sqrt().alias("park_vol"))


def add_realised_var(df: pl.DataFrame, window: int = 5) -> pl.DataFrame:
    """Add rolling realised variance from past and contemporaneous returns."""
    rolled = pl.col("log_ret").pow(2).rolling_sum(window)
    if "day" in df.columns:
        rolled = pl.col("log_ret").pow(2).rolling_sum(window).over("day")
    return df.with_columns(rolled.alias("rv"))


def add_bipower(df: pl.DataFrame, window: int = 5) -> pl.DataFrame:
    """Add bipower variation estimator."""
    abs_ret = pl.col("ret").abs()
    if "day" in df.columns:
        lagged = abs_ret.shift(1).over("day")
        prod = (abs_ret * lagged).alias("_bpv_prod")
        out = df.with_columns(prod)
        return out.with_columns(
            pl.col("_bpv_prod").rolling_mean(window - 1).over("day").alias("bpv")
        ).drop("_bpv_prod")
    prod = abs_ret * abs_ret.shift(1)
    return df.with_columns(prod.rolling_mean(window - 1).alias("bpv"))


def add_garman(df: pl.DataFrame, window: int = 5) -> pl.DataFrame:
    """Add Garman-Klass volatility estimator."""
    ln_hl = (pl.col("high") / pl.col("low")).log().pow(2)
    ln_oc = (pl.col("close") / pl.col("open")).log().pow(2)
    gk = 0.5 * ln_hl - (2 * np.log(2) - 1) * ln_oc
    rolled = gk.rolling_mean(window)
    if "day" in df.columns:
        rolled = gk.rolling_mean(window).over("day")
    return df.with_columns(rolled.alias("gk_vol"))


def add_iqv(df: pl.DataFrame, window: int = 30) -> pl.DataFrame:
    """Add integrated quartic variation."""
    rolled = pl.col("log_ret").pow(4).rolling_sum(window)
    if "day" in df.columns:
        rolled = pl.col("log_ret").pow(4).rolling_sum(window).over("day")
    return df.with_columns(rolled.alias("iqv"))


def add_trade_intensity(df: pl.DataFrame) -> pl.DataFrame:
    """Add trade intensity feature based on volume differences."""
    diff = pl.col("volume").diff()
    if "day" in df.columns:
        diff = pl.col("volume").diff().over("day")
    return df.with_columns(diff.fill_null(0).alias("trade_intensity"))


def add_vov(df: pl.DataFrame, vol_col: str = "rv", window: int = 5) -> pl.DataFrame:
    """Add volatility of volatility."""
    rolled = pl.col(vol_col).rolling_std(window)
    if "day" in df.columns:
        rolled = pl.col(vol_col).rolling_std(window).over("day")
    return df.with_columns(rolled.alias("vov"))


PIPE: list[Callable[[pl.DataFrame], pl.DataFrame]] = [
    add_active_neighbourhood,
    add_distance_open_close,
    add_simple_returns,
    add_log_return,
    add_parkinson,
    add_realised_var,
    add_bipower,
    add_garman,
    add_iqv,
    add_trade_intensity,
    add_vov,
]

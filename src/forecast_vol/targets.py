"""Forward realized-variance targets.

At minute t the feature set may use information through the close of bar t.
The target is the sum of future squared log returns over the next
`lookahead` minutes of the same ticker and, when a `day` column is present,
the same session:

    rv_fwd[t] = sum_{k=1}^{lookahead} log_ret[t+k]^2

Rows whose future window is incomplete, or would cross a session boundary,
are dropped. The feature window and the target window do not overlap.
"""

from __future__ import annotations

import polars as pl


def _group_cols(df: pl.DataFrame, ticker_col: str) -> list[str]:
    cols: list[str] = []
    if ticker_col in df.columns:
        cols.append(ticker_col)
    if "day" in df.columns:
        cols.append("day")
    return cols


def add_forward_rv(
    df: pl.DataFrame,
    lookahead: int,
    *,
    ticker_col: str = "ticker",
    time_col: str = "t",
    return_col: str = "log_ret",
    target_col: str = "rv_fwd",
) -> pl.DataFrame:
    """Append `rv_fwd` and drop rows whose future window is incomplete."""
    if lookahead < 1:
        raise ValueError("lookahead must be >= 1")
    if return_col not in df.columns:
        raise KeyError(f"missing return column: {return_col}")

    sort_cols = [c for c in (ticker_col, time_col) if c in df.columns]
    ordered = df.sort(sort_cols)
    sq = pl.col(return_col).pow(2)
    groups = _group_cols(ordered, ticker_col)

    pieces = [sq.shift(-k) for k in range(1, lookahead + 1)]
    fwd = pieces[0]
    for piece in pieces[1:]:
        fwd = fwd + piece
    if groups:
        fwd = fwd.over(groups)

    return ordered.with_columns(fwd.alias(target_col)).drop_nulls(target_col)


def add_past_rv(
    df: pl.DataFrame,
    window: int,
    *,
    ticker_col: str = "ticker",
    time_col: str = "t",
    return_col: str = "log_ret",
    out_col: str = "rv_past",
) -> pl.DataFrame:
    """Sum of squared log returns over the current and previous window-1 bars."""
    if window < 1:
        raise ValueError("window must be >= 1")

    sort_cols = [c for c in (ticker_col, time_col) if c in df.columns]
    ordered = df.sort(sort_cols)
    rolled = pl.col(return_col).pow(2).rolling_sum(window)
    groups = _group_cols(ordered, ticker_col)
    if groups:
        rolled = rolled.over(groups)
    return ordered.with_columns(rolled.alias(out_col))


def add_label_end(
    df: pl.DataFrame,
    lookahead: int,
    *,
    ticker_col: str = "ticker",
    time_col: str = "t",
    out_col: str = "label_end_t",
) -> pl.DataFrame:
    """Timestamp of the last bar used by the forward target at each row."""
    if lookahead < 1:
        raise ValueError("lookahead must be >= 1")

    sort_cols = [c for c in (ticker_col, time_col) if c in df.columns]
    ordered = df.sort(sort_cols)
    end_t = pl.col(time_col).shift(-lookahead)
    groups = _group_cols(ordered, ticker_col)
    if groups:
        end_t = end_t.over(groups)
    return ordered.with_columns(end_t.alias(out_col))

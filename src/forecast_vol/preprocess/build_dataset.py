"""
Merge resampled Parquet, add minute level features and OHE tickers.

Loads all resampled files, pipes each frame through `basic_features.PIPE`,
drops a per-session warmup, one-hot-encodes the ticker column, and stores a
modelling-ready Parquet dataset. Tickers keep their own row counts.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence

import numpy as np
import polars as pl
import yaml
from sklearn.preprocessing import OneHotEncoder

from forecast_vol.paths import repo_path
from forecast_vol.preprocess.basic_features import PIPE

_CFG_PATH = repo_path("configs", "preprocess.yaml")
_CFG = yaml.safe_load(_CFG_PATH.read_text())
_PATHS = _CFG["paths"]
LOOKBACK = int(_CFG["params"]["lookback"])
# HAR-style 120-minute windows need a longer session warmup than the
# original 35-bar slice.
WARMUP = max(LOOKBACK, 120)

SRC_DIR = repo_path(_PATHS["resampled_out"])
DST_PARQ = repo_path(_PATHS["interim_out"])
HISTORY_PARQ = repo_path(_PATHS["history_out"])
REPORT_DIR = repo_path(_PATHS["reports_dir"])

log = logging.getLogger(__name__.split(".")[-1])
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    log.addHandler(_handler)
log.setLevel(logging.INFO)


def _apply_pipe(df: pl.DataFrame) -> pl.DataFrame:
    """Apply all feature functions in PIPE to the DataFrame."""
    for fn in PIPE:
        df = fn(df)
    return df


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for dataset construction."""
    parser = argparse.ArgumentParser(
        "Build dataset with basic features and one-hot encoding"
    )
    parser.add_argument("--debug", action="store_true", help="DEBUG logs + progress")
    args = parser.parse_args(argv)

    if args.debug:
        log.setLevel(logging.DEBUG)

    files = sorted(SRC_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no resampled parquet in {SRC_DIR}; run `make resample` first"
        )

    frames: list[pl.DataFrame] = []
    for fp in files:
        df = pl.read_parquet(fp)
        tic = time.perf_counter()
        tkr = fp.stem.upper()
        df = df.with_columns(pl.lit(tkr).alias("ticker"))
        if "dt" not in df.columns:
            df = df.with_columns(
                pl.col("t")
                .cast(pl.Datetime("ms"))
                .dt.replace_time_zone("UTC")
                .alias("dt")
            )
        if "day" not in df.columns:
            df = df.with_columns(pl.col("dt").dt.strftime("%Y-%m-%d").alias("day"))
        df = _apply_pipe(df)
        df = df.with_columns(pl.col(pl.Float64).cast(pl.Float32))
        frames.append(df)
        log.debug("%s feature pipe %.2fs", tkr, time.perf_counter() - tic)

    stacked = pl.concat(frames, how="vertical").sort(["ticker", "t"])

    tic_np = stacked["ticker"].to_numpy().reshape(-1, 1)
    ohe = OneHotEncoder(sparse_output=False, drop="first", dtype=np.int8)
    ohe_arr = ohe.fit_transform(tic_np)
    ohe_df = pl.from_numpy(
        ohe_arr, schema=ohe.get_feature_names_out(["ticker"]).tolist()
    )
    stacked = pl.concat([stacked, ohe_df], how="horizontal")
    HISTORY_PARQ.parent.mkdir(parents=True, exist_ok=True)
    stacked.write_parquet(HISTORY_PARQ)

    stacked = stacked.sort(["ticker", "day", "t"]).with_columns(
        pl.int_range(0, pl.len()).over(["ticker", "day"]).alias("_bar")
    )
    stacked = stacked.filter(pl.col("_bar") >= WARMUP).drop("_bar").drop_nulls()

    DST_PARQ.parent.mkdir(parents=True, exist_ok=True)
    stacked.write_parquet(DST_PARQ)
    log.info(
        "Dataset written -> %s (%d rows, %d cols)",
        DST_PARQ,
        stacked.height,
        stacked.width,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "dataset_shape.txt").open("w") as fh:
        fh.write(f"rows={stacked.height}, cols={stacked.width}\n")


if __name__ == "__main__":
    main()

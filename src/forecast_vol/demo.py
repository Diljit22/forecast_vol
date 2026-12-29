"""Sample-path demo: features, baselines, HAR-MLP, metrics table, one plot.

This command uses only the committed files under data/sample/. It does not
download market data and does not require the full-study parquet files.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
import yaml

from forecast_vol.attention.data import (
    drop_constant_features,
    fit_preprocessors,
    purged_chrono_split,
    select_feature_columns,
)
from forecast_vol.attention.train import (
    plot_one_ticker,
    predict_mlp,
    select_blend_weight,
    train_mlp,
)
from forecast_vol.baselines import fit_har, persistence_forecast, predict_har
from forecast_vol.enrich import enrich_forecast_frame
from forecast_vol.metrics import clip_variance, nonoverlapping_mask, qlike, rmse
from forecast_vol.paths import repo_path
from forecast_vol.preprocess.basic_features import PIPE, set_calendar
from forecast_vol.preprocess.calendar import load_calendar
from forecast_vol.targets import add_forward_rv, add_label_end, add_past_rv

log = logging.getLogger("demo")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    log.addHandler(_handler)
log.setLevel(logging.INFO)

LOOKAHEAD = 30
WARMUP = 120
SEED = 7
PLOT_TICKER = "SPY"


def _load_demo_config() -> dict:
    path = repo_path("configs", "demo.yaml")
    return yaml.safe_load(path.read_text())


def _read_sample_bars(sample_dir: Path) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for csv_path in sorted(sample_dir.glob("*_1m.csv")):
        ticker = csv_path.stem.split("_")[0].upper()
        df = pl.read_csv(csv_path)
        df = df.with_columns(
            [
                pl.lit(ticker).alias("ticker"),
                pl.col("t").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").alias("dt"),
            ]
        ).with_columns(pl.col("dt").dt.strftime("%Y-%m-%d").alias("day"))
        for fn in PIPE:
            df = fn(df)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no *_1m.csv files in {sample_dir}")
    stacked = pl.concat(frames, how="vertical").sort(["ticker", "t"])
    tickers = stacked["ticker"].unique().sort().to_list()
    # Drop the first ticker dummy to avoid a full collinear set.
    for ticker in tickers[1:]:
        stacked = stacked.with_columns(
            (pl.col("ticker") == ticker).cast(pl.Int8).alias(f"ticker_{ticker}")
        )
    return stacked


def build_sample_history(sample_dir: Path | None = None) -> pd.DataFrame:
    """Engineer sample features and the forward RV target, including warmup rows."""
    sample_dir = sample_dir or repo_path("data", "sample")
    calendar = load_calendar(sample_dir / "calendar.json")
    set_calendar(calendar)

    bars = _read_sample_bars(sample_dir)
    bars = add_label_end(bars, LOOKAHEAD)
    bars = add_forward_rv(bars, LOOKAHEAD)
    bars = add_past_rv(bars, LOOKAHEAD, out_col="rv_persist")
    return bars.to_pandas(use_pyarrow_extension_array=False).sort_values(
        ["ticker", "t"]
    ).reset_index(drop=True)


def build_sample_frame(sample_dir: Path | None = None) -> pd.DataFrame:
    """Return modelling rows after the session warmup."""
    pdf = build_sample_history(sample_dir)
    keep = pdf.groupby(["ticker", "day"], sort=False).cumcount() >= WARMUP
    pdf = pdf.loc[keep].dropna(
        subset=["rv_fwd", "rv_persist", "rv", "park_vol"]
    ).reset_index(drop=True)
    return pdf


def run_demo(output_dir: Path | None = None) -> pd.DataFrame:
    """Train on the sample, print the baseline table, and write one plot."""
    np.random.seed(SEED)  # noqa: NPY002
    torch.manual_seed(SEED)

    cfg = _load_demo_config()
    out_dir = output_dir or repo_path("reports", "demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    history = build_sample_history()
    raw = build_sample_frame()
    target = "rv_fwd"
    raw_tr, raw_va, raw_te = purged_chrono_split(
        raw,
        val_frac=float(cfg["split"]["val_frac"]),
        test_frac=float(cfg["split"]["test_frac"]),
        lookahead=LOOKAHEAD,
    )
    har_model, _ = fit_har(raw_tr, history=history)
    train_end = raw_tr["t"].max()
    raw_tr = enrich_forecast_frame(raw_tr, history, train_end, har_model)
    raw_va = enrich_forecast_frame(raw_va, history, train_end, har_model)
    raw_te = enrich_forecast_frame(raw_te, history, train_end, har_model)
    features = drop_constant_features(raw_tr, select_feature_columns(raw_tr))
    (tr_df, va_df, te_df), _, _ = fit_preprocessors(
        raw_tr, [raw_tr, raw_va, raw_te], features
    )

    model = train_mlp(tr_df, va_df, features, target, cfg)
    device = "cpu"
    har_va = predict_har(har_model, raw_va, history=history)
    mlp_va = predict_mlp(model, va_df, features, target, device)
    blend_w = select_blend_weight(raw_va[target].to_numpy(), har_va, mlp_va)
    har_te = predict_har(har_model, raw_te, history=history)
    mlp_te = predict_mlp(model, te_df, features, target, device)
    stacked = clip_variance(blend_w * mlp_te + (1.0 - blend_w) * har_te)

    y = raw_te[target].to_numpy()
    forecasts = {
        "persistence": persistence_forecast(raw_te, LOOKAHEAD, history=history),
        "har": har_te,
        "har_mlp": stacked,
    }
    rows = [
        {"model": name, "rmse": rmse(y, pred), "qlike": qlike(y, pred)}
        for name, pred in forecasts.items()
    ]
    metrics = pd.DataFrame(rows)

    overlap_mask = nonoverlapping_mask(raw_te, LOOKAHEAD).to_numpy()
    y_ind = y[overlap_mask]
    independent = pd.DataFrame(
        [
            {
                "model": name,
                "rmse": rmse(y_ind, pred[overlap_mask]),
                "qlike": qlike(y_ind, pred[overlap_mask]),
            }
            for name, pred in forecasts.items()
        ]
    )

    print()
    print("Sample demo: 30-minute forward realized variance")
    print(
        f"rows train/val/test = {len(raw_tr)}/{len(raw_va)}/{len(raw_te)}  "
        f"features = {len(features)}  embargo = {LOOKAHEAD} minutes"
    )
    print("All purged test minutes")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.6e}"))
    print()
    print(f"Non-overlapping test minutes (n={int(overlap_mask.sum())})")
    print(independent.to_string(index=False, float_format=lambda x: f"{x:.6e}"))
    print()

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    independent.to_csv(out_dir / "metrics_nonoverlap.csv", index=False)
    plot_ticker = (
        PLOT_TICKER
        if PLOT_TICKER in set(raw_te["ticker"])
        else str(raw_te["ticker"].iloc[0])
    )
    plot_one_ticker(raw_te, stacked, plot_ticker, out_dir / "time_series.png")
    log.info("Wrote %s and %s", out_dir / "metrics.csv", out_dir / "time_series.png")
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser("Run the sample realized-volatility demo")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if args.debug:
        log.setLevel(logging.DEBUG)
    run_demo()


if __name__ == "__main__":
    main()

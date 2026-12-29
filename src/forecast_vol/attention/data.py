"""Dataset assembly for the realized-variance forecaster.

Builds the forward target, selects leakage-safe features, splits
chronologically, then fits the median imputer and StandardScaler on the
training rows only.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
import yaml
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from forecast_vol.paths import repo_path
from forecast_vol.targets import add_forward_rv, add_label_end, add_past_rv

log = logging.getLogger(__name__.split(".")[-1])
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    log.addHandler(_handler)
log.setLevel(logging.INFO)

# Columns that must never enter the neural feature matrix.
DROP_FEATURES = {
    "t",
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "rv_fwd",
    "label_end_t",
    "regime",
    "regime_ok",
    "datetime",
    "dt",
    "day",
    "ticker",
    "date",
}

# Contemporaneous rolling RV is retained as a persistence feature.
PERSISTENCE_FEATURES = {"rv"}


def load_attention_config() -> dict:
    """Load configs/attention.yaml from the repository root."""
    path = repo_path("configs", "attention.yaml")
    return yaml.safe_load(path.read_text())


def select_feature_columns(pdf: pd.DataFrame, target: str = "rv_fwd") -> list[str]:
    """Numeric model features, excluding timestamps, raw prices, and GNN columns."""
    features: list[str] = []
    for col in pdf.columns:
        if col == target or col in DROP_FEATURES:
            continue
        if str(col).startswith("gnn_emb_"):
            continue
        if pd.api.types.is_numeric_dtype(pdf[col]):
            features.append(col)
    return features


def chrono_split(
    pdf: pd.DataFrame,
    val_frac: float | None = None,
    test_frac: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological (train, val, test) split on unique timestamps."""
    cfg = None
    if val_frac is None or test_frac is None:
        cfg = load_attention_config()
        val_frac = float(cfg["split"]["val_frac"] if val_frac is None else val_frac)
        test_frac = float(cfg["split"]["test_frac"] if test_frac is None else test_frac)

    sort_cols = ["t", "ticker"] if "ticker" in pdf.columns else ["t"]
    pdf_sorted = pdf.sort_values(sort_cols, kind="mergesort")
    times = np.sort(pdf_sorted["t"].unique())
    n = len(times)
    n_train = int(n * (1 - val_frac - test_frac))
    n_val = int(n * val_frac)
    train_times = set(times[:n_train])
    val_times = set(times[n_train : n_train + n_val])
    test_times = set(times[n_train + n_val :])

    train = pdf_sorted[pdf_sorted["t"].isin(train_times)].reset_index(drop=True)
    val = pdf_sorted[pdf_sorted["t"].isin(val_times)].reset_index(drop=True)
    test = pdf_sorted[pdf_sorted["t"].isin(test_times)].reset_index(drop=True)
    return train, val, test


def drop_constant_features(train: pd.DataFrame, features: list[str]) -> list[str]:
    """Drop columns that are constant on the training split only."""
    keep: list[str] = []
    for col in features:
        series = train[col]
        if series.nunique(dropna=True) > 1:
            keep.append(col)
    return keep


def purge_crossing_labels(
    frame: pd.DataFrame,
    cutoff_t: float | int,
    label_end_col: str = "label_end_t",
) -> pd.DataFrame:
    """Drop rows whose forward label uses a timestamp after `cutoff_t`."""
    if label_end_col not in frame.columns:
        raise KeyError(f"missing {label_end_col}; attach label end times first")
    kept = frame[frame[label_end_col].notna() & (frame[label_end_col] <= cutoff_t)]
    return kept.reset_index(drop=True)


def purged_chrono_split(
    pdf: pd.DataFrame,
    val_frac: float | None = None,
    test_frac: float | None = None,
    lookahead: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split that purges labels crossing the next split.

    A training label may use returns only through the last training timestamp.
    A validation label may use returns only through the last validation
    timestamp. This is the embargo for an overlapping forward window.
    """
    if "label_end_t" not in pdf.columns:
        horizon = lookahead
        if horizon is None:
            horizon = int(load_attention_config()["data"]["lookahead"])
        pdf = add_label_end(
            pl.from_pandas(pdf),
            horizon,
        ).to_pandas()

    train, val, test = chrono_split(pdf, val_frac=val_frac, test_frac=test_frac)
    train_cut = train["t"].max()
    val_cut = val["t"].max()
    train = purge_crossing_labels(train, train_cut)
    val = purge_crossing_labels(val, val_cut)
    return train, val, test


def fit_preprocessors(
    train: pd.DataFrame,
    frames: Sequence[pd.DataFrame],
    features: list[str],
) -> tuple[list[pd.DataFrame], SimpleImputer, StandardScaler]:
    """Fit imputer and scaler on train; transform every frame with those objects."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_imp = imputer.fit_transform(train[features])
    scaler.fit(train_imp)

    transformed: list[pd.DataFrame] = []
    for frame in frames:
        out = frame.copy()
        out[features] = out[features].astype(np.float64)
        values = scaler.transform(imputer.transform(out[features]))
        out.loc[:, features] = values
        transformed.append(out)
    return transformed, imputer, scaler


def load_history(parquet_path: Path | None = None) -> pd.DataFrame:
    """Load the feature parquet, including rows later dropped from the target."""
    cfg = load_attention_config()
    history_src = repo_path("data", "interim", "history.parquet")
    src = parquet_path or (
        history_src
        if history_src.exists()
        else repo_path(cfg["paths"]["basic_parquet"])
    )
    if not src.exists():
        raise FileNotFoundError(
            f"missing feature parquet {src}. For real bars run "
            "`make build-sessions preprocess` first."
        )
    basic = pl.read_parquet(src)
    if "day" not in basic.columns and "dt" in basic.columns:
        basic = basic.with_columns(pl.col("dt").dt.strftime("%Y-%m-%d").alias("day"))
    return basic.to_pandas(use_pyarrow_extension_array=False)


def build_dataset(
    parquet_path: Path | None = None,
    lookahead: int | None = None,
) -> tuple[pd.DataFrame, list[str], str]:
    """Load minute features, attach the forward RV target, return raw frame."""
    cfg = load_attention_config()
    src = parquet_path or repo_path(cfg["paths"]["basic_parquet"])
    horizon = int(cfg["data"]["lookahead"] if lookahead is None else lookahead)

    if not src.exists():
        raise FileNotFoundError(
            f"missing feature parquet {src}. For real bars run "
            "`make build-sessions preprocess` first."
        )
    basic = pl.read_parquet(src)
    if "day" not in basic.columns and "dt" in basic.columns:
        basic = basic.with_columns(pl.col("dt").dt.strftime("%Y-%m-%d").alias("day"))
    basic = add_label_end(basic, horizon)
    if "rv_fwd" not in basic.columns:
        basic = add_forward_rv(basic, horizon)
    basic = add_past_rv(basic, horizon, out_col="rv_persist")

    pdf = basic.to_pandas(use_pyarrow_extension_array=False)
    target = "rv_fwd"
    features = select_feature_columns(pdf, target=target)
    return pdf, features, target


class MinuteDataset(Dataset):
    """Torch dataset: returns `(x, y)` float32 arrays."""

    def __init__(self, df: pd.DataFrame, feats: list[str], tgt: str) -> None:
        self.x = df[feats].to_numpy(np.float32, copy=True)
        self.y = df[[tgt]].to_numpy(np.float32, copy=True)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def main(argv: Sequence[str] | None = None) -> None:
    """Build the modelling frame and print split sizes."""
    parser = argparse.ArgumentParser("Build forecast dataset")
    parser.add_argument("--debug", action="store_true", help="verbose logs")
    args = parser.parse_args(argv)
    if args.debug:
        log.setLevel(logging.DEBUG)

    cfg = load_attention_config()
    df, feats, _ = build_dataset()
    tr, va, te = purged_chrono_split(df)
    feats = drop_constant_features(tr, feats)
    log.info(
        "Dataset ready -> train:%d  val:%d  test:%d  (features:%d)",
        len(tr),
        len(va),
        len(te),
        len(feats),
    )

    report_dir = repo_path(cfg["paths"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.Series(feats, name="features").to_csv(
        report_dir / "feature_list.csv", index=False
    )

    scaler_path = repo_path(cfg["paths"]["scaler_pkl"])
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    transformed, imputer, scaler = fit_preprocessors(tr, [tr, va, te], feats)
    joblib.dump({"imputer": imputer, "scaler": scaler}, scaler_path, compress=3)
    log.info("Wrote train-fitted preprocessors -> %s", scaler_path)
    _ = transformed


if __name__ == "__main__":
    main()

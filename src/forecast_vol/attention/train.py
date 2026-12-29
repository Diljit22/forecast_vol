"""Train the feature MLP and evaluate it against simple baselines."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader

from forecast_vol.attention.data import (
    MinuteDataset,
    build_dataset,
    drop_constant_features,
    fit_preprocessors,
    load_attention_config,
    load_history,
    purged_chrono_split,
    select_feature_columns,
)
from forecast_vol.attention.model import ForecastMLP
from forecast_vol.baselines import fit_har, persistence_forecast, predict_har
from forecast_vol.enrich import enrich_forecast_frame
from forecast_vol.metrics import EPS, clip_variance, nonoverlapping_mask, qlike, rmse
from forecast_vol.paths import repo_path

log = logging.getLogger(__name__.split(".")[-1])
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    log.addHandler(_handler)
log.setLevel(logging.INFO)


def _device(cfg: dict[str, Any]) -> str:
    requested = str(cfg["attention"]["device"])
    if requested.startswith("cuda") and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def train_mlp(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    features: list[str],
    target: str,
    cfg: dict[str, Any],
) -> ForecastMLP:
    """Fit the feature MLP with chronological batches."""
    device = _device(cfg)
    model = ForecastMLP(
        len(features),
        hidden_dim=int(cfg["attention"]["hidden_dim"]),
        n_layers=int(cfg["attention"]["n_layers"]),
        dropout=float(cfg["attention"]["dropout"]),
    ).to(device)
    log_mean = float(np.log(np.clip(train_df[target].to_numpy(), EPS, None)).mean())
    with torch.no_grad():
        model.head.bias.fill_(log_mean)
    opti = torch.optim.AdamW(model.parameters(), lr=float(cfg["attention"]["lr"]))
    loss_fn = nn.MSELoss()
    batch = int(cfg["final_train"]["batch"])
    epochs = int(cfg["final_train"]["epochs"])
    patience = int(cfg["attention"]["early_stopping_patience"])

    loader = DataLoader(
        MinuteDataset(train_df, features, target),
        batch_size=batch,
        shuffle=False,
    )
    va_loader = DataLoader(
        MinuteDataset(val_df, features, target),
        batch_size=512,
        shuffle=False,
    )

    bad, best_val, best_state = 0, float("inf"), None
    for epoch in range(epochs):
        model.train()
        ep = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opti.zero_grad()
            loss_ = loss_fn(model.forward_log(xb), torch.log(yb.clamp_min(EPS)))
            loss_.backward()
            opti.step()
            ep += loss_.item()
        ep /= max(len(loader), 1)

        model.eval()
        v = 0.0
        with torch.no_grad():
            for xb, yb in va_loader:
                yb_dev = yb.to(device)
                v += loss_fn(
                    model.forward_log(xb.to(device)),
                    torch.log(yb_dev.clamp_min(EPS)),
                ).item()
        v /= max(len(va_loader), 1)
        log.info("Epoch %d  train=%.6e  val=%.6e", epoch + 1, ep, v)
        if v < best_val:
            best_val, bad = v, 0
            best_state = {
                k: v_.detach().cpu().clone()
                for k, v_ in model.state_dict().items()
            }
        else:
            bad += 1
        if bad >= patience:
            log.info("Early stop")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_mlp(
    model: ForecastMLP,
    df: pd.DataFrame,
    features: list[str],
    target: str,
    device: str,
) -> np.ndarray:
    """Return non-negative variance forecasts."""
    loader = DataLoader(
        MinuteDataset(df, features, target), batch_size=512, shuffle=False
    )
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).cpu().numpy().ravel())
    return np.concatenate(preds) if preds else np.array([], dtype=np.float64)


def select_blend_weight(
    y_val: np.ndarray,
    har_val: np.ndarray,
    mlp_val: np.ndarray,
    rmse_slack: float = 0.02,
) -> float:
    """Choose a HAR/MLP blend on validation QLIKE with a small RMSE guardrail."""
    har_rmse = rmse(y_val, har_val)
    best_w, best_score = 0.0, qlike(y_val, har_val)
    for weight in np.linspace(0.0, 1.0, 11):
        pred = clip_variance(weight * mlp_val + (1.0 - weight) * har_val)
        if rmse(y_val, pred) > har_rmse * (1.0 + rmse_slack):
            continue
        score = qlike(y_val, pred)
        if score < best_score:
            best_w, best_score = float(weight), score
    return best_w


def evaluate_split(
    raw_test: pd.DataFrame,
    scaled_test: pd.DataFrame,
    features: list[str],
    target: str,
    model: ForecastMLP,
    har_model,
    lookahead: int,
    device: str,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """RMSE and QLIKE for persistence, HAR-style, and the MLP."""
    y = raw_test[target].to_numpy()
    rows = []
    forecasts = {
        "persistence": persistence_forecast(raw_test, lookahead, history=history),
        "har": predict_har(har_model, raw_test, history=history),
        "mlp": predict_mlp(model, scaled_test, features, target, device),
    }
    for name, pred in forecasts.items():
        rows.append({"model": name, "rmse": rmse(y, pred), "qlike": qlike(y, pred)})
    return pd.DataFrame(rows)


def plot_one_ticker(
    raw_test: pd.DataFrame,
    pred: np.ndarray,
    ticker: str,
    out_path: Path,
) -> None:
    """Plot realized and forecast variance for one ticker as a continuous series."""
    frame = raw_test.copy()
    frame["pred"] = pred
    one = frame[frame["ticker"] == ticker].sort_values("t").reset_index(drop=True)
    times = pd.to_datetime(one["t"], unit="ms", utc=True).tolist()
    realized = one["rv_fwd"].to_numpy(dtype=float).tolist()
    forecast = one["pred"].to_numpy(dtype=float).tolist()
    plot_t: list = []
    plot_y: list[float] = []
    plot_p: list[float] = []
    for i, ts in enumerate(times):
        if i and (one.loc[i, "t"] - one.loc[i - 1, "t"] > 60_000):
            plot_t.append(ts)
            plot_y.append(np.nan)
            plot_p.append(np.nan)
        plot_t.append(ts)
        plot_y.append(realized[i])
        plot_p.append(forecast[i])

    plt.figure(figsize=(10, 4), dpi=110)
    plt.plot(plot_t, plot_y, label="realized", lw=1.0)
    plt.plot(plot_t, plot_p, label="forecast", lw=1.0)
    plt.legend()
    plt.title(f"{ticker} test-set forward realized variance")
    plt.xlabel("UTC time")
    plt.ylabel("rv_fwd")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def train_and_evaluate(debug: bool = False) -> pd.DataFrame:
    if debug:
        log.setLevel(logging.DEBUG)

    cfg = load_attention_config()
    history = load_history()
    df, _, tgt = build_dataset()
    raw_tr, raw_va, raw_te = purged_chrono_split(
        df, lookahead=int(cfg["data"]["lookahead"])
    )
    har_model, _ = fit_har(raw_tr, history=history)
    train_end = raw_tr["t"].max()
    raw_tr = enrich_forecast_frame(raw_tr, history, train_end, har_model)
    raw_va = enrich_forecast_frame(raw_va, history, train_end, har_model)
    raw_te = enrich_forecast_frame(raw_te, history, train_end, har_model)
    feats = drop_constant_features(raw_tr, select_feature_columns(raw_tr))
    log.info(
        "Split -> train:%d  val:%d  test:%d",
        len(raw_tr),
        len(raw_va),
        len(raw_te),
    )

    (tr_df, va_df, te_df), _, _ = fit_preprocessors(
        raw_tr, [raw_tr, raw_va, raw_te], feats
    )
    model = train_mlp(tr_df, va_df, feats, tgt, cfg)
    device = _device(cfg)

    lookahead = int(cfg["data"]["lookahead"])
    har_va = predict_har(har_model, raw_va, history=history)
    mlp_va = predict_mlp(model, va_df, feats, tgt, device)
    blend_w = select_blend_weight(raw_va[tgt].to_numpy(), har_va, mlp_va)
    log.info("Validation blend weight on MLP: %.2f", blend_w)

    y = raw_te[tgt].to_numpy()
    har_te = predict_har(har_model, raw_te, history=history)
    mlp_te = predict_mlp(model, te_df, feats, tgt, device)
    stacked = clip_variance(blend_w * mlp_te + (1.0 - blend_w) * har_te)
    forecasts = {
        "persistence": persistence_forecast(raw_te, lookahead, history=history),
        "har": har_te,
        "har_mlp": stacked,
    }
    metrics = pd.DataFrame(
        [
            {"model": name, "rmse": rmse(y, pred), "qlike": qlike(y, pred)}
            for name, pred in forecasts.items()
        ]
    )
    mask = nonoverlapping_mask(raw_te, lookahead).to_numpy()
    independent = pd.DataFrame(
        [
            {
                "model": name,
                "rmse": rmse(y[mask], pred[mask]),
                "qlike": qlike(y[mask], pred[mask]),
            }
            for name, pred in forecasts.items()
        ]
    )
    print("All purged test minutes")
    print(metrics.to_string(index=False))
    print()
    print(f"Non-overlapping test minutes (n={int(mask.sum())})")
    print(independent.to_string(index=False))

    report_dir = repo_path(cfg["paths"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(report_dir / "metrics.csv", index=False)
    independent.to_csv(report_dir / "metrics_nonoverlap.csv", index=False)

    ckpt = repo_path(cfg["paths"]["checkpoint"])
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)

    if "ticker" in raw_te.columns and "SPY" in set(raw_te["ticker"]):
        ticker = "SPY"
    elif "ticker" in raw_te.columns:
        ticker = str(raw_te["ticker"].iloc[0])
    else:
        ticker = "series"
    plot_one_ticker(
        raw_te,
        stacked,
        ticker,
        report_dir / "time_series.png",
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    """Entrypoint for model training."""
    parser = argparse.ArgumentParser("Forecast training")
    parser.add_argument("--debug", action="store_true", help="DEBUG logs")
    args = parser.parse_args(argv)
    train_and_evaluate(debug=args.debug)


if __name__ == "__main__":
    main()

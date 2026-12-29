"""Optuna objective for the feature MLP using a MedianPruner."""

from __future__ import annotations

from typing import Any

import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from forecast_vol.attention.data import load_attention_config
from forecast_vol.attention.model import ForecastMLP

_CFG = None


def _cfg() -> dict[str, Any]:
    global _CFG
    if _CFG is None:
        _CFG = load_attention_config()
    return _CFG


def objective(
    trial: optuna.Trial,
    train_ds: Dataset,
    val_ds: Dataset,
    input_dim: int,
) -> float:
    """Single Optuna trial: returns validation MSE."""
    cfg = _cfg()
    device = str(cfg["attention"]["device"])
    sp: dict[str, Any] = cfg["hpo"]["search_space"]

    hp = {
        "hidden_dim": trial.suggest_categorical("hidden_dim", sp["hidden_dim"]),
        "n_layers": trial.suggest_categorical("n_layers", sp["n_layers"]),
        "dropout": trial.suggest_categorical("dropout", sp["dropout"]),
    }
    hp["epochs"] = trial.suggest_int("epochs", *sp["epochs"])
    hp["lr"] = trial.suggest_float("lr", *map(float, sp["lr_log"]), log=True)

    model = ForecastMLP(
        input_dim,
        hidden_dim=hp["hidden_dim"],
        n_layers=hp["n_layers"],
        dropout=hp["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"])
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=False, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    for epoch in range(hp["epochs"]):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model.forward_log(xb), torch.log(yb.clamp_min(1e-12)))
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(
                    model.forward_log(xb), torch.log(yb.clamp_min(1e-12))
                ).item()
        val_loss /= max(len(val_loader), 1)

        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return val_loss

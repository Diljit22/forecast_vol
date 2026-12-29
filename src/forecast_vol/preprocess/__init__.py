"""
Minute-level cleaning and feature engineering.

Public API
----------
run_restrict      : Restrict raw data to the trading calendar
run_resample      : Fill gaps and recompute VWAP
run_build_dataset : Merge parquet files and create engineered features
"""

from __future__ import annotations

__all__: list[str] = [
    "run_restrict",
    "run_resample",
    "run_build_dataset",
]


def __getattr__(name: str):
    if name == "run_restrict":
        from .restrict import main as run_restrict

        return run_restrict
    if name == "run_resample":
        from .resample import main as run_resample

        return run_resample
    if name == "run_build_dataset":
        from .build_dataset import main as run_build_dataset

        return run_build_dataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

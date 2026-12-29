"""Feature-MLP realized-variance forecasting."""

from __future__ import annotations

__all__: list[str] = [
    "run_merge",
    "run_train",
]


def __getattr__(name: str):
    if name == "run_merge":
        from .data import main as run_merge

        return run_merge
    if name == "run_train":
        from .train import main as run_train

        return run_train
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

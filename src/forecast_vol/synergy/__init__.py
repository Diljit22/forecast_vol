"""
Experimental regime labels and correlation GCN helpers.

Public API
----------
run_hmm_fit       : Fit a Hidden Markov Model per ticker
run_optuna_search : Hyper-parameter search for the GNN
"""

from __future__ import annotations

__all__: list[str] = [
    "run_hmm_fit",
    "run_optuna_search",
    "run_snapshots",
]


def __getattr__(name: str):
    if name == "run_hmm_fit":
        from .hmm_fit import main as run_hmm_fit

        return run_hmm_fit
    if name == "run_optuna_search":
        from .optuna_search import main as run_optuna_search

        return run_optuna_search
    if name == "run_snapshots":
        from .gnn_snapshots import main as run_snapshots

        return run_snapshots
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

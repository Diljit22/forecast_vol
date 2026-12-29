"""
Estimate the roughness of log realized variance.

The previous Gaussian likelihood for log-RV increments did not depend on H.
This module instead estimates H from the scaling of absolute moments:

    m(q, lag) = mean(|log RV[t+lag] - log RV[t]|^q) ~ lag^{q H}

H is half the slope of log m(2, lag) against log(lag), clipped to (0, 1).
This is a roughness diagnostic, not a full RFSV maximum-likelihood fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def estimate_hurst(
    rv: np.ndarray,
    sub: int = 1,
    lags: tuple[int, ...] = (1, 2, 4, 8, 16),
    q: float = 2.0,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Estimate H from moment scaling of log-RV increments."""
    series = np.asarray(rv, dtype=np.float64)[:: max(int(sub), 1)]
    logv = np.log(np.clip(series, eps, None))
    usable = [lag for lag in lags if lag < logv.size - 2]
    if len(usable) < 2:
        return {"hurst_H": np.nan, "hurst_ok": False}

    xs: list[float] = []
    ys: list[float] = []
    for lag in usable:
        incr = np.abs(logv[lag:] - logv[:-lag]) ** q
        moment = float(np.mean(incr))
        if moment <= 0 or not np.isfinite(moment):
            continue
        xs.append(float(np.log(lag)))
        ys.append(float(np.log(moment)))

    if len(xs) < 2:
        return {"hurst_H": np.nan, "hurst_ok": False}

    slope, _ = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
    hurst = float(np.clip(slope / q, 0.01, 0.99))
    return {"hurst_H": hurst, "hurst_ok": bool(np.isfinite(hurst))}


def fit_rfsf(
    rv: np.ndarray,
    sub: int,
    fract_dim: float,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compatibility wrapper around the moment-scaling Hurst estimator.

    `fract_dim` is ignored. The old Gaussian likelihood did not identify H.
    """
    del fract_dim, eps
    out = estimate_hurst(rv, sub=sub)
    return {
        "rfsf_H": out["hurst_H"],
        "rfsf_sigma": float(np.nanstd(np.diff(np.log(np.clip(rv[:: max(int(sub), 1)], 1e-8, None))))),
        "rfsf_ok": out["hurst_ok"],
        "hurst_H": out["hurst_H"],
        "hurst_ok": out["hurst_ok"],
    }

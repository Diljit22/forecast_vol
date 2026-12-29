"""
Fit Student-t EGARCH(1,1) models per ticker.

Details
--------
Takes a z-scored return series, tightening beta if needed, and returns
the converged parameters. All fits are done with arch.arch_model.

Public API
----------
- fit_student_t_egarch : return parameter dict and elapsed time
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from arch import arch_model

# --------------------------------------------------------------------------- #
# Configuration & global constants
# --------------------------------------------------------------------------- #

MAX_BETA = 0.98
OMEGA_ABS_CAP = 9.0


def is_boundary_fit(omega: float, alpha: float, beta: float) -> bool:
    """True when EGARCH parameters sit on a clip boundary or are non-finite."""
    values = (omega, alpha, beta)
    if not all(np.isfinite(v) for v in values):
        return True
    if alpha <= 0.0 or alpha >= 1.0:
        return True
    if beta <= 0.0 or beta >= MAX_BETA:
        return True
    if omega <= 0.0 or abs(omega) >= OMEGA_ABS_CAP:
        return True
    return False

# --------------------------------------------------------------------------- #
# Core function
# --------------------------------------------------------------------------- #

def fit_student_t_egarch(
    z_ret: np.ndarray,
    max_retries: int,
) -> tuple[dict[str, Any], float]:
    """
    Fit EGARCH(1,1) with Student-t innovations to a pair of return series.

    Parameters
    ----------
    z_ret
        Z-scored return series (fed directly into arch).
    max_retries
        Number of retry attempts with tightened beta upper bound.

    Returns
    -------
    pars
        Dict with keys garch_omega, garch_alpha, garch_beta,
        garch_df, garch_llf, garch_ok.
    elapsed
        Seconds taken for the successful fit or last attempt.
    """
    tic = perf_counter()
    model = arch_model(
        z_ret,
        vol="EGarch",
        p=1,
        q=1,
        dist="t",
        rescale=False,
        hold_back=0,
        )
    
    for retry in range(max_retries):
        try:
            res = model.fit(disp="off")
            p = res.params

            omega = float(p["omega"])
            alpha = float(p["alpha[1]"])
            beta = float(p["beta[1]"])
            boundary = is_boundary_fit(omega, alpha, beta)

            return {
                "garch_omega": omega,
                "garch_alpha": alpha,
                "garch_beta": beta,
                "garch_df": float(p["nu"]),
                "garch_llf": float(res.loglikelihood),
                "garch_ok": bool(getattr(res, "converged", True)) and not boundary,
                "garch_boundary": boundary,
            }, perf_counter() - tic
            
        except Exception:
            # tighten beta bound and retry
            upper = MAX_BETA - .05 * (retry + 1)
            model = arch_model(
                z_ret,
                vol="EGarch", p=1, q=1, dist="t",
                rescale=False,
                hold_back=0,
                constraints=(([0,0,1,0],), ([0.0, upper],)),
            )
            
    nan_dict = dict.fromkeys(
        [
            "garch_omega",
            "garch_alpha",
            "garch_beta",
            "garch_df",
            "garch_llf",
            ],
        np.nan,
        )
    nan_dict["garch_ok"] = False
    nan_dict["garch_boundary"] = True
    
    return nan_dict, perf_counter() - tic
"""Tests for the stochastic layer (fractal, EGARCH, RFSV)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from forecast_vol.stochastic.egarch import fit_student_t_egarch, is_boundary_fit

# Targets
from forecast_vol.stochastic.fractal import fractal_dim_wavelet
from forecast_vol.stochastic.rfsv import estimate_hurst, fit_rfsf

# Silence convergence chatter from the arch package
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# --------------------------------------------------------------------------- #
# Shared synthetic data fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def _rv() -> np.ndarray:
    """Positive realised-variance sequence (len=256)."""
    rng = np.random.default_rng(0)
    return np.exp(rng.standard_normal(256) * 0.15)


@pytest.fixture(scope="module")
def _returns() -> np.ndarray:
    """Mean-zero return series for GARCH (len=512)."""
    rng = np.random.default_rng(1)
    return rng.standard_t(df=5, size=512) * 0.01


# --------------------------------------------------------------------------- #
# fractal_dim_wavelet
# --------------------------------------------------------------------------- #
def test_fractal_dimension_range(_rv: np.ndarray) -> None:
    """fractal_dim_wavelet should return a finite positive number."""
    d = fractal_dim_wavelet(_rv, scales=[2, 4, 8, 16])
    assert math.isfinite(d) and d > 0.0


# --------------------------------------------------------------------------- #
# fit_rfsf
# --------------------------------------------------------------------------- #
def test_hurst_depends_on_series_not_fractal_dim(_rv: np.ndarray) -> None:
    """Moment-scaling H is finite and does not copy fractal_dim / 2."""
    out_a = fit_rfsf(_rv, sub=4, fract_dim=1.1)
    out_b = fit_rfsf(_rv, sub=4, fract_dim=1.9)
    hurst = estimate_hurst(_rv, sub=4)

    assert 0.0 < out_a["hurst_H"] < 1.0
    assert out_a["hurst_H"] == out_b["hurst_H"]
    assert hurst["hurst_ok"] is True
    assert out_a["rfsf_H"] != 1.1 / 2


# --------------------------------------------------------------------------- #
# fit_student_t_egarch
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    pytest.importorskip("arch", reason="arch package not installed") is None,
    reason="arch package missing",
)
def test_egarch_fit(_returns: np.ndarray) -> None:
    """EGARCH fit should converge (or at least return the key fields)."""
    z = (_returns - _returns.mean()) / (_returns.std(ddof=0) or 1.0)
    pars, elapsed = fit_student_t_egarch(z, max_retries=1)

    expected_keys = {
        "garch_omega",
        "garch_alpha",
        "garch_beta",
        "garch_df",
        "garch_llf",
        "garch_ok",
        "garch_boundary",
    }
    assert expected_keys <= pars.keys()
    assert math.isfinite(elapsed) and elapsed >= 0.0
    assert isinstance(pars["garch_boundary"], bool)


def test_boundary_fit_flags_clipped_or_extreme_params() -> None:
    assert is_boundary_fit(omega=-0.01, alpha=0.1, beta=0.9) is True
    assert is_boundary_fit(omega=9.21, alpha=0.1, beta=0.9) is True
    assert is_boundary_fit(omega=0.05, alpha=0.0, beta=0.9) is True
    assert is_boundary_fit(omega=0.05, alpha=1.0, beta=0.9) is True
    assert is_boundary_fit(omega=0.05, alpha=0.1, beta=0.98) is True
    assert is_boundary_fit(omega=0.05, alpha=0.1, beta=0.90) is False

"""
Pointing-error fading h_point in [0, 1], with A_0 explicitly REMOVED.

If the radial misalignment r at the receiver plane is Rayleigh distributed
(2D Gaussian jitter with equal variance per axis = sigma_p^2), then the
*normalised* pointing factor

    h_p_tilde := h_point / A_0  =  exp( -2 r^2 / w_zeq^2 )  ∈ [0, 1]

is Beta(gamma^2, 1) distributed (Farid & Hranilovic 2007):

    f(h_p_tilde) = gamma^2 * h_p_tilde^(gamma^2 - 1),   0 <= h_p_tilde <= 1

with     gamma = w_zeq / (2 * sigma_p_displacement).

NB on units: sigma_pointing in the LinkParams is ANGULAR (radians).
The displacement standard deviation at distance L is sigma_p = L * sigma_angular.
"""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray


def gamma_pointing(w_zeq: float, sigma_pointing_rad: float, L: float) -> float:
    """Ratio of equivalent beamwidth to twice the displacement sigma."""
    sigma_disp = L * sigma_pointing_rad
    if sigma_disp <= 0:
        return float("inf")
    return float(w_zeq / (2.0 * sigma_disp))


def pointing_pdf(h: NDArray, gamma: float) -> NDArray:
    """PDF of the normalised pointing factor h_p_tilde."""
    h = np.asarray(h, dtype=float)
    g2 = gamma ** 2
    out = np.zeros_like(h)
    mask = (h > 0) & (h <= 1)
    out[mask] = g2 * h[mask] ** (g2 - 1)
    return out


def pointing_cdf(h: NDArray, gamma: float) -> NDArray:
    """CDF of h_p_tilde."""
    h = np.asarray(h, dtype=float)
    g2 = gamma ** 2
    return np.clip(h, 0, 1) ** g2


def pointing_sample(gamma: float, size: int,
                    rng: np.random.Generator | None = None) -> NDArray:
    """Sample h_p_tilde via inverse-CDF.  F^{-1}(u) = u^(1/gamma^2)."""
    rng = rng or np.random.default_rng()
    u = rng.random(size)
    return u ** (1.0 / (gamma ** 2))


def mean_pointing(gamma: float) -> float:
    """E[h_p_tilde] = gamma^2 / (gamma^2 + 1)."""
    g2 = gamma ** 2
    return g2 / (g2 + 1.0)
